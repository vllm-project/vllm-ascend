# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes
import os
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
    from vllm_ascend.distributed.expert_transfer.static_policy import StaticExpertPolicy
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


EXPERTS_PER_HOST_CHUNK = 32

_loading_policy: ContextVar[StaticExpertPolicy | None] = ContextVar("loading_static_experts", default=None)


def static_enabled(config):
    options = getattr(config, "expert_offload_config", None)
    return options is not None and options.enabled is True and options.residency_policy == "static"


def _enabled(config):
    return getattr(getattr(config, "expert_offload_config", None), "enabled", False) is True


def loading_policy():
    """Visible only during model construction. Each layer keeps its own policy reference."""
    return _loading_policy.get()


@contextmanager
def loading(runner):
    config = getattr(runner, "ascend_config", None)
    if not static_enabled(config):
        yield
        return
    from .static_policy import StaticExpertPolicy

    policy = StaticExpertPolicy(config)
    token = _loading_policy.set(policy)
    try:
        yield
    except BaseException:
        policy.close()
        raise
    finally:
        _loading_policy.reset(token)


def registered_view(address: int, size: int, release: Callable[[], None]) -> torch.Tensor:
    """Retain the allocation through the last storage alias, including Parameter.data views."""
    pid = os.getpid()

    def cleanup():
        if os.getpid() == pid:
            try:
                release()
            except Exception:
                logger.exception("Failed to release registered expert memory")

    try:
        buf = (ctypes.c_uint8 * size).from_address(address)
        tensor = torch.frombuffer(buf, dtype=torch.uint8)
        weakref.finalize(buf, cleanup).atexit = False
        return tensor
    except BaseException:
        cleanup()
        raise


class ExpertMapBuffer:
    """Reuse host/device maps; serialized executions own their contents."""

    def __init__(self, num_experts: int, device: torch.device):
        self.host_map = torch.zeros(num_experts, dtype=torch.long, device="cpu", pin_memory=device.type == "npu")
        # Keep a zero-copy CPU view so updates create no temporary mapping tensors.
        self._host_array = self.host_map.numpy()
        self.device_map = torch.empty(num_experts, dtype=torch.long, device=device)

    def update(self, slot_to_expert: tuple[int, ...]) -> None:
        self._host_array.fill(-1)
        for slot, expert_id in enumerate(slot_to_expert):
            self._host_array[expert_id] = slot

    def remap(self, topk_ids: torch.Tensor) -> torch.Tensor:
        self.device_map.copy_(self.host_map, non_blocking=True)
        return self.device_map[topk_ids.long()].to(topk_ids.dtype)


@dataclass(frozen=True)
class PreparedExpertTensor:
    """Pinned physical bytes plus the native tensor layout they encode."""

    data: torch.Tensor
    expert_bytes: int
    extra_data: tuple[torch.Tensor, ...] = ()
    first_local_expert: int = 0

    def __post_init__(self):
        if self.expert_bytes <= 0 or self.first_local_expert < 0:
            raise ValueError("invalid expert size or host origin")
        for index, chunk in enumerate((self.data, *self.extra_data)):
            if (
                chunk.dtype != torch.uint8
                or chunk.device.type != "cpu"
                or chunk.ndim != 2
                or chunk.shape[1] != self.expert_bytes
                or not chunk.is_contiguous()
                or not 0 < chunk.shape[0] <= self.data.shape[0]
                or (index < len(self.extra_data) and chunk.shape[0] != self.data.shape[0])
            ):
                raise ValueError("invalid expert storage chunk")

    @classmethod
    def allocate_pinned(cls, count: int, expert_bytes: int, *, first_local_expert: int = 0):
        # Torch rounds large pinned allocations up to the next power of two.
        chunks = tuple(
            torch.empty(
                (min(EXPERTS_PER_HOST_CHUNK, count - start), expert_bytes),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=True,
            )
            for start in range(0, count, EXPERTS_PER_HOST_CHUNK)
        )
        return cls(chunks[0], expert_bytes, chunks[1:], first_local_expert)

    @property
    def num_experts(self) -> int:
        if not self.extra_data:
            return self.data.shape[0]
        return self.data.shape[0] * len(self.extra_data) + self.extra_data[-1].shape[0]

    def source_chunk(self, expert_id: int) -> tuple[torch.Tensor, int]:
        offset = expert_id - self.first_local_expert
        if not 0 <= offset < self.num_experts:
            raise IndexError(f"local expert {expert_id} is outside prepared host storage")
        chunk_id, row = divmod(offset, self.data.shape[0])
        chunk = self.data if chunk_id == 0 else self.extra_data[chunk_id - 1]
        return chunk, row


class ExpertWeightView:
    """Pass one consistent weight bundle to both GEMMs without rebinding Parameters."""

    def __init__(self, layer, tensors: dict[str, torch.Tensor], *, preserve_expert_map=False):
        self._layer = layer
        self.__dict__.update(tensors)
        if not preserve_expert_map:
            self.ascend_expert_map = None

    def __getattr__(self, name):
        return getattr(self._layer, name)


@contextmanager
def expert_offload_weights(layer, ascend_config, moe_config=None):
    """Select the placement before constructing the routed weights."""
    if not _enabled(ascend_config):
        yield
        return

    from vllm.compilation import backends

    if backends.model_tag != "backbone":
        yield
        return

    from .expert_offload_manager import LayerOffloadBinding
    from .expert_offload_method import ExpertOffloadMoEMethod

    options = ascend_config.expert_offload_config
    policy = None
    if options.residency_policy == "static":
        policy = loading_policy()
        if policy is None or moe_config is None:
            raise RuntimeError("static expert offload requires the V2 model loading context and MoE config")
        with policy.resident_rows(moe_config):
            yield
    else:
        with torch.device("cpu"):
            yield

    native = layer.quant_method
    method = ExpertOffloadMoEMethod(native, layer.moe_config, options)
    if isinstance(native, torch.nn.Module):
        # BF16 is registered as a CustomOp child. The wrapper is a plain method.
        del layer.quant_method
    layer.quant_method = method
    if policy is None:
        layer._expert_offload_binding = LayerOffloadBinding(layer, method.quant_method, options)
    else:
        layer._expert_offload_binding = policy.bind_layer()
        layer._expert_offload_binding.create_staging(layer, native)


def get_manager(model: torch.nn.Module | None) -> ExpertOffloadManager | None:
    return cast("ExpertOffloadManager | None", getattr(model, "_expert_offload_manager", None))


def validate_loading(runner: NPUModelRunner, load_dummy_weights: bool) -> None:
    if load_dummy_weights and _enabled(getattr(runner, "ascend_config", None)):
        raise ValueError("expert offload requires checkpoint shard tracking; dummy checkpoint loading is unsupported")


def initialize(runner: NPUModelRunner) -> None:
    """Initialize enabled offload after native warmup joins, before dumper setup."""
    if not _enabled(getattr(runner, "ascend_config", None)):
        return

    from .expert_offload_manager import initialize_expert_offload

    initialize_expert_offload(runner)


def prepare_batch(runner: NPUModelRunner, batch_state) -> None:
    expert_offload_manager = get_manager(getattr(runner, "model", None))
    if expert_offload_manager is not None:
        expert_offload_manager.prepare_batch(batch_state)
        # Dummy/profile forwards must not become routing history.
        has_prefill = batch_state is None or batch_state.has_prefill
        is_dummy = runner.model_state.kvpp_is_dummy_run
        num_tokens = getattr(batch_state, "num_tokens", 0) if not has_prefill and not is_dummy else 0
        expert_offload_manager.prepare_cache_observation(num_tokens, has_prefill=has_prefill)


def prepare_inputs(model: torch.nn.Module | None, input_batch) -> None:
    if (manager := get_manager(model)) is not None:
        manager.prepare_inputs(input_batch)


def prepare_capture(model: torch.nn.Module | None, input_batch) -> None:
    if (manager := get_manager(model)) is not None:
        manager.prepare_capture(input_batch)


def prepare_graph_capture(graph_manager: ModelAclGraphManager, needs_capture: Callable[[], bool]) -> None:
    expert_offload_manager = get_manager(getattr(graph_manager.model_runner, "model", None))
    if expert_offload_manager is not None:
        expert_offload_manager.prepare_graph_capture(graph_manager, needs_capture)


def shutdown(runner: NPUModelRunner) -> None:
    expert_offload_manager = get_manager(getattr(runner, "model", None))
    if expert_offload_manager is not None:
        expert_offload_manager.shutdown()
        del runner.model._expert_offload_manager
