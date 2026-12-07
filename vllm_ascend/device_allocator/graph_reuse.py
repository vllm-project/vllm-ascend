# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend capture eligibility and per-rank checks for replay after sleep."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device_allocator.camem import CaMemAllocator

# Keep the default off for other model implementations, including subclasses
# registered by external plugins. Qwen2 uses Transformers on newer vLLM pins.
_VALIDATED_QWEN_MODELS = {
    "qwen2": (
        "vllm.model_executor.models.qwen2.Qwen2ForCausalLM",
        "vllm.model_executor.models.transformers.TransformersForCausalLM",
    ),
    "qwen3": ("vllm.model_executor.models.qwen3.Qwen3ForCausalLM",),
    "qwen3_moe": ("vllm.model_executor.models.qwen3_moe.Qwen3MoeForCausalLM",),
}


def graph_offload_requested(config: VllmConfig) -> bool:
    """Use the upstream opt-in with the Ascend CaMem backend."""
    model = config.model_config
    return bool(
        model is not None
        and model.enable_sleep_mode
        and getattr(model, "sleep_mode_offload_cudagraph", False) is True
        and model.sleep_mode_backend == "camem"
        and config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
    )


def reuse_unsupported_reason(config: VllmConfig, runner: Any) -> str | None:
    """A support boundary, rather than a claim about other model combinations."""
    if not get_current_hardware_profile().supports(HardwareCapability.SLEEP_GRAPH_REUSE):
        return "hardware_not_validated"
    if config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        return "requires_full_decode_only"
    if any(size not in (1, 2, 4, 8) for size in config.compilation_config.cudagraph_capture_sizes or ()):
        return "capture_sizes_not_validated"
    model = config.model_config
    if model.dtype != torch.bfloat16:
        return "requires_bfloat16"
    if getattr(model, "quantization", None) is not None:
        return "quantization_not_validated"
    runtime_type = type(getattr(runner, "model", None))
    runtime_name = f"{runtime_type.__module__}.{runtime_type.__name__}"
    if runtime_name not in _VALIDATED_QWEN_MODELS.get(model.hf_text_config.model_type, ()):
        return "model_not_validated"
    if model.is_multimodal_model or model.use_mla:
        return "attention_layout_not_validated"
    if config.speculative_config is not None or config.lora_config is not None:
        return "speculation_or_lora_not_validated"
    parallel = config.parallel_config
    if parallel.enable_expert_parallel:
        return "expert_parallel_not_validated"
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.tensor_parallel_size not in (1, 2)
    ):
        return "parallel_configuration_not_validated"
    if config.kv_transfer_config is not None:
        return "kv_transfer_not_validated"
    if getattr(config, "weight_transfer_config", None) is not None:
        return "weight_transfer_not_validated"
    cache = getattr(config, "cache_config", None)
    if cache is not None and cache.cache_dtype not in ("auto", "bfloat16"):
        return "kv_dtype_not_validated"
    offload = getattr(config, "offload_config", None)
    if offload is not None and (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        return "weight_offload_not_validated"
    ascend = get_ascend_config()
    if parallel.enable_eplb or ascend.ascend_compilation_config.enable_super_kernel:
        return "dynamic_eplb_or_super_kernel_not_validated"
    backends = {group.backend.__module__ for groups in runner.attn_groups for group in groups}
    if backends != {"vllm_ascend.attention.attention_v1"}:
        return "attention_backend_not_validated"
    return None


@dataclass(frozen=True)
class _GraphResources:
    model_id: int
    graphs: dict[Hashable, int]
    pool_id: tuple[int, int]
    allocations: dict[int, int]
    communicators: frozenset[tuple[int, int]]


def _mapped_graph_resources(runner: Any, allocator: CaMemAllocator, groups: Iterable) -> _GraphResources | None:
    """Read the live graph pool and its mapped virtual addresses."""
    manager = getattr(runner, "cudagraph_manager", None)
    if manager is None:
        return None
    pool_id = getattr(manager, "sleep_graph_pool_id", None)
    pools = allocator.allocator_and_pools.get("cudagraph", ())
    if pool_id is None or len(pools) != 1 or pools[0][0].id != pool_id or not manager.graphs:
        return None

    allocations = {}
    for address, data in allocator.pointer_to_data.items():
        if data.tag == "cudagraph":
            if data.is_asleep or data.handle[2] != address or data.handle[1] <= 0:
                return None
            allocations[address] = data.handle[1]
    if not allocations:
        return None

    return _GraphResources(
        model_id=id(runner.model),
        graphs={desc: id(graph) for desc, graph in manager.graphs.items()},
        pool_id=pool_id,
        allocations=allocations,
        communicators=frozenset((id(group), id(group.device_group)) for group in groups),
    )


class SleepGraphReuse:
    """Own the sleep transaction; never expose a partly restored graph for replay."""

    def __init__(self, config: VllmConfig, runner_getter: Callable[[], Any]):
        self.config = config
        self.runner_getter = runner_getter
        self.state = "READY"
        self.pending_tags: set[str] = set()
        self.resources: _GraphResources | None = None
        self.level: int | None = None
        self.reason: str | None = "not_slept"

    @staticmethod
    def unanimous(local: bool) -> bool:
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            return local
        world = get_world_group()
        votes = [None] * torch.distributed.get_world_size(group=world.cpu_group)
        torch.distributed.all_gather_object(votes, local, group=world.cpu_group)
        return all(vote is True for vote in votes)

    def allow_sleep(self, level: int) -> bool:
        self.require_healthy()
        if self.state == "ASLEEP" and self.level == level:
            return False
        if self.state != "READY":
            raise RuntimeError(f"Cannot sleep from graph-reuse state {self.state}")
        return True

    def require_healthy(self) -> None:
        if self.state == "CLOSED":
            raise RuntimeError("Sleep graph worker is closed; restart the worker before inference")
        if self.state == "ERROR":
            raise RuntimeError("Sleep graph recovery failed; restart the worker before inference")

    def prepare_sleep(self, level: int, groups: Iterable) -> bool:
        resources = None
        resident = False
        try:
            runner = self.runner_getter()
            self.reason = reuse_unsupported_reason(self.config, runner)
            allocator = CaMemAllocator.get_instance()
            if self.reason is None:
                resources = _mapped_graph_resources(runner, allocator, groups)
                if resources is None:
                    self.reason = "graph_pool_not_ready"
            else:
                manager = getattr(runner, "cudagraph_manager", None)
                # Unvalidated configurations use the ordinary capture pool.
                resident = (
                    getattr(manager, "sleep_graph_pool_id", None) is None
                    and not allocator.allocator_and_pools.get("cudagraph")
                    and not any(data.tag == "cudagraph" for data in allocator.pointer_to_data.values())
                )
        except Exception:
            logger.exception("Could not check the ACL graph pool before sleep")
            self.reason = "graph_pool_check_failed"
        offloading = self.unanimous(resources is not None)
        if offloading:
            self.reason = "eligible"
        elif not self.unanimous(resident):
            self.reason = self.reason or "peer_graph_pool_not_ready"
            self.state = "ERROR"
            raise RuntimeError(f"Cannot verify the ACL graph pool on every rank ({self.reason}); restart all workers")
        self.resources = resources if offloading else None
        self.level = level
        self.pending_tags = {"weights", "kv_cache"}
        self.state = "ASLEEP"
        logger.info("Sleep graph decision=%s reason=%s", "offload" if offloading else "keep_resident", self.reason)
        return offloading

    def complete_after(self, tags: list[str] | None) -> bool:
        return tags is None or not self.pending_tags.difference(tags)

    def note_restored(self, tags: list[str] | None) -> None:
        if tags is None:
            self.pending_tags.clear()
        else:
            self.pending_tags.difference_update(tags)
        self.state = "PARTIAL" if self.pending_tags else "RESTORING"

    def can_replay(self, groups: Iterable) -> bool:
        try:
            runner = self.runner_getter()
            resources = _mapped_graph_resources(runner, CaMemAllocator.get_instance(), groups)
            valid = (
                resources is not None
                and self.resources == resources
                and reuse_unsupported_reason(self.config, runner) is None
            )
        except Exception:
            logger.exception("Could not check the restored ACL graph pool")
            valid = False
        return self.unanimous(valid)

    def finish(self) -> None:
        self.state = "READY"
        self.resources = None
        logger.info("Sleep graph wake completed: decision=%s", self.reason)
