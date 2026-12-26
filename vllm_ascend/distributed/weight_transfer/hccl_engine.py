# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCCL adapters for upstream vLLM's dense NCCL weight-transfer engines.

The upstream trainer owns the handshake, manifest and send loop. Workers reuse
the reload lifecycle and load planner with HCCL broadcasts and NPU streams.
"""

from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
    NCCLWeightTransferUpdateInfo,
)

from vllm_ascend.distributed.weight_transfer import hccl_common
from vllm_ascend.distributed.weight_transfer.hccl_common import (
    HCCLWeightTransferInitInfo,
    _validate_packed_params,
)
from vllm_ascend.distributed.weight_transfer.packed_tensor import (
    DEFAULT_PACKED_BUFFER_SIZE_BYTES,
    DEFAULT_PACKED_NUM_BUFFERS,
    packed_broadcast_consumer,
    packed_broadcast_producer,
)

try:
    from vllm.distributed.weight_transfer.nccl_common import build_manifest, check_manifest, parse_metadata
except ImportError:
    # TODO: Drop the private helpers and local decoder once the oldest supported
    # vLLM exposes the manifest API in nccl_common (missing in v0.35.0).
    from vllm.distributed.weight_transfer.nccl_engine import _check_manifest as check_manifest
    from vllm.distributed.weight_transfer.nccl_engine import _manifest as build_manifest

    def parse_metadata(payload: list[tuple[str, str, list[int]]]) -> list[ParamMeta]:
        return [ParamMeta(name, getattr(torch, dtype), tuple(shape)) for name, dtype, shape in payload]


if TYPE_CHECKING:
    from vllm.model_executor.model_loader.reload.plan import LoadPlan

    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator


@dataclass
class HCCLTrainerInitInfo(NCCLTrainerInitInfo):
    """Upstream trainer contract, including packed transfers by default."""

    backend: ClassVar[str] = "hccl"

    def __post_init__(self) -> None:
        _validate_packed_params(self)


@dataclass
class HCCLWeightTransferUpdateInfo(NCCLWeightTransferUpdateInfo):
    """Upstream metadata plus the legacy per-update packed wire params."""

    packed: bool | None = None
    packed_buffer_size_bytes: int | None = None
    packed_num_buffers: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_packed_params(self)
        for name in self.dtype_names:
            if not isinstance(getattr(torch, name, None), torch.dtype):
                raise ValueError(f"unknown torch dtype name {name!r}")


class HCCLWeightTransferEngine(NCCLWeightTransferEngine):
    """Inherit the reload lifecycle; adapt the rendezvous and the NPU data plane."""

    if TYPE_CHECKING:
        _plan: LoadPlan | None
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    init_info_cls = HCCLWeightTransferInitInfo
    update_info_cls = HCCLWeightTransferUpdateInfo
    _plan_targets: tuple[tuple[torch.nn.Module, str, int], ...] = ()

    def init_transfer_engine(self, init_info: HCCLWeightTransferInitInfo) -> None:  # type: ignore[override]
        """Open the trainer<->worker HCCL group and remember the wire params.

        The init info stays around so `_wire_params` can tell "fixed at init"
        from "left to the update", which is what legacy trainers rely on.
        """
        self.shutdown()
        # Keep the wire settings without retaining the raw manifest or mutating the caller's input.
        self._init_info = copy(init_info)
        self._init_info.metadata = None
        self.rank_offset = init_info.rank_offset
        # Preserve the parent's handshake attributes, resetting omitted values
        # on re-init. _wire_params still supports legacy per-update overrides.
        self.packed = init_info.packed if init_info.packed is not None else False
        self.packed_buffer_size_bytes = (
            init_info.packed_buffer_size_bytes
            if init_info.packed_buffer_size_bytes is not None
            else DEFAULT_PACKED_BUFFER_SIZE_BYTES
        )
        self.packed_num_buffers = (
            init_info.packed_num_buffers if init_info.packed_num_buffers is not None else DEFAULT_PACKED_NUM_BUFFERS
        )
        self.model_update_group = hccl_common.worker_init_process_group(init_info, self.parallel_config, self.device)
        # A refusal must reach the trainer after rendezvous, before start_reload
        # changes the live model. The inherited start_weight_update builds the plan.
        if init_info.use_load_plan:
            try:
                from vllm.model_executor.model_loader.reload import check_plannable

                if not init_info.metadata:
                    raise ValueError("HCCL use_load_plan requires metadata from the trainer")
                check_plannable(self._default_model)
                self._plan_metadata = parse_metadata(init_info.metadata)
                self._plan_manifest = build_manifest(self._plan_metadata)
            except Exception:
                self.shutdown()
                raise

    def start_weight_update(self) -> None:
        # TODO: Remove this guard when upstream invalidates stale destinations.
        # Post-load transforms can rebind Parameter.data while the plan's views
        # still point at the old storage. Invalidate before the parent decides
        # whether to trace, so replanning still happens inside direct reload.
        target = self.model is self._default_model
        if target and self._plan is not None:
            if any(getattr(module, name).data_ptr() != ptr for module, name, ptr in self._plan_targets):
                self._plan = None
                self._plan_targets = ()

        previous = self._plan
        super().start_weight_update()
        if target and self._plan is not None and self._plan is not previous:
            # Several checkpoint names can write slices of one fused parameter.
            writes = {(w.module, w.tensor) for entry in self._plan.entries.values() for w in entry.writes or ()}
            modules = dict(self.model.named_modules())
            self._plan_targets = tuple(
                (modules[path], name, getattr(modules[path], name).data_ptr()) for path, name in writes
            )

    def _wire_params(self, update: HCCLWeightTransferUpdateInfo) -> dict[str, Any]:
        """Resolve the packed wire params for one update.

        A value fixed at init wins and rejects a conflicting update; otherwise
        the update's value (legacy trainer) or the backend default applies.
        """
        params: dict[str, Any] = dict(
            packed=False,
            packed_buffer_size_bytes=DEFAULT_PACKED_BUFFER_SIZE_BYTES,
            packed_num_buffers=DEFAULT_PACKED_NUM_BUFFERS,
        )
        for name in params:
            fixed, requested = getattr(self._init_info, name), getattr(update, name)
            if fixed is not None and requested is not None and fixed != requested:
                raise ValueError(
                    f"HCCL update `{name}` conflicts with the value fixed at init: init={fixed!r}, update={requested!r}"
                )
            if fixed is not None or requested is not None:
                params[name] = fixed if fixed is not None else requested
        return params

    def receive_weights(self, update_info: HCCLWeightTransferUpdateInfo) -> None:  # type: ignore[override]
        """Receive a checkpoint update, using the target's plan when available."""
        if self.model_update_group is None:
            raise RuntimeError("HCCL weight transfer not initialized. Call init_transfer_engine() first.")
        if update_info.src != 0:
            raise ValueError(f"HCCL weight transfer requires src=0, got {update_info.src}")
        params = self._wire_params(update_info)
        model = self.model
        # Keep this round's wire parameters separate from cached tensor metadata.
        key = (model, update_info.src)
        info = update_info if update_info.names else self._last_update_info.get(key, update_info)
        load_weights = model.load_weights
        plan = self._plan if model is self._default_model else None
        if plan is not None:
            from vllm.model_executor.model_loader.reload import load_planned

            assert self._plan_manifest is not None
            check_manifest(
                self._plan_manifest,
                (
                    (name, getattr(torch, dtype), shape)
                    for name, dtype, shape in zip(info.names, info.dtype_names, info.shapes)
                ),
            )
            load_weights = partial(load_planned, model, plan)
        if update_info.names:
            self._last_update_info[key] = update_info

        # The worker is handed an explicit NPU device, so bind it before touching
        # any stream: the packed helpers resolve the ambient device.
        with torch.npu.device(self.device):
            metadata = zip(info.names, info.shapes, info.dtype_names)
            if params["packed"]:
                packed_broadcast_consumer(
                    iterator=((name, (shape, getattr(torch, dtype))) for name, shape, dtype in metadata),
                    group=self.model_update_group,
                    src=0,
                    post_unpack_func=load_weights,
                    buffer_size_bytes=params["packed_buffer_size_bytes"],
                    num_buffers=params["packed_num_buffers"],
                    load_plan=plan,
                )
            else:
                for name, shape, dtype in metadata:
                    weight = torch.empty(shape, dtype=getattr(torch, dtype), device=self.device)
                    self.model_update_group.broadcast(weight, src=0, stream=torch.npu.current_stream())
                    load_weights([(name, weight)])

    def update_weights(self, update_info: dict[str, Any]) -> None:
        """Run the inherited wrapper on the worker's assigned NPU."""
        # The inherited wrapper synchronizes the ambient device at the end.
        with torch.npu.device(self.device):
            super().update_weights(update_info)

    def shutdown(self) -> None:
        # Plans retain views of live model storage. Never carry them across sessions.
        self._plan = self._plan_metadata = self._plan_manifest = None
        self._plan_targets = ()
        self._last_update_info.clear()
        # PyHcclCommunicator releases its comm through `close()`, not `destroy()`.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is not None:
            group.close()


class HCCLTrainerWeightTransferEngine(NCCLTrainerWeightTransferEngine):
    """Reuse upstream's send orchestration and metadata checks, not its CUDA calls."""

    init_info_cls = HCCLTrainerInitInfo

    if TYPE_CHECKING:
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource,
        is_sender: bool = True,
        rank: int = 0,
        device: torch.device | None = None,
        packed: bool = True,
        packed_buffer_size_bytes: int = DEFAULT_PACKED_BUFFER_SIZE_BYTES,
        packed_num_buffers: int = DEFAULT_PACKED_NUM_BUFFERS,
    ) -> None:
        super().__init__(
            client=client,
            source=source,
            is_sender=is_sender,
            rank=rank,
            packed=packed,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
            packed_num_buffers=packed_num_buffers,
        )
        if device is None:
            index = torch.accelerator.current_device_index()
            if index is None:
                raise ValueError("HCCL trainer requires a current NPU device")
            device = torch.device("npu", index)
        self.device = device
        self.model_update_group = None
        self._state = "ready"

    @staticmethod
    def _broadcast_plan(meta: list[ParamMeta]) -> tuple[list[int], list[tuple[int, list[ParamMeta]]]]:
        # Upstream calls this on all trainer ranks before both rendezvous and send.
        ranks, slices = NCCLTrainerWeightTransferEngine._broadcast_plan(meta)
        if ranks != [0]:
            raise ValueError("HCCL requires trainer rank 0 as the first owner of every parameter")
        return ranks, slices

    def _open_trainer_endpoint(self, init_info: NCCLTrainerInitInfo) -> None:
        self.model_update_group = hccl_common.trainer_init(init_info, rank=self._group_rank)

    def send_weights(self) -> None:
        """Drive one round trip through upstream, refusing a dead group.

        A failed round trip leaves the HCCL group unusable, so the engine
        refuses further sends instead of hanging on a peer that never arrives.
        """
        if self._state != "ready":
            raise RuntimeError(f"HCCL trainer is {self._state}; create a new engine before sending again")
        try:
            # Non-senders participate in upstream's source gathers without
            # entering _broadcast. Bind their device for those collectives too.
            with torch.npu.device(self.device):
                super().send_weights()
        except BaseException:
            self._state = "failed"
            with suppress(Exception):
                self._release_group()
            raise

    def _broadcast(self, meta: list[ParamMeta], src: int) -> None:  # type: ignore[misc]
        """Broadcast one update slice from the single HCCL trainer sender.

        Upstream calls `_broadcast(meta, src)` once per broadcasting rank.
        HCCL keeps a single sender at group rank 0, which also drives the
        worker RPC in `_send_update`.
        """
        with torch.npu.device(self.device):
            if not self.is_sender:
                # Legacy callers can construct a non-sender without a rank.
                # trainer_init passes the rank, so upstream drains those gathers.
                source = self.source
                if source is not None:
                    for _ in source.iter_full():
                        pass
                return
            if self.model_update_group is None:
                raise RuntimeError("HCCL trainer communicator is not initialized")
            if src != 0:
                raise RuntimeError(f"HCCL weight transfer has a single trainer sender at group rank 0, got {src}.")
            assert self.source is not None
            pairs = self._checked_iter(self.source, meta)
            if self.packed:
                packed_broadcast_producer(
                    iterator=pairs,
                    group=self.model_update_group,
                    src=0,
                    post_iter_func=lambda item: item[1].detach().to(self.device).contiguous(),
                    buffer_size_bytes=self.packed_buffer_size_bytes,
                    num_buffers=self.packed_num_buffers,
                )
            else:
                stream = torch.npu.current_stream()
                for _name, tensor in pairs:
                    send = tensor.detach().to(self.device).contiguous()
                    self.model_update_group.broadcast(send, src=0, stream=stream)
                    # Keep the staging storage alive until HCCL has read it.
                    stream.synchronize()

    def _post_send_sync(self) -> None:
        """Wait for this rank's transfer work to land before returning."""
        if torch.npu.is_available():
            with torch.npu.device(self.device):
                torch.npu.current_stream().synchronize()

    def _release_group(self) -> None:
        # HCCL counterpart of NCCLTrainerWeightTransferEngine.shutdown: close
        # the communicator explicitly before dropping the reference.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is not None:
            group.close()

    def shutdown(self) -> None:
        self._state = "closed"
        self._release_group()
