# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HCCL adapters for upstream vLLM's dense NCCL weight-transfer engines.

Reload lifecycle, multi-source broadcast planning (``trainer_init``,
``_broadcast_plan``, ``send_weights``, ``_send_update``), metadata checks,
the load planner, and the worker init payload stay upstream. Only NPU
operations, the HCCL rendezvous, and the legacy per-update packed wire
parameters are local.
"""

import sys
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
from vllm.distributed.weight_transfer.packed_tensor import (
    chunk_capacity,
)
from vllm.distributed.weight_transfer.packed_tensor import (
    chunks as packed_chunks,
)
from vllm.logger import logger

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

if TYPE_CHECKING:
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator


try:
    from vllm.distributed.weight_transfer.nccl_common import (
        build_manifest,
        check_manifest,
        parse_metadata,
    )
except ImportError:
    # TODO: Drop the private helpers and local decoder once the oldest supported
    # vLLM exposes the manifest API in nccl_common (missing in v0.36.0).
    from vllm.distributed.weight_transfer.nccl_engine import _check_manifest as check_manifest
    from vllm.distributed.weight_transfer.nccl_engine import _manifest as build_manifest

    def parse_metadata(payload: list[tuple[str, str, list[int]]]) -> list[ParamMeta]:
        return [ParamMeta(name, getattr(torch, dtype), tuple(shape)) for name, dtype, shape in payload]


@dataclass
class HCCLTrainerInitInfo(NCCLTrainerInitInfo):
    """Upstream trainer contract, including packed transfers by default."""

    backend: ClassVar[str] = "hccl"

    def __post_init__(self) -> None:
        _validate_packed_params(self)


@dataclass
class HCCLWeightTransferUpdateInfo(NCCLWeightTransferUpdateInfo):
    """Upstream metadata and ``src`` rank plus legacy per-update packed wire params.

    Empty metadata lists reuse the previous update's metadata for the same
    ``(model, src)`` pair.
    """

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
        model_update_group: PyHcclCommunicator | None  # type: ignore[assignment]

    init_info_cls = HCCLWeightTransferInitInfo
    update_info_cls = HCCLWeightTransferUpdateInfo
    # Tests and alternate HCCL transports can swap the group constructor.
    _stateless_init_process_group = staticmethod(hccl_common.stateless_init_process_group)

    def init_transfer_engine(self, init_info: HCCLWeightTransferInitInfo) -> None:  # type: ignore[override]
        """Open the trainer<->worker HCCL group and remember the wire params.

        The init info stays around so `_wire_params` can tell "fixed at init"
        from "left to the update", which is what legacy trainers rely on.
        """
        self.shutdown()
        # Assign a fresh dict rather than calling clear() so
        # SparseHCCLWeightTransferEngine can delegate here without having run
        # NCCLWeightTransferEngine.__init__.
        self._last_update_info = {}
        if (
            isinstance(init_info.rank_offset, bool)
            or not isinstance(init_info.rank_offset, int)
            or init_info.rank_offset < 1
        ):
            raise ValueError(f"HCCL weight transfer requires integer rank_offset >= 1, got {init_info.rank_offset!r}")
        if (
            isinstance(init_info.world_size, bool)
            or not isinstance(init_info.world_size, int)
            or init_info.world_size <= init_info.rank_offset
        ):
            raise ValueError(
                f"HCCL weight transfer world_size ({init_info.world_size!r}) must be an integer exceeding "
                f"rank_offset ({init_info.rank_offset!r}) so at least one worker joins"
            )
        self._init_info = init_info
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
        # Unique rank across data-parallel groups; the trainer occupies the
        # ranks before `rank_offset`.
        parallel = self.parallel_config
        rank = parallel.data_parallel_index * parallel.world_size + parallel.rank + init_info.rank_offset
        with torch.npu.device(self.device):
            group = self._stateless_init_process_group(
                init_info.master_address,
                init_info.master_port,
                rank,
                init_info.world_size,
                device=torch.accelerator.current_device_index(),
            )
            self.model_update_group = group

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
                # Only the wire options are needed after parsing the manifest.
                self._init_info = copy(init_info)
                self._init_info.metadata = None
            except Exception:
                self.shutdown()
                raise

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
        src = update_info.src
        if isinstance(src, bool) or not isinstance(src, int) or not 0 <= src < self.rank_offset:
            raise ValueError(f"HCCL update src must be a sender rank in [0, {self.rank_offset}), got {src!r}.")
        params = self._wire_params(update_info)
        model = self.model
        load_weights = model.load_weights
        plan = self._plan
        if plan is not None and model is not self._default_model:
            plan = None
        if plan is not None:
            from vllm.model_executor.model_loader.reload import load_planned

            # Validate new metadata before caching it. Empty updates reuse a validated set.
            if update_info.names:
                assert self._plan_manifest is not None
                check_manifest(
                    self._plan_manifest,
                    (
                        (name, getattr(torch, dtype), shape)
                        for name, dtype, shape in zip(update_info.names, update_info.dtype_names, update_info.shapes)
                    ),
                )
            load_weights = partial(load_planned, model, plan)

        # Upstream main omits unchanged metadata after the first update. Keep
        # the cache keyed by (model, src), while resolving this round's wire
        # params above independently of the cached parameter metadata.
        key = (self.model, src)
        effective_info: NCCLWeightTransferUpdateInfo = update_info
        if update_info.names:
            self._last_update_info[key] = update_info
        else:
            effective_info = self._last_update_info.get(key, update_info)

        # The worker is handed an explicit NPU device, so bind it before touching
        # any stream: the packed helpers resolve the ambient device.
        with torch.npu.device(self.device):
            metadata = zip(effective_info.names, effective_info.shapes, effective_info.dtype_names)
            if params["packed"]:
                packed_broadcast_consumer(
                    iterator=((name, (shape, getattr(torch, dtype))) for name, shape, dtype in metadata),
                    group=self.model_update_group,
                    src=src,
                    post_unpack_func=load_weights,
                    load_plan=plan,
                    buffer_size_bytes=params["packed_buffer_size_bytes"],
                    num_buffers=params["packed_num_buffers"],
                )
            else:
                for name, shape, dtype in metadata:
                    weight = torch.empty(shape, dtype=getattr(torch, dtype), device=self.device)
                    self.model_update_group.broadcast(weight, src=src, stream=torch.npu.current_stream())
                    load_weights([(name, weight)])
                    # Allocation, broadcast, load_weights, and release stay on current_stream
                    # (FIFO stream order), matching upstream NCCLWeightTransferEngine without
                    # per-tensor host sync while releasing each buffer before the next empty().
                    del weight

    def update_weights(self, update_info: dict[str, Any]) -> None:
        """Run the inherited wrapper on the worker's assigned NPU."""
        # The inherited wrapper synchronizes the ambient device at the end.
        with torch.npu.device(self.device):
            super().update_weights(update_info)

    def shutdown(self) -> None:
        # The plan holds views of live parameters for this transfer session.
        self._plan = self._plan_metadata = self._plan_manifest = None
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

    def _open_trainer_endpoint(self, init_info: NCCLTrainerInitInfo) -> None:
        """Open this broadcaster's HCCL endpoint at its transfer-group rank."""
        with torch.npu.device(self.device):
            self.model_update_group = hccl_common.trainer_init(init_info, rank=self._group_rank)

    def send_weights(self) -> None:
        """Drive one round trip through upstream, refusing a dead group.

        A failed round trip leaves the HCCL group unusable, so the engine
        refuses further sends instead of hanging on a peer that never arrives.
        """
        if self._state != "ready":
            raise RuntimeError(f"HCCL trainer is {self._state}; create a new engine before sending again")
        try:
            with torch.npu.device(self.device):
                super().send_weights()
        except BaseException:
            self._state = "failed"
            self._release_group()
            raise

    def _broadcast(self, meta: list[ParamMeta], src: int) -> None:
        """Broadcast `meta` from group rank `src`: that rank sends from
        `iter_full()`, every other transfer-group member receives and discards."""
        if self.model_update_group is None:
            raise RuntimeError("HCCL trainer communicator is not initialized")
        with torch.npu.device(self.device):
            if src != self.model_update_group.rank:
                self._discard(meta, src)
                return
            assert self.source is not None
            pairs = self._checked_iter(self.source, meta)
            if self.packed:
                packed_broadcast_producer(
                    iterator=pairs,
                    group=self.model_update_group,
                    src=src,
                    post_iter_func=lambda item: item[1].detach().to(self.device).contiguous(),
                    buffer_size_bytes=self.packed_buffer_size_bytes,
                    num_buffers=self.packed_num_buffers,
                )
            else:
                stream = torch.npu.current_stream()
                for _name, tensor in pairs:
                    send = tensor.detach().to(self.device).contiguous()
                    self.model_update_group.broadcast(send, src=src, stream=stream)
                    # Keep the staging storage alive until HCCL has read it.
                    stream.synchronize()

    def _discard(self, meta: list[ParamMeta], src: int) -> None:
        """Receive another broadcaster's parameters over HCCL and drop them.

        In packed mode, reuse a single byte buffer on the current stream sized
        from upstream ``chunks()`` instead of running ``packed_broadcast_consumer``:
        discarded payloads need no unpacking, clones, or extra consumer streams,
        avoiding duplicate caching-allocator pools across producer and discard turns.
        """
        # TODO: Consider upstreaming the single-buffer packed discard and unpacked
        # explicit `del weight` / stream synchronization to
        # `NCCLTrainerWeightTransferEngine._discard`; once merged, this override
        # can be removed to inherit upstream `_discard` directly (keeping only
        # NPU device binding if still needed).
        if self.model_update_group is None:
            raise RuntimeError("HCCL trainer communicator is not initialized")
        with torch.npu.device(self.device):
            stream = torch.npu.current_stream()
            if self.packed:
                buf: torch.Tensor | None = None
                capacity = chunk_capacity(self.packed_buffer_size_bytes)
                specs = ((m.shape, m.dtype) for m in meta)
                for chunk in packed_chunks(specs, self.packed_buffer_size_bytes):
                    if not chunk.sent:
                        continue
                    if buf is None or buf.numel() < chunk.nbytes:
                        buf = None
                        alloc_bytes = capacity if chunk.full else chunk.nbytes
                        buf = torch.empty(alloc_bytes, dtype=torch.uint8, device=self.device)
                    self.model_update_group.broadcast(buf[: chunk.nbytes], src=src, stream=stream)
                    # Keep the receive buffer alive until HCCL has finished writing it.
                    stream.synchronize()
            else:
                # Keep this local NPU path instead of delegating to upstream _discard:
                # synchronizing before `del weight` protects async HCCL writes and
                # releases each buffer before the next empty(), avoiding 2x peak memory
                # on adjacent large tensors (upstream _discard does not `del weight`).
                for m in meta:
                    weight = torch.empty(m.shape, dtype=m.dtype, device=self.device)
                    self.model_update_group.broadcast(weight, src=src, stream=stream)
                    # Keep the receive buffer alive until HCCL has finished writing it.
                    stream.synchronize()
                    del weight

    def _post_send_sync(self) -> None:
        """Wait for this rank's transfer work to land before returning."""
        if torch.npu.is_available():
            with torch.npu.device(self.device):
                torch.npu.current_stream().synchronize()

    def _release_group(self) -> None:
        # HCCL counterpart of NCCLTrainerWeightTransferEngine.shutdown: close
        # the communicator explicitly before dropping the reference.
        group, self.model_update_group = getattr(self, "model_update_group", None), None
        if group is None:
            return
        in_exception = sys.exc_info()[0] is not None
        try:
            group.close()
        except Exception:
            if not in_exception:
                raise
            logger.warning("Failed to close HCCL communicator during error cleanup", exc_info=True)

    def shutdown(self) -> None:
        self._state = "closed"
        self._release_group()
