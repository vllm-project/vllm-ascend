# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ascend transport for the upstream M2N weight-transfer protocol."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator
from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import HCCLLibrary, hcclDataTypeEnum
from vllm_ascend.distributed.weight_transfer.hccl_m2n_packed import (
    _PackedSlot,
    plan_packed_batches,
    transfer_packed_parameters,
)
from vllm_ascend.distributed.weight_transfer.hccl_m2n_transport import (
    TransferPiece,
    plan_rank_transfers,
    transfer_parameter,
)

try:
    from vllm.distributed.weight_transfer.m2n_common import (
        DESTINATION_SHARD_AXIS,
        REPLICATE,
        REPLICATED,
        M2NAgreementRejected,
        M2NLayout,
        M2NMesh,
        M2NParamMeta,
        M2NTransferRoute,
        M2NWireParam,
        Placements,
        agree_destination_placements,
        build_m2n_transfer_routes,
        check_complete_plan_agreement,
        check_runtime_ready_agreement,
        check_source_plan_agreement,
        check_transferable,
        expected_local_shape,
        resolve_layout,
        source_plan_digest,
        validate_layout,
    )
    from vllm.distributed.weight_transfer.m2n_common import (
        SUPPORTED_DTYPES as UPSTREAM_SUPPORTED_DTYPES,
    )
    from vllm.distributed.weight_transfer.m2n_engine import (
        M2NWeightTransferEngine,
        M2NWeightTransferInitInfo,
        M2NWeightTransferUpdateInfo,
    )
    from vllm.distributed.weight_transfer.m2n_layout import M2NDestination, accepted_placements, plan_destination
    from vllm.distributed.weight_transfer.m2n_trainer import M2NTrainerInitInfo, M2NTrainerWeightTransferEngine
    from vllm.distributed.weight_transfer.nccl_common import (
        NCCLWeightTransferInitInfo,
        stateless_init_metadata_group,
        worker_init_metadata_group,
    )
    from vllm.model_executor.model_loader.reload import plan_loads
    from vllm.model_executor.model_loader.reload.direct import direct_reload_active, mark_loaded
except ImportError as exc:
    raise ImportError(
        "hccl_m2n requires vLLM with M2N transfer routes and destination agreement (e.g. vLLM commit 9d86a6a3)."
    ) from exc

if TYPE_CHECKING:
    from vllm.distributed.utils import StatelessProcessGroup
    from vllm.distributed.weight_transfer.base import WeightSource


def _format_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _is_hccl_dtype(dtype: torch.dtype) -> bool:
    try:
        hcclDataTypeEnum.from_torch(dtype)
    except ValueError:
        return False
    return True


SUPPORTED_DTYPES: frozenset[torch.dtype] = frozenset(
    dtype for dtype in UPSTREAM_SUPPORTED_DTYPES if _is_hccl_dtype(dtype)
)
ACL_FORMAT_ND = 2
_MAX_STAGING_BYTES = 512 * 1024 * 1024


def _hccl_routes(params: Sequence[M2NWireParam], dst_mesh: M2NMesh, world_size: int) -> tuple[M2NTransferRoute, ...]:
    routes = build_m2n_transfer_routes(
        params,
        num_trainer_ranks=dst_mesh.start_rank,
        world_size=world_size,
        dst_mesh_dims=dst_mesh.dims,
    )
    # PyHcclCommunicator uses the full metadata group in global rank order.
    if len(routes) != 1 or routes[0].members != tuple(range(world_size)):
        raise ValueError("hccl_m2n requires a single route owned by all trainers in rank order")
    return routes


def _validate_hccl_options(info: HCCLM2NTrainerInitInfo | HCCLM2NWeightTransferInitInfo) -> None:
    if info.nccl_unique_ids_b64 is not None or info.max_cta is not None:
        raise ValueError("hccl_m2n uses TCP rendezvous and does not accept NCCL runtime options")
    if type(info.packed_buffer_size_bytes) is not int or info.packed_buffer_size_bytes < 0:
        raise ValueError("hccl_m2n packed_buffer_size_bytes must be a nonnegative integer")


def _plan_digest(source_digest: str, packed_buffer_size_bytes: int) -> str:
    # Both the peer policy and packing budget affect the wire pairing.
    digest = f"{source_digest}:hccl-stable-peers-v1"
    return f"{digest}:packed:{packed_buffer_size_bytes}" if packed_buffer_size_bytes else digest


@dataclass(kw_only=True)
class HCCLM2NTrainerInitInfo(M2NTrainerInitInfo):
    backend: ClassVar[str] = "hccl_m2n"
    # Budget in logical checkpoint bytes per batch, with 0 disabling batching.
    # In packed mode the source must preserve each yielded shard until the
    # update finishes, since packing consumes several yielded shards together.
    packed_buffer_size_bytes: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_hccl_options(self)


@dataclass(kw_only=True)
class HCCLM2NWeightTransferInitInfo(M2NWeightTransferInitInfo):
    packed_buffer_size_bytes: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_hccl_options(self)


def _is_nd(tensor: torch.Tensor) -> bool:
    import torch_npu

    return tensor.device.type == "npu" and torch_npu.get_npu_format(tensor) == ACL_FORMAT_ND


def _require_nd(tensor: torch.Tensor) -> None:
    if not _is_nd(tensor):
        raise ValueError("hccl_m2n requires ND tensors on NPU")


def _validate_hccl_source_meta(meta: M2NParamMeta) -> None:
    if meta.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"hccl_m2n does not support {meta.dtype} for {meta.name!r}")
    check_transferable(meta.name, meta.dtype, meta.shape)
    expected_local_shape(meta)


def _validate_hccl_destination_layout(
    meta: M2NParamMeta,
    dst_mesh: M2NMesh,
    placement: Placements | None,
) -> None:
    dst = resolve_layout(dst_mesh, placement, f"parameter '{meta.name}' destination placements")
    validate_layout(*dst, meta.shape, f"parameter '{meta.name}' destination layout")


def _validate_hccl_transfer_plan(
    metas: Sequence[M2NParamMeta],
    dst_mesh: M2NMesh,
    dst_placements: Sequence[Placements | None],
) -> None:
    """Validate layouts using upstream checks without NCCL kernel shard caps."""
    if len(dst_placements) != len(metas):
        raise ValueError(f"destination plan has {len(dst_placements)} parameters, expected {len(metas)}")
    for meta, placement in zip(metas, dst_placements):
        _validate_hccl_source_meta(meta)
        _validate_hccl_destination_layout(meta, dst_mesh, placement)


def _hccl_candidate_placements(meta: M2NParamMeta, mesh: M2NMesh) -> list[Placements | None]:
    """Supported destination placements without NCCL's MAX_SOURCE_SHARDS cap."""
    try:
        _validate_hccl_source_meta(meta)
    except ValueError:
        return []
    shards = mesh.dims[DESTINATION_SHARD_AXIS]
    choices: list[Placements | None] = [
        (REPLICATE, dim) for dim, extent in enumerate(meta.shape) if shards > 1 and extent % shards == 0
    ]
    choices.append(REPLICATED)
    accepted: list[Placements | None] = []
    for placement in choices:
        try:
            _validate_hccl_destination_layout(meta, mesh, placement)
        except ValueError:
            continue
        accepted.append(placement)
    return accepted


def _collect_demoted_plan_names(
    model: torch.nn.Module,
    plan: Any,
    metas: Sequence[M2NParamMeta],
) -> set[str]:
    """Demote modules holding precast_fp32_weight or non-ND target tensors."""
    precast_modules = {name for name, module in model.named_modules() if getattr(module, "precast_fp32_weight", False)}
    fallback_modules: set[str] = set(precast_modules)
    meta_modules: dict[str, set[str]] = {}
    for meta in metas:
        entry = plan.entries.get(meta.name)
        writes = entry.writes if entry is not None else None
        dest = plan.get_dest(meta.name)
        if not writes or dest is None:
            continue
        modules = {write.module for write in writes}
        meta_modules[meta.name] = modules
        if any(not _is_nd(tensor) for _, tensor in dest):
            fallback_modules.update(modules)
    return {name for name, modules in meta_modules.items() if modules & fallback_modules}


def _check_hccl_runtime(device: torch.device | None, *, resolve_current: bool = False) -> torch.device:
    if device is None and resolve_current:
        device = torch.device("npu", torch.npu.current_device())
    if device is None or device.type != "npu" or device.index is None:
        raise ValueError("hccl_m2n needs an assigned NPU device")
    HCCLLibrary().require_batch_send_recv()
    return device


def _create_hccl_communicator(group: StatelessProcessGroup, device: torch.device | None) -> PyHcclCommunicator:
    assert device is not None
    communicator = PyHcclCommunicator(group, device)
    if not communicator.available or communicator.disabled:
        raise RuntimeError("HCCL M2N communicator is unavailable")
    return communicator


def _agree_complete_plan(
    group: StatelessProcessGroup,
    metas: Sequence[M2NParamMeta],
    source_digest: str,
    dst_mesh: M2NMesh,
    placements: Sequence[Placements | None],
    local_error: str | None = None,
    *,
    packed_buffer_size_bytes: int = 0,
) -> tuple[list[tuple[TransferPiece, ...]], tuple[range, ...]]:
    pieces: list[tuple[TransferPiece, ...]] = []
    batches: tuple[range, ...] = ()
    if local_error is None:
        try:
            _validate_hccl_transfer_plan(metas, dst_mesh, placements)
            pieces = [
                plan_rank_transfers(
                    meta.shape,
                    meta.source_layout,
                    M2NLayout(dst_mesh, placement),
                    group.rank,
                    param_index=index,
                )
                for index, (meta, placement) in enumerate(zip(metas, placements, strict=True))
            ]
            batches = plan_packed_batches(metas, packed_buffer_size_bytes)
        except Exception as exc:
            local_error = _format_error(exc)
    digest = _plan_digest(source_digest, packed_buffer_size_bytes)
    check_complete_plan_agreement(group, digest, dst_mesh, placements, local_error)
    return pieces, batches


@dataclass
class _TransferSession:
    group: PyHcclCommunicator
    pieces: list[tuple[TransferPiece, ...]]
    batches: tuple[range, ...] = ()
    packed_buffer_size_bytes: int = 0
    comm_stream: torch.npu.Stream | None = None
    plan_agreed: bool = True
    slots: tuple[_PackedSlot, _PackedSlot] | None = field(default=None, init=False)
    _fallback_buffers: dict[int, torch.Tensor] = field(default_factory=dict, init=False)
    _fallback_bytes: int = field(default=0, init=False)
    _fallback_stream: torch.npu.Stream | None = field(default=None, init=False)
    # On a failed non-packed stream drain, keep tensors alive until process exit
    # because raw HCCL pointers are invisible to PyTorch's NPU allocator.
    _unsynchronized_tensors: ClassVar[list[torch.Tensor]] = []

    def close(self) -> None:
        self.comm_stream = None
        self.slots = None
        self._fallback_buffers.clear()
        self._fallback_bytes = 0
        self._fallback_stream = None
        self.group.close()

    def fallback_buffer(self, index: int, meta: M2NParamMeta, stream: torch.npu.Stream) -> torch.Tensor:
        # The loader may retain multiple weights. Never alias different indices
        # and cap persistent storage even for a fully replicated checkpoint.
        buffer = self._fallback_buffers.get(index)
        if buffer is None:
            buffer = torch.empty(meta.shape, dtype=meta.dtype, device=self.group.device)
            if self._fallback_bytes + buffer.nbytes > _MAX_STAGING_BYTES:
                return buffer
            self._fallback_buffers[index] = buffer
            self._fallback_bytes += buffer.nbytes
        if self._fallback_stream is not None and self._fallback_stream != stream:
            stream.wait_stream(self._fallback_stream)
        self._fallback_stream = stream
        return buffer

    def finalize_plan(
        self,
        group: StatelessProcessGroup,
        metas: Sequence[M2NParamMeta],
        source_digest: str,
        dst_mesh: M2NMesh,
        placements: Sequence[Placements | None],
        local_error: str | None = None,
    ) -> None:
        self.pieces, self.batches = _agree_complete_plan(
            group,
            metas,
            source_digest,
            dst_mesh,
            placements,
            local_error,
            packed_buffer_size_bytes=self.packed_buffer_size_bytes,
        )
        self.plan_agreed = True

    @staticmethod
    def _drain_keepalive(stream: torch.npu.Stream, keepalive: list[torch.Tensor]) -> None:
        if not keepalive:
            return
        try:
            stream.synchronize()
        except BaseException:
            _TransferSession._unsynchronized_tensors.extend(keepalive)
            raise
        finally:
            # On failure the class owns the references. Do not drain them twice.
            keepalive.clear()

    def transfer(
        self,
        stream: torch.npu.Stream,
        tensors: Iterator[torch.Tensor],
        *,
        send: bool,
        indices: Sequence[int] | None = None,
        metas: Sequence[M2NParamMeta] | None = None,
        needs_host_sync: Sequence[bool] | None = None,
    ) -> Generator[torch.Tensor, None, None]:
        if indices is None:
            selected_pieces: Sequence[tuple[TransferPiece, ...]] = self.pieces
            selected_batches: Sequence[range] = self.batches
        else:
            selected_pieces = [self.pieces[index] for index in indices]
            if self.packed_buffer_size_bytes and metas is None:
                raise ValueError("hccl_m2n packed subset transfer requires parameter metadata")
            selected_batches = (
                plan_packed_batches([metas[index] for index in indices], self.packed_buffer_size_bytes)
                if metas is not None
                else ()
            )

        if selected_batches:
            if self.comm_stream is None:
                self.comm_stream = torch.npu.Stream(device=self.group.device)
            if self.slots is None:
                self.slots = (_PackedSlot(), _PackedSlot())
            yield from transfer_packed_parameters(
                self.group,
                stream,
                tensors,
                selected_pieces,
                selected_batches,
                send=send,
                comm_stream=self.comm_stream,
                slots=self.slots,
                needs_host_sync=needs_host_sync,
            )
            return

        # Bound in-flight staging/keepalive memory (e.g. large staged MoE weights).
        keepalive: list[torch.Tensor] = []
        keepalive_bytes = 0
        try:
            for index, (tensor, pieces) in enumerate(zip(tensors, selected_pieces, strict=True)):
                sync_now = not send and (needs_host_sync is None or needs_host_sync[index])
                before = len(keepalive)
                transfer_parameter(self.group, stream, tensor, pieces, send=send, sync=False, keepalive=keepalive)
                if sync_now:
                    self._drain_keepalive(stream, keepalive)
                    keepalive_bytes = 0
                else:
                    keepalive_bytes += sum(t.numel() * t.element_size() for t in keepalive[before:])
                yield tensor
                if keepalive_bytes >= _MAX_STAGING_BYTES:
                    self._drain_keepalive(stream, keepalive)
                    keepalive_bytes = 0
        finally:
            self._drain_keepalive(stream, keepalive)


def _open_session(
    group: StatelessProcessGroup,
    device: torch.device | None,
    local_error: str | None = None,
    *,
    resolve_current_device: bool = False,
    packed_buffer_size_bytes: int = 0,
) -> _TransferSession:
    """Validate runtime readiness before HCCL init; defer destination planning."""
    resolved_device = device
    if local_error is None:
        try:
            resolved_device = _check_hccl_runtime(device, resolve_current=resolve_current_device)
        except Exception as exc:
            local_error = _format_error(exc)
    check_runtime_ready_agreement(group, local_error)
    communicator = None
    init_error = None
    try:
        communicator = _create_hccl_communicator(group, resolved_device)
    except Exception as exc:
        init_error = exc
    try:
        error = _format_error(init_error) if init_error is not None else None
        check_runtime_ready_agreement(group, error, "communicator_init")
    except BaseException as exc:
        if communicator is not None:
            with suppress(Exception):
                communicator.close()
        if init_error is not None:
            raise exc from init_error
        raise
    assert communicator is not None
    return _TransferSession(communicator, [], packed_buffer_size_bytes=packed_buffer_size_bytes, plan_agreed=False)


class HCCLM2NTrainerWeightTransferEngine(M2NTrainerWeightTransferEngine):
    """Reuse upstream orchestration and send local shards over HCCL."""

    _metas: list[M2NParamMeta]
    _wire_params: list[M2NWireParam]
    init_info_cls = HCCLM2NTrainerInitInfo
    _failed: bool = False
    _handle: _TransferSession | None = None
    group: PyHcclCommunicator | None = None

    def _worker_init_info(self, init_info: HCCLM2NTrainerInitInfo) -> dict[str, Any]:
        payload = super()._worker_init_info(init_info)
        if init_info.packed_buffer_size_bytes:
            payload = {**payload, "packed_buffer_size_bytes": init_info.packed_buffer_size_bytes}
        return payload

    def _initialize(self, init_info: HCCLM2NTrainerInitInfo, source: WeightSource) -> None:
        self._trainer_rank = init_info.rank
        self._num_trainer_ranks = init_info.num_trainer_ranks
        dst_mesh = M2NMesh(init_info.destination_mesh_dims, self._num_trainer_ranks)
        routes: tuple[M2NTransferRoute, ...] = ()
        source_error = None
        try:
            if not source.implements_iter_local():
                raise TypeError("hccl_m2n requires a WeightSource with iter_local()")
            self._prepare_source_plan(source, self._num_trainer_ranks)
            routes = _hccl_routes(self._wire_params, dst_mesh, init_info.world_size)
        except Exception as exc:
            source_error = _format_error(exc)
            self._wire_params = []
            self._source_digest = source_plan_digest([])

        executor = None
        worker_init = None
        session = None
        reservation = init_info.listen_socket
        pause = ExitStack()
        try:
            pause.enter_context(self._pause_for_init())
            if self.is_sender:
                executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hccl-m2n-init")
                worker_init = executor.submit(
                    self.client.init_weight_transfer_engine, self._worker_init_info(init_info)
                )
            metadata_group = stateless_init_metadata_group(
                init_info.master_address,
                init_info.master_port,
                self.rank,
                init_info.world_size,
                listen_socket=reservation,
            )

            digest = check_source_plan_agreement(
                metadata_group, self._wire_params, expected_digest=self._source_digest, local_error=source_error
            )
            self._dst_mesh = dst_mesh
            self._source_digest = digest
            session = _open_session(
                metadata_group,
                None,
                resolve_current_device=True,
                packed_buffer_size_bytes=init_info.packed_buffer_size_bytes,
            )
            self._sync_trainer_init_outcome(metadata_group, worker_init, pause)
        except BaseException:
            if session is not None:
                with suppress(Exception):
                    session.close()
            raise
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            if reservation is not None:
                reservation.close()
                init_info.listen_socket = None
            pause.close()

        assert session is not None
        self._metadata_group = metadata_group
        self._routes = routes
        self.group = session.group
        self._handle = session

    def _agree_hccl_destination_plan(self, session: _TransferSession) -> None:
        assert self._metadata_group is not None and self._dst_mesh is not None
        candidates = [_hccl_candidate_placements(meta, self._dst_mesh) for meta in self._metas]
        placements = agree_destination_placements(self._metadata_group, self._metas, self._dst_mesh, candidates)
        session.finalize_plan(self._metadata_group, self._metas, self._source_digest, self._dst_mesh, placements)
        self._dst_placements = placements

    @torch.no_grad()
    def _send(self) -> None:
        session = self._handle
        assert session is not None
        assert self.source is not None
        if not session.plan_agreed:
            self._agree_hccl_destination_plan(session)
        source = self.source
        device = session.group.device

        def local_shards() -> Iterator[torch.Tensor]:
            for (name, shard), meta in zip(source.iter_local(), self._metas, strict=True):
                if name != meta.name or shard.dtype != meta.dtype or shard.shape != expected_local_shape(meta):
                    raise ValueError(f"hccl_m2n source yielded a shard that differs from the plan for {meta.name!r}")
                if shard.device != device:
                    raise ValueError(f"hccl_m2n source shard {name!r} must be on {device}")
                _require_nd(shard)
                yield shard

        with torch.npu.device(device):
            torch.npu.synchronize(device)
            stream = torch.npu.current_stream(device)
            for _ in session.transfer(stream, local_shards(), send=True):
                pass

    def send_weights(self) -> None:
        if self._failed or self._handle is None:
            raise RuntimeError("hccl_m2n trainer session is not ready")
        try:
            super().send_weights()
        except BaseException:
            self._failed = True
            raise

    def _abort_data_plane(self) -> None:
        # The upstream abort path expects a CUDA handle with destroy().
        session, self._handle = self._handle, None
        self._routes = ()
        self.group = None
        if session is not None:
            session.close()

    def shutdown(self) -> None:
        self._abort_data_plane()
        self._metadata_group = None
        self._dst_placements = []
        self._dst_mesh = None
        self._metas = []
        self._wire_params = []
        self._source_digest = ""
        self._failed = False


class HCCLM2NWeightTransferEngine(M2NWeightTransferEngine):
    """Receive local shards directly or reconstruct checkpoint weights for the loader."""

    _metas: list[M2NParamMeta]
    _index: dict[str, int]
    init_info_cls = HCCLM2NWeightTransferInitInfo
    _failed: bool = False
    _handle: _TransferSession | None = None
    _allow_direct: bool = False

    def _compute_allow_direct(self, init_info: HCCLM2NWeightTransferInitInfo) -> bool:
        config = self.parallel_config
        expected_tp_mesh = (config.data_parallel_size, config.tensor_parallel_size)
        return (
            config.pipeline_parallel_size == 1
            and config.world_size == config.tensor_parallel_size
            and not config.enable_eplb
            and tuple(init_info.dst_mesh_dims) == expected_tp_mesh
        )

    def _validate_dst_mesh(self, init_info: HCCLM2NWeightTransferInitInfo, dst_mesh: M2NMesh) -> None:
        config = self.parallel_config
        # Match upstream _worker_group_rank: every PP stage joins HCCL,
        # even when it only consumes its own weights via the fallback loader.
        expected_workers = config.data_parallel_size * config.world_size
        if dst_mesh.size != expected_workers:
            raise ValueError(
                f"hccl_m2n dst_mesh_dims {tuple(init_info.dst_mesh_dims)} must cover {expected_workers} workers"
            )

    def init_transfer_engine(self, init_info: HCCLM2NWeightTransferInitInfo) -> None:
        if self._failed or self._handle is not None:
            raise RuntimeError("hccl_m2n requires a fresh worker session")
        metadata_group = worker_init_metadata_group(
            NCCLWeightTransferInitInfo(
                master_address=init_info.master_address,
                master_port=init_info.master_port,
                rank_offset=init_info.worker_rank_offset or init_info.rank_offset,
                world_size=init_info.world_size,
            ),
            self.parallel_config,
        )
        dst_mesh = M2NMesh(tuple(init_info.dst_mesh_dims), init_info.rank_offset)
        wire_params: tuple[M2NWireParam, ...] = ()
        routes: tuple[M2NTransferRoute, ...] = ()
        source_error = None
        try:
            wire_params = init_info.parse_wire_params()
            self._prepare_source_plan(wire_params)
            routes = _hccl_routes(wire_params, dst_mesh, init_info.world_size)
        except Exception as exc:
            source_error = _format_error(exc)
        digest = check_source_plan_agreement(
            metadata_group, wire_params, expected_digest=init_info.source_digest, local_error=source_error
        )

        self._routes = routes
        self._dst_mesh = dst_mesh
        self._source_digest = digest
        init_error = None
        try:
            self._validate_dst_mesh(init_info, dst_mesh)
            self._allow_direct = self._compute_allow_direct(init_info)
        except Exception as exc:
            init_error = _format_error(exc)

        self._handle = _open_session(
            metadata_group,
            self.device,
            local_error=init_error,
            packed_buffer_size_bytes=init_info.packed_buffer_size_bytes,
        )
        self._metadata_group = metadata_group

    def _compute_placement_masks(
        self,
        mesh: M2NMesh,
        worker: int,
        candidates: Sequence[list[Placements | None]],
    ) -> tuple[Any, set[str], list[int]]:
        if not (self._allow_direct and direct_reload_active(self.model)):
            return None, set(), [1 << options.index(REPLICATED) for options in candidates]
        plan = plan_loads(self.model, self._metas)
        demoted_names = _collect_demoted_plan_names(self.model, plan, self._metas)
        masks = [
            (1 << options.index(REPLICATED))
            if meta.name in demoted_names
            else accepted_placements(plan.get_boxes(meta.name), meta, mesh, options, worker)
            for meta, options in zip(self._metas, candidates, strict=True)
        ]
        return plan, demoted_names, masks

    def _build_destinations(
        self,
        mesh: M2NMesh,
        worker: int,
        plan: Any,
        demoted_names: set[str],
        placements: Sequence[Placements | None],
    ) -> list[M2NDestination]:
        destinations: list[M2NDestination] = []
        for meta, placement in zip(self._metas, placements, strict=True):
            if plan is None or meta.name in demoted_names:
                destinations.append(M2NDestination("fallback", placement, shape=meta.shape))
                continue
            dst = plan_destination(placement, plan.get_dest(meta.name), meta, mesh, worker)
            writes = plan.entries[meta.name].writes or ()
            dst.loaded = tuple(f"{w.module}.{w.tensor}" if w.module else w.tensor for w in writes)
            destinations.append(dst)
        return destinations

    def _agree_hccl_destination_plan(self, session: _TransferSession, local_error: str | None = None) -> None:
        group, mesh = self._metadata_group, self._dst_mesh
        if group is None or mesh is None:
            raise RuntimeError(
                "hccl_m2n destination agreement failed on the transport; "
                "call shutdown_weight_transfer_engine() and re-initialize"
            )
        worker = group.rank - mesh.start_rank
        candidates = [_hccl_candidate_placements(meta, mesh) for meta in self._metas]
        plan = None
        demoted_names: set[str] = set()
        masks: list[int] | None = None
        error = local_error
        if error is None:
            try:
                plan, demoted_names, masks = self._compute_placement_masks(mesh, worker, candidates)
            except Exception as exc:
                error = _format_error(exc)

        placements = agree_destination_placements(group, self._metas, mesh, candidates, masks, error)
        destinations: list[M2NDestination] = []
        error = None
        try:
            destinations = self._build_destinations(mesh, worker, plan, demoted_names, placements)
        except Exception as exc:
            error = _format_error(exc)

        session.finalize_plan(group, self._metas, self._source_digest, mesh, placements, error)
        self._parameter_destinations = destinations
        self._metadata_group = None

    def _guard_npu_call(self, fn: Callable[..., Any], *args: Any) -> None:
        try:
            with torch.npu.device(self.device):
                fn(*args)
        except BaseException:
            if self._handle is not None:
                self._failed = True
            raise

    def start_weight_update(self) -> None:
        self._require_session()
        self._guard_npu_call(super().start_weight_update)

    def update_weights(self, update_info: dict[str, Any]) -> None:
        self._guard_npu_call(super().update_weights, update_info)

    @torch.no_grad()
    def receive_weights(self, update_info: M2NWeightTransferUpdateInfo) -> None:
        session = self._require_session()
        requested_indices: list[int] = []
        preflight_error: str | None = None
        try:
            requested_indices = [index for _, index in super()._requested_indices(update_info)]
            start = self._next_parameter_index
            if requested_indices != list(range(start, start + len(requested_indices))):
                raise ValueError("hccl_m2n requires contiguous manifest order")
            # Sender batches are fixed by the full manifest. A partial receive
            # must end on a batch boundary to preserve HCCL message sizes.
            stop = start + len(requested_indices)
            if session.packed_buffer_size_bytes and start < stop < len(self._metas):
                batches = session.batches if session.plan_agreed else plan_packed_batches(
                    self._metas, session.packed_buffer_size_bytes
                )
                if any(batch.start < stop < batch.stop for batch in batches):
                    raise ValueError("hccl_m2n receive range splits a packed batch")
        except Exception as exc:
            if session.plan_agreed:
                raise
            preflight_error = _format_error(exc)

        if not session.plan_agreed:
            try:
                self._agree_hccl_destination_plan(session, preflight_error)
            except M2NAgreementRejected:
                with suppress(Exception):
                    self.shutdown()
                raise
            except BaseException:
                self._metadata_group = None
                raise

        is_full_order = requested_indices == list(range(len(self._metas)))
        stream = torch.npu.current_stream(self.device)
        transferred = 0
        needs_host_sync = [self._parameter_destinations[index].kind == "fallback" for index in requested_indices]

        def buffers() -> Iterator[torch.Tensor]:
            for index in requested_indices:
                meta = self._metas[index]
                destination = self._parameter_destinations[index]
                if destination.kind == "direct":
                    assert destination.tensor is not None
                    yield destination.tensor
                elif destination.kind == "staged":
                    yield torch.empty(destination.shape, dtype=meta.dtype, device=self.device)
                else:
                    yield session.fallback_buffer(index, meta, stream)

        received = session.transfer(
            stream,
            buffers(),
            send=False,
            indices=None if is_full_order else requested_indices,
            metas=self._metas,
            needs_host_sync=needs_host_sync,
        )

        def receive() -> Iterator[tuple[str, torch.Tensor]]:
            nonlocal transferred
            for index, buffer in zip(requested_indices, received, strict=True):
                meta = self._metas[index]
                destination = self._parameter_destinations[index]
                if destination.kind == "fallback":
                    yield meta.name, buffer
                elif destination.kind == "staged":
                    for slices, target in destination.copies:
                        target.copy_(buffer[slices].reshape(target.shape))
                    for target_name in destination.loaded:
                        mark_loaded(self.model, target_name)
                else:
                    for target_name in destination.loaded:
                        mark_loaded(self.model, target_name)
                # A fallback is consumed only when the loader resumes the iterator.
                transferred += 1

        has_fallback = any(needs_host_sync)
        with closing(received):
            if has_fallback:
                self.model.load_weights(receive())
            else:
                for _ in receive():
                    pass
        if transferred != len(requested_indices):
            raise RuntimeError("The model loader did not consume the complete hccl_m2n update")
        self._next_parameter_index += transferred

    def finish_weight_update(self) -> None:
        self._require_session()
        if self._next_parameter_index != len(self._metas):
            self._guard_npu_call(super().finish_weight_update)
            return

        # The trainer can replay one complete update after a reload error.
        # Only allow that replay if all pending NPU work drained successfully.
        replay_safe = False
        try:
            with torch.npu.device(self.device):
                try:
                    super().finish_weight_update()
                except Exception:
                    torch.npu.synchronize(self.device)
                    replay_safe = True
                    raise
        except BaseException:
            self._failed = not replay_safe
            raise

    def _require_session(self) -> _TransferSession:
        if self._failed or self._handle is None:
            raise RuntimeError("hccl_m2n worker session is not ready")
        return self._handle

    def shutdown(self) -> None:
        session, self._handle = self._handle, None
        self._metadata_group = None
        self._parameter_destinations = []
        self._metas = []
        self._dst_mesh = None
        self._index = {}
        self._allow_direct = False
        self._source_digest = ""
        self._next_parameter_index = 0
        self._routes = ()
        self._failed = False
        if session is not None:
            session.close()
