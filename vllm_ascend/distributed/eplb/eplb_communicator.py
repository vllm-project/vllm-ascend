# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Ascend communicators for asynchronous EPLB."""

import contextlib
import json
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from torch.distributed import P2POp, ProcessGroup, batch_isend_irecv
from vllm.distributed.eplb.eplb_communicator import (
    EplbCommunicator,
    TorchDistGlooStagedEplbCommunicator,
)
from vllm.distributed.eplb.rebalance_execute import TransferMetadata, move_from_buffer
from vllm.distributed.utils import is_weak_contiguous
from vllm.logger import logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.network_utils import get_ip, get_open_port, join_host_port

from vllm_ascend.device.device_config import is_950
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    empty_like_preserving_npu_format,
    is_internal_npu_format,
)

_HIXL_MEMORY_ALIGNMENT = 2 * 1024 * 1024
_HIXL_MAX_REGISTERED_REGIONS = 4000
_DEFAULT_HCCL_MAX_BATCH_BYTES = 128 * 1024 * 1024
_ACL_MEMCPY_DEVICE_TO_DEVICE = 3
# Also bounds the EPLB HIXL session initialization barrier, where every rank has
# to finish engine setup, metadata exchange, region registration and peer
# connection before the slowest rank releases the group. Rank startup skew grows
# with model size and cluster size (weight loading and engram host offload
# progress at different speeds per rank), so 300s aborts healthy but slow
# startups, e.g. an A3 deployment registering 170 regions / 34.5GiB. Keep enough
# headroom for the slowest rank while still bounding a genuinely hung transfer.
_TRANSFER_TIMEOUT_SECONDS = 1800
_STATUS_POLL_SECONDS = 0.0005
# Disable the HIXL relay buffer pool (default "4:8"): EPLB transfers large
# registered expert-weight blocks, which gain nothing from the relay path and
# only pay extra registration and teardown for the pool segments. Requires the
# same value on all engines, so it must be a fixed module-level option.
_HIXL_INIT_OPTIONS = {"BufferPool": "0:0"}

_ExpertMetadata = dict[tuple[int, int], tuple[tuple[int, ...], int]]
_PendingTransfers = dict[int, list[tuple[int, int, list[torch.Tensor]]]]
_AclCopy = tuple[int, int, int]


@dataclass(frozen=True)
class _RawSegment:
    nbytes: int
    addr: int | None = None
    byte_view: torch.Tensor | None = None
    keepalive: torch.Tensor | None = None


@dataclass(frozen=True)
class _HcclRound:
    send_ranges: list[tuple[int, int]]
    recv_ranges: list[tuple[int, int]]
    send_splits: list[int]
    recv_splits: list[int]
    actual_send_bytes: int
    actual_recv_bytes: int
    total_send: int
    total_recv: int


@dataclass(frozen=True)
class _HixlTransferTiming:
    launch_ms: float
    transfer_ms: float
    confirmation_ms: float
    request_count: int
    transfer_bytes: int


def _resolve_hixl_module() -> Any:
    """Return the official ``hixl`` Python package shipped with CANN.

    Ranks without it are degraded to torch_gloo by the group consensus in
    ``patch_eplb`` before any HIXL session is built.
    """
    try:
        import hixl  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("HIXL EPLB requires the official hixl Python package shipped with CANN") from error
    return hixl


def _derive_hixl_init_options(device: torch.device) -> dict[str, str]:
    """Auto-derive HIXL engine ``initialize`` options for this hardware.

    Starts from ``_HIXL_INIT_OPTIONS`` (which disables the relay buffer pool).
    On Ascend 950, also prefers ``PEER2PEER`` (fullmesh direct links) via
    ``GlobalResourceConfig``: CANN 9.3.0 flipped the HIXL default D2D link
    preference to ``PEER2NET`` (switch-fabric routing through the switch
    plane), and single-node Ascend 950 systems may leave that switch plane
    unprovisioned. In that case the auto-generated switch-plane edge still
    matches at the config level, but its link never comes up, so every
    cross-device ``connect`` hangs in CONNECTING and times out with error
    103901 while same-device HCCS links keep working. Preferring ``PEER2PEER``
    restores the pre-9.3.0 behaviour and stays safe on 950 multi-node
    superpods because the endpoint matcher falls back to switch-plane edges
    when no direct edge exists. See vllm-ascend PR #22496 for the same finding
    on Atlas 850.
    """
    options = dict(_HIXL_INIT_OPTIONS)
    try:
        if not is_950():
            return options
    except Exception:
        return options
    options["GlobalResourceConfig"] = json.dumps({"comm_resource_config.link_priority": "PEER2PEER"})
    logger.info("HIXL EPLB derived init options for Ascend 950 (device %s): %s", device, options)
    return options


def _view_cast_specs(views: Sequence[Any]) -> list[NzCastSpec | None]:
    return [getattr(view, "nz_cast_spec", None) for view in views]


def _npu_storage_format(tensor: Any) -> int | None:
    """Return the NPU format used to compare EPLB transfer layouts.

    CPU-only runs (unit tests) and non-NPU tensors have no format identity;
    ``None`` then keeps the layout key purely structural.
    """
    device = getattr(tensor, "device", None)
    if device is None or device.type != "npu":
        return None
    try:
        fmt = torch_npu.get_npu_format(tensor)
    except (RuntimeError, TypeError) as error:
        logger.debug("Cannot query the NPU storage format of %s: %s", tensor, error)
        return None

    # Flattened expert weights can retain NCHW (0) or NCDHW (30) even
    # though their contiguous rows match an ND receive buffer.
    if fmt in (0, 30) and tensor.ndim == 2 and tensor.is_contiguous() and tensor.storage_offset() == 0:
        return ACL_FORMAT_FRACTAL_ND
    return fmt


def _view_layout(view: Any) -> tuple[Any, ...]:
    """Describe the schema one weight view transfers each expert in.

    Strides and the NPU storage format are part of the identity: layers whose
    views differ only in strides or ACL format must not share a receive buffer.
    HIXL reads and ``copy_`` into the raw storage, so a cross-format or
    cross-stride buffer would silently corrupt the moved weights.
    """
    tensors = (view,) if hasattr(view, "data_ptr") else tuple(view)
    if not tensors:
        raise ValueError("an expert weight view must expose at least one tensor")
    first = tensors[0]
    for tensor in tensors[1:]:
        if (
            tuple(tensor.shape) != tuple(first.shape)
            or tuple(tensor.stride()) != tuple(first.stride())
            or tensor.dtype != first.dtype
        ):
            raise ValueError(
                "per-expert tensors in one expert weight view must share the "
                "shape, stride and dtype of the first tensor"
            )
    return (
        len(tensors),
        tuple(first.shape),
        tuple(first.stride()),
        first.dtype,
        getattr(view, "nz_cast_spec", None),
        _npu_storage_format(first),
    )


def _allocate_receive_buffer(layer_views: Sequence[Any]) -> list[Any]:
    """Return a receive buffer that keeps the layout of every view.

    ``empty_like`` of an ``EplbExpertTensorList`` goes through its
    ``__torch_function__``, which keeps the ACL storage format and the NZ cast
    spec of the source. Plain stacked tensors take the explicit NPU allocator
    instead: ACLNN-only devices force ``allow_internal_format=False`` and a
    bare ``empty_like`` silently converts internal formats to ND. The layout
    check below turns a silent mismatch into an error at registration.
    """
    buffer = [
        empty_like_preserving_npu_format(view) if hasattr(view, "data_ptr") else torch.empty_like(view)
        for view in layer_views
    ]
    allocated = tuple(_view_layout(tensor) for tensor in buffer)
    source = tuple(_view_layout(tensor) for tensor in layer_views)
    if allocated != source:
        raise RuntimeError(f"EPLB receive buffer does not keep the expert layout of its layer: {allocated} vs {source}")
    return buffer


def _group_receive_buffers(
    expert_buffer: Sequence[Any],
    all_expert_weights: Sequence[Sequence[Any]],
) -> tuple[list[Sequence[Any]], list[Sequence[Any]]]:
    """Return the receive buffer of every layer, and every distinct buffer.

    ``all_expert_weights`` is dense over the MoE layers and indexed by the MoE
    layer index, the same index upstream uses for ``expert_weights[layer_idx]``.
    ``expert_buffer`` must describe the first of them, and the layers sharing
    that expert layout reuse it. A model mixing quantization formats across MoE
    layers exports views of other shapes, and each further layout gets a buffer
    allocated from its first layer; every further layout thus costs one more
    full set of receive buffers for all local experts.

    Raises:
        ValueError: If the expert buffer does not describe the first MoE layer,
            which would let a layer receive into a buffer of another layout.
    """
    if not all_expert_weights:
        # No layer views describe the expected layout; the caller owns it.
        return [], [expert_buffer] if expert_buffer else []
    if not expert_buffer:
        raise ValueError("EPLB needs an expert receive buffer for the first MoE layer")
    buffer_layout = tuple(_view_layout(view) for view in expert_buffer)
    first_layout = tuple(_view_layout(view) for view in all_expert_weights[0])
    if buffer_layout != first_layout:
        raise ValueError(
            "EPLB expert receive buffer does not match the expert layout of the first MoE layer: "
            f"{buffer_layout} vs {first_layout}"
        )

    buffers_by_layer: list[Sequence[Any]] = []
    group_buffers: list[Sequence[Any]] = [expert_buffer]
    layouts: dict[tuple[Any, ...], Sequence[Any]] = {first_layout: expert_buffer}
    for layer_views in all_expert_weights:
        layout = tuple(_view_layout(view) for view in layer_views)
        if layout not in layouts:
            layouts[layout] = _allocate_receive_buffer(layer_views)
            group_buffers.append(layouts[layout])
        buffers_by_layer.append(layouts[layout])
    return buffers_by_layer, group_buffers


def _map_buffer_cast_specs(
    expert_buffers: Sequence[Sequence[Any]],
) -> tuple[dict[int, NzCastSpec], list[torch.Tensor]]:
    """Associate every parameterized receive buffer tensor with its cast.

    The buffers are allocated as ``empty_like`` of a layer's weight views, so a
    view cast with parameters hands its cast down to the buffer that receives
    into it. ``add_recv`` is given those exact tensor objects, which is what
    lets the receive path look the cast up by identity instead of tracking
    positions. The buffers are kept alive here so an identity cannot be reused
    by a later allocation.
    """
    specs: dict[int, NzCastSpec] = {}
    retained: list[torch.Tensor] = []
    for expert_buffer in expert_buffers:
        for view, spec in zip(expert_buffer, _view_cast_specs(expert_buffer)):
            if spec is None:
                continue
            for tensor in view:
                specs[id(tensor)] = spec
                retained.append(tensor)
    return specs, retained


class _LayoutReceiveBuffers:
    """Receive buffers selected by the expert layout of the layer being moved."""

    _expert_buffers_by_layer: list[Sequence[Any]]

    def _init_receive_buffers(
        self,
        expert_buffer: Sequence[Any],
        all_expert_weights: Sequence[Sequence[Any]],
    ) -> list[Sequence[Any]]:
        self._expert_buffers_by_layer, group_buffers = _group_receive_buffers(expert_buffer, all_expert_weights)
        return group_buffers

    def expert_buffer_for_layer(self, layer_idx: int) -> Sequence[Any]:
        """Return the receive buffer matching the expert layout of ``layer_idx``."""
        if not 0 <= layer_idx < len(self._expert_buffers_by_layer):
            raise RuntimeError(
                f"EPLB has no receive buffer for MoE layer {layer_idx}: "
                f"{len(self._expert_buffers_by_layer)} layers were registered"
            )
        return self._expert_buffers_by_layer[layer_idx]


def receive_buffer_for_layer(model_state: Any, layer_idx: int) -> Sequence[Any]:
    """Return the receive buffer matching the expert layout of ``layer_idx``."""
    communicator = model_state.communicator
    expert_buffer_for_layer = getattr(communicator, "expert_buffer_for_layer", None)
    if expert_buffer_for_layer is None:
        if isinstance(
            communicator, (AscendGlooEplbCommunicator, AscendHixlEplbCommunicator, AscendHcclEplbCommunicator)
        ):
            raise RuntimeError(
                f"{type(communicator).__name__} must implement expert_buffer_for_layer(): "
                "the layers of a mixed-quantization model cannot share one receive buffer"
            )
        logger.debug("EPLB communicator %s shares one expert buffer across layers", type(communicator).__name__)
        return model_state.expert_buffer
    return expert_buffer_for_layer(layer_idx)


class AscendGlooEplbCommunicator(_LayoutReceiveBuffers, TorchDistGlooStagedEplbCommunicator):
    """Gloo CPU-staging EPLB communicator for async mode on Ascend.

    Gloo uses CPU-side P2P and does not require the NCCL/HCCL buffer
    reservation collective that the upstream profile path runs. Disabling
    it also avoids passing Ascend's EplbExpertTensorList to all_gather,
    which does not implement the __torch_function__ protocol for
    distributed collectives.
    """

    def __init__(
        self,
        cpu_group: ProcessGroup,
        expert_buffer: Sequence[Any] = (),
        all_expert_weights: Sequence[Sequence[Any]] = (),
    ) -> None:
        super().__init__(cpu_group)
        # The async worker hands its own stream over through set_stream().
        self._stream: torch.Stream | None = None
        self._pinned_staging_buffers: dict[tuple[torch.dtype, tuple[int, ...]], list[torch.Tensor]] = {}
        # Keyed by the identity of the buffer tensors add_recv() receives, and
        # holding those buffers so no later allocation can reuse an identity.
        self._buffer_cast_specs, self._retained_buffers = _map_buffer_cast_specs(
            self._init_receive_buffers(expert_buffer, all_expert_weights)
        )

    def set_stream(self, stream: torch.Stream | None) -> None:
        self._stream = stream

    def _acquire_staging_buffer(
        self,
        tensor: torch.Tensor,
        buffer_indices: dict[tuple[torch.dtype, tuple[int, ...]], int],
    ) -> torch.Tensor:
        key = tensor.dtype, tuple(tensor.shape)
        buffer_index = buffer_indices.get(key, 0)
        buffers = self._pinned_staging_buffers.setdefault(key, [])
        if buffer_index == len(buffers):
            buffers.append(torch.empty_like(tensor, device="cpu", pin_memory=True))
        buffer_indices[key] = buffer_index + 1
        return buffers[buffer_index]

    def execute(self) -> None:
        if not self._ops:
            return

        stream = self._stream
        p2p_ops: list[P2POp] = []
        recv_staging: list[tuple[torch.Tensor, torch.Tensor]] = []
        buffer_indices: dict[tuple[torch.dtype, tuple[int, ...]], int] = {}
        try:
            with stream if stream is not None else contextlib.nullcontext():
                for operation, tensor, peer_rank in self._ops:
                    cpu_tensor = self._acquire_staging_buffer(tensor, buffer_indices)
                    if operation == "send":
                        cpu_tensor.copy_(tensor, non_blocking=True)
                        p2p_ops.append(
                            P2POp(
                                dist.isend,
                                cpu_tensor,
                                group=self._cpu_group,
                                group_peer=peer_rank,
                            )
                        )
                    else:
                        p2p_ops.append(
                            P2POp(
                                dist.irecv,
                                cpu_tensor,
                                group=self._cpu_group,
                                group_peer=peer_rank,
                            )
                        )
                        recv_staging.append((tensor, cpu_tensor))
        finally:
            self._ops.clear()

        with gpu_sync_allowed():
            sync_stream = stream if stream is not None else torch.accelerator.current_stream()
            sync_stream.record_event().synchronize()

        for request in batch_isend_irecv(p2p_ops):
            request.wait()

        with stream if stream is not None else contextlib.nullcontext():
            for dst_tensor, src_tensor in recv_staging:
                if is_internal_npu_format(dst_tensor):
                    # Ascend950 cannot copy CPU tensors directly into internal
                    # storage, so stage on device and convert there. The
                    # conversion has to reproduce the destination's own cast:
                    # its format can be a C0 variant that depends on the
                    # parameters, and copy_ refuses mismatched descriptions.
                    # TODO: Remove this workaround once copy_ supports H2D
                    # copies into NZ storage on Ascend950.
                    src_tensor = torch_npu.npu_format_cast(
                        src_tensor.to(dst_tensor.device, non_blocking=True),
                        ACL_FORMAT_FRACTAL_NZ,
                        **self._destination_cast_kwargs(dst_tensor),
                    )
                dst_tensor.copy_(src_tensor, non_blocking=True)

    def _destination_cast_kwargs(self, dst_tensor: torch.Tensor) -> dict[str, Any]:
        """Return how to rebuild an NZ source for one receive destination."""
        spec = self._buffer_cast_specs.get(id(dst_tensor))
        if spec is not None:
            return spec.cast_kwargs()
        dst_format = int(torch_npu.get_npu_format(dst_tensor))
        if dst_format == ACL_FORMAT_FRACTAL_NZ:
            return {}
        # Converting without the parameters would land on plain FRACTAL_NZ and
        # the copy below would fail with a description mismatch. Name the
        # missing contract instead: the quant method owning this weight has to
        # hand its cast over on the view it exports to EPLB.
        raise RuntimeError(
            f"Gloo EPLB cannot rebuild a receive destination in format {dst_format}: the quant method that "
            "built it does not report the NZ cast behind its get_eplb_weight_views() entry."
        )

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        return False


class _HixlSession:
    """Own registrations and connections for every model in one EPLB state."""

    def __init__(self, cpu_group: ProcessGroup) -> None:
        self._cpu_group = cpu_group
        self._rank = cpu_group.rank()
        self._world_size = cpu_group.size()
        self._group_error: Exception | None = None
        self._error: Exception | None = None
        self._engine: Any | None = None
        self._acl_context: Any = None
        self._init_options: dict[str, str] = {}
        self._registered_handles: list[int] = []
        self._storage_refs: list[Any] = []
        self._requests: list[int] = []
        self._remote_engines: dict[int, str] = {}
        self._usable = False
        self._initializing = False

    def initialize(self, communicators: dict[str, "AscendHixlEplbCommunicator"]) -> None:
        local_engine = ""
        local_meta: dict[str, _ExpertMetadata] = {}

        def preflight() -> None:
            self._hixl = _resolve_hixl_module()
            for key, communicator in communicators.items():
                if communicator._cpu_group is not self._cpu_group:
                    raise ValueError("HIXL EPLB models must share one CPU group")
                communicator._prepare()
                local_meta[key] = communicator._local_send_meta()
            self._device = next(iter(communicators.values()))._device
            if any(c._device != self._device for c in communicators.values()):
                raise ValueError("HIXL EPLB models must share one NPU device")
            self._init_options = _derive_hixl_init_options(self._device)

        def initialize_engine() -> None:
            import acl  # type: ignore[import-not-found, import-untyped]  # NPU worker runtime.

            nonlocal local_engine
            torch.npu.set_device(self._device)
            self._acl_context, status = acl.rt.get_context()
            self._check_status(status, "get ACL context")
            self._engine = self._hixl.Hixl()
            local_engine = join_host_port(get_ip(), get_open_port())
            self._check_status(self._engine.initialize(local_engine, self._init_options), "initialize")

        self._initializing = True
        for communicator in communicators.values():
            communicator._session = self
        try:
            self._initialize_phase(preflight, "preflight")
            self._initialize_phase(initialize_engine, "initialization")
            self._initialize_phase(
                lambda: self._exchange_remote_state(local_engine, communicators, local_meta), "metadata exchange"
            )
            tensors = [
                tensor
                for communicator in communicators.values()
                for views in (*communicator._all_expert_weights, communicator._expert_buffer)
                for tensor in communicator._iter_storage_tensors(views)
            ]
            self._initialize_phase(lambda: self._register_tensor_segments(tensors), "registration")
            self._connect_peers()
            self._usable = True
            self._initializing = False
            for communicator in communicators.values():
                # The session now pins storage; model states and communicators own the tensors.
                communicator._all_expert_weights = ()
                communicator._expert_buffer = ()
                communicator._log_initialized()
        except Exception:
            # The rollback below may replace this exception with a SystemExit,
            # so record the real initialization failure first: the raised
            # exception is serialized over RPC and its context is discarded.
            logger.exception("HIXL EPLB session initialization failed; rolling back")
            try:
                self.close()
            except Exception as cleanup_error:
                logger.error("HIXL EPLB session rollback failed; worker must terminate: %s", cleanup_error)
                # Keep the owner on the fatal exception chain until process exit.
                # An ordinary RPC exception is serialized and then discarded.
                cleanup_error.hixl_session = self  # type: ignore[attr-defined]
                raise SystemExit("HIXL initialization rollback failed; worker must terminate") from cleanup_error
            raise

    def check_usable(self) -> None:
        if not self._usable:
            raise RuntimeError("HIXL EPLB session is closed or failed") from self._error

    def _initialize_phase(self, operation: Callable[[], None], name: str) -> None:
        local_error: Exception | None = None
        try:
            operation()
        except Exception as error:
            local_error = error
        self._confirm_all_ranks(local_error, name)

    def _register_tensor_segments(self, tensors: Sequence[torch.Tensor]) -> None:
        """Register only aligned pages protected by live transferable storage.

        Expandable allocator segments can grow or shed free physical pages.
        Their snapshot size is therefore not a stable registration identity.
        Holding the underlying storage keeps these pages allocated, including
        when a tensor is rebound to another storage during model rebuilding.
        """
        regions: list[tuple[int, int]] = []
        for tensor in tensors:
            storage = tensor.untyped_storage()
            start = tensor.data_ptr()
            end = start + tensor.nbytes
            if tensor.nbytes <= 0 or not storage.data_ptr() <= start < end <= storage.data_ptr() + storage.nbytes():
                raise ValueError("HIXL EPLB tensor byte range must fit its underlying storage")
            self._storage_refs.append(storage)
            regions.append(
                (
                    start // _HIXL_MEMORY_ALIGNMENT * _HIXL_MEMORY_ALIGNMENT,
                    (end + _HIXL_MEMORY_ALIGNMENT - 1) // _HIXL_MEMORY_ALIGNMENT * _HIXL_MEMORY_ALIGNMENT,
                )
            )
        merged: list[tuple[int, int]] = []
        for start, end in sorted(regions):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        ordered_regions = [(start, end - start) for start, end in merged]
        if len(ordered_regions) > _HIXL_MAX_REGISTERED_REGIONS:
            raise ValueError(
                f"HIXL EPLB requires {len(ordered_regions)} registered memory regions after merging; "
                f"the maximum is {_HIXL_MAX_REGISTERED_REGIONS}"
            )
        if self._rank == 0:
            registered_bytes = sum(size for _, size in ordered_regions)
            logger.info(
                "Registering %d NPU memory regions (%.2f GiB) for HIXL EPLB.",
                len(ordered_regions),
                registered_bytes / 1024**3,
            )
        for start, size in ordered_regions:
            self._register_region(start, size)

    def _register_region(self, address: int, size: int) -> None:
        assert self._engine is not None
        status, handle = self._engine.register_mem(
            self._hixl.MemDesc(address, size),
            self._hixl.MemType.MEM_DEVICE,
        )
        self._check_status(status, f"register memory at {address:#x}, size={size}")
        self._registered_handles.append(handle)

    def _exchange_remote_state(
        self,
        local_engine: str,
        communicators: dict[str, "AscendHixlEplbCommunicator"],
        local_meta: dict[str, _ExpertMetadata],
    ) -> None:
        gathered: list[tuple[str, dict[str, _ExpertMetadata]] | None] = [None] * self._world_size
        torch.distributed.all_gather_object(gathered, (local_engine, local_meta), group=self._cpu_group)
        for peer_rank, peer_state in enumerate(gathered):
            if peer_rank == self._rank:
                continue
            if peer_state is None or list(peer_state[1]) != list(local_meta):
                raise RuntimeError(f"HIXL EPLB model order mismatch with rank {peer_rank}")
            for model_key, communicator in communicators.items():
                peer_meta = peer_state[1][model_key]
                if peer_meta.keys() != local_meta[model_key].keys():
                    raise RuntimeError(f"HIXL EPLB metadata mismatch with rank {peer_rank} for {model_key}")
                for key, (addresses, stride) in peer_meta.items():
                    if len(addresses) != communicator._num_local_experts:
                        raise RuntimeError(
                            f"HIXL EPLB expert count mismatch with rank {peer_rank} for {model_key}, {key}"
                        )
                    if stride != local_meta[model_key][key][1]:
                        raise RuntimeError(
                            f"HIXL EPLB tensor size mismatch with rank {peer_rank} for {model_key}, {key}"
                        )
                communicator._remote_send_meta[peer_rank] = peer_meta
            self._remote_engines[peer_rank] = peer_state[0]

    def _connect_peers(self) -> None:
        assert self._engine is not None
        local_error: Exception | None = None
        if self._rank == 0 and self._remote_engines:
            logger.info(
                "Connecting HIXL EPLB engine to %d peer ranks (timeout=%ds per peer).",
                len(self._remote_engines),
                _TRANSFER_TIMEOUT_SECONDS,
            )
        for peer_rank, remote_engine in self._remote_engines.items():
            try:
                self._check_status(
                    self._engine.connect(remote_engine, _TRANSFER_TIMEOUT_SECONDS * 1000),
                    f"connect to rank {peer_rank} ({remote_engine})",
                )
            except Exception as error:
                local_error = RuntimeError(
                    f"HIXL EPLB failed to connect to rank {peer_rank} ({remote_engine}): {error}. "
                    "Check HIXL/RDMA network connectivity or switch eplb_config.communicator to 'hccl' or 'torch_gloo'."
                )
                local_error.__cause__ = error
                break
        self._confirm_all_ranks(local_error, "connection")

    def _check_status(self, status: int, operation: str) -> None:
        if status != self._hixl.SUCCESS:
            raise RuntimeError(f"HIXL EPLB {operation} failed with status {status}")

    def _set_hixl_context(self) -> None:
        torch.npu.set_device(self._device)
        if self._acl_context is not None:
            import acl  # Lazy NPU runtime import.

            self._check_status(acl.rt.set_context(self._acl_context), "restore ACL context")

    def _confirm_all_ranks(self, local_error: Exception | None, operation: str) -> None:
        if self._group_error is not None:
            raise RuntimeError("HIXL EPLB CPU group failed; worker must terminate") from self._group_error
        completed = torch.tensor(int(local_error is None), dtype=torch.int32, device="cpu")
        try:
            work = torch.distributed.all_reduce(
                completed,
                group=self._cpu_group,
                async_op=True,
            )
            work.wait(timeout=timedelta(seconds=_TRANSFER_TIMEOUT_SECONDS))
        except Exception as error:
            self._group_error = error
            raise
        if local_error is not None:
            raise local_error
        if completed.item() != self._world_size:
            raise RuntimeError(f"HIXL EPLB {operation} failed on another rank")

    def _start_transfers(self, reads: dict[int, list[tuple[int, int, int]]]) -> None:
        assert self._engine is not None
        for src_rank, descriptors in reads.items():
            operations = [
                self._hixl.TransferOpDesc(
                    local_addr=local_addr,
                    remote_addr=remote_addr,
                    len=length,
                )
                for local_addr, remote_addr, length in descriptors
            ]
            status, request = self._engine.transfer_async(
                self._remote_engines[src_rank],
                self._hixl.TransferOp.READ,
                operations,
            )
            self._check_status(status, f"read from rank {src_rank}")
            self._requests.append(request)

    def _wait_for_transfers(self, requests: list[int]) -> None:
        assert self._engine is not None
        pending = set(requests)
        deadline = time.monotonic() + _TRANSFER_TIMEOUT_SECONDS
        while pending:
            for request in tuple(pending):
                status, transfer_status = self._engine.get_transfer_status(request)
                # CANN consumes terminal requests, including query failures.
                # Never query an invalidated handle again during shutdown.
                if status != self._hixl.SUCCESS or transfer_status != self._hixl.TransferStatus.WAITING:
                    pending.remove(request)
                    self._requests.remove(request)
                self._check_status(status, "query transfer")
                if transfer_status not in (self._hixl.TransferStatus.WAITING, self._hixl.TransferStatus.COMPLETED):
                    raise RuntimeError(f"HIXL EPLB transfer failed with state {transfer_status}")
            if pending:
                if time.monotonic() >= deadline:
                    raise TimeoutError("HIXL EPLB transfer timed out")
                time.sleep(_STATUS_POLL_SECONDS)

    def close(self) -> None:
        """Release the shared registrations only after every rank has drained."""
        if self._error is not None:
            raise RuntimeError("HIXL EPLB session failed; worker must terminate") from self._error
        if self._engine is None and not self._initializing:
            return
        self._usable = False
        try:
            local_error: Exception | None = None
            try:
                if self._engine is not None:
                    self._set_hixl_context()
                    self._wait_for_transfers(self._requests)
            except Exception as error:
                local_error = error
            self._confirm_all_ranks(local_error, "drain")
            for remote_engine in self._remote_engines.values():
                try:
                    assert self._engine is not None
                    status = self._engine.disconnect(remote_engine, 2000)
                    if status != getattr(self._hixl, "NOT_CONNECTED", None):
                        self._check_status(status, "disconnect")
                except Exception as error:
                    local_error = local_error or error
            # Outgoing completion alone does not prove incoming READs are done.
            self._confirm_all_ranks(local_error, "disconnect")
            try:
                while self._registered_handles:
                    assert self._engine is not None
                    handle = self._registered_handles[-1]
                    self._check_status(self._engine.deregister_mem(handle), f"deregister memory handle={handle}")
                    self._registered_handles.pop()
            except Exception as error:
                local_error = error
            self._confirm_all_ranks(local_error, "deregistration")
            try:
                if self._engine is not None:
                    status = self._engine.finalize()
                    if status is not None:
                        self._check_status(status, "finalize")
            except Exception as error:
                local_error = error
            self._confirm_all_ranks(local_error, "finalization")
        except Exception as error:
            self._error = error
            raise
        self._engine = None
        self._initializing = False
        self._storage_refs.clear()
        self._remote_engines.clear()


class AscendHixlEplbCommunicator(_LayoutReceiveBuffers, EplbCommunicator):
    """Keep model-specific READ metadata while the state owns HIXL resources."""

    receiver_initiated = True

    def __init__(
        self,
        cpu_group: ProcessGroup,
        all_expert_weights: Sequence[Sequence[Any]],
        expert_buffer: Sequence[Any],
    ) -> None:
        self._cpu_group = cpu_group
        self._rank = cpu_group.rank()
        self._world_size = cpu_group.size()
        self._all_expert_weights = all_expert_weights
        # HIXL READs land in the buffer of every layout, so the session has to register all of them.
        group_buffers = self._init_receive_buffers(expert_buffer, all_expert_weights)
        self._expert_buffer = tuple(view for group in group_buffers for view in group)
        self._stream: torch.Stream | None = None
        self._consumed_event: torch.Event | None = None
        self._session: _HixlSession | None = None
        self._remote_send_meta: dict[int, _ExpertMetadata] = {}
        self._expert_to_src_row: list[dict[int, int]] | None = None
        self._layer_idx: int | None = None
        self._pending_reads: dict[int, list[tuple[int, int, int]]] = {}
        self._pending_bytes = 0

    def _prepare(self) -> None:
        if not self._all_expert_weights or not self._all_expert_weights[0] or not self._expert_buffer:
            raise ValueError("HIXL EPLB requires expert weights and receive buffers")
        first_view = self._all_expert_weights[0][0]
        first_tensors = self._storage_tensors(first_view)
        if not first_tensors:
            raise ValueError("HIXL EPLB requires non-empty NPU expert tensors")
        first_tensor = first_tensors[0]
        if first_tensor.device.type != "npu" or first_tensor.ndim == 0 or first_tensor.shape[0] == 0:
            raise ValueError("HIXL EPLB requires non-empty NPU expert tensors")
        self._device = first_tensor.device
        self._num_local_experts = first_tensor.shape[0] if hasattr(first_view, "data_ptr") else len(first_tensors)
        self._validate_tensors(self._all_expert_weights, self._expert_buffer)

    def _require_session(self) -> _HixlSession:
        if self._session is None:
            raise RuntimeError("HIXL EPLB session must be initialized before migration")
        self._session.check_usable()
        return self._session

    def _validate_tensors(
        self,
        all_expert_weights: Sequence[Sequence[Any]],
        expert_buffer: Sequence[Any],
    ) -> None:
        for layer_views in all_expert_weights:
            for view in layer_views:
                self._validate_view(view)
        for view in expert_buffer:
            self._validate_view(view)

    @staticmethod
    def _storage_tensors(view: Any) -> tuple[torch.Tensor, ...]:
        return (view,) if hasattr(view, "data_ptr") else tuple(view)

    def _validate_view(self, view: Any) -> None:
        tensors = self._storage_tensors(view)
        if not tensors:
            raise ValueError("HIXL EPLB does not support empty expert weight views")
        if len(tensors) not in (1, self._num_local_experts):
            raise ValueError("HIXL EPLB weight views must contain one storage or one tensor per local expert")
        for tensor in tensors:
            self._validate_storage(tensor)
        if hasattr(view, "data_ptr"):
            if tensors[0].shape[0] != self._num_local_experts:
                raise ValueError("HIXL EPLB weight views must align their first dimension with local experts")
            if not tensors[0].is_contiguous():
                raise ValueError("HIXL EPLB stacked tensors must have contiguous expert rows")
        elif any(tensor.nbytes != tensors[0].nbytes for tensor in tensors[1:]):
            raise ValueError("HIXL EPLB per-expert tensors in one weight view must have equal sizes")

    def _validate_storage(self, tensor: torch.Tensor) -> None:
        if tensor.device != self._device or tensor.ndim == 0 or not is_weak_contiguous(tensor):
            raise ValueError("HIXL EPLB tensors must share one contiguous slot-aligned NPU layout")

    def _iter_storage_tensors(self, views: Sequence[Any]) -> Iterator[torch.Tensor]:
        for view in views:
            yield from self._storage_tensors(view)

    def _local_send_meta(self) -> _ExpertMetadata:
        local_meta: _ExpertMetadata = {}
        for layer_idx, layer_views in enumerate(self._all_expert_weights):
            for tensor_idx, view in enumerate(layer_views):
                tensors = self._storage_tensors(view)
                if hasattr(view, "data_ptr"):
                    tensor = tensors[0]
                    stride = tensor.nbytes // self._num_local_experts
                    addresses = tuple(tensor.data_ptr() + slot * stride for slot in range(self._num_local_experts))
                else:
                    stride = tensors[0].nbytes
                    addresses = tuple(tensor.data_ptr() for tensor in tensors)
                local_meta[(layer_idx, tensor_idx)] = addresses, stride

        return local_meta

    def set_stream(self, stream: torch.Stream | None) -> None:
        # HIXL owns its streams; restore the engine's initialization context.
        self._require_session()._set_hixl_context()
        self._stream = stream

    def set_consumed_event(self, event: torch.Event | None) -> None:
        """Set the recorded buffer-consumption dependency for one layer."""
        self._consumed_event = event

    def set_transfer_context(
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        # HIXL is receiver-initiated: it reads into the caller's tensor rows, so
        # the per-rank recv rows needed by push backends are unused here.
        del recv_rows
        self._require_session()
        if self._pending_reads:
            raise RuntimeError("HIXL EPLB started a layer with pending transfers")
        placement = np.asarray(old_indices).reshape(
            self._world_size,
            self._num_local_experts,
        )
        # A logical expert may appear in several slots of one rank (redundant
        # experts); keep the last one, they all hold the same weights.
        self._expert_to_src_row = [
            {int(expert_id): slot for slot, expert_id in enumerate(rank_experts) if expert_id != -1}
            for rank_experts in placement
        ]
        self._layer_idx = layer_idx

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,
    ) -> None:
        # Receiver-initiated HIXL READs access pre-registered live weights.
        pass

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,
    ) -> None:
        if self._expert_to_src_row is None or self._layer_idx is None:
            raise RuntimeError("set_transfer_context() must precede HIXL receives")
        src_slot = self._expert_to_src_row[src_rank][expert_id]
        peer_meta = self._remote_send_meta[src_rank]
        descriptors = self._pending_reads.setdefault(src_rank, [])
        for tensor_idx, tensor in enumerate(tensors):
            remote_addresses, remote_stride = peer_meta[(self._layer_idx, tensor_idx)]
            if tensor.nbytes != remote_stride:
                raise RuntimeError(f"HIXL EPLB receive size {tensor.nbytes} does not match remote size {remote_stride}")
            descriptors.append((tensor.data_ptr(), remote_addresses[src_slot], remote_stride))
            self._pending_bytes += remote_stride

    def execute(self) -> None:
        session = self._require_session()
        if self._layer_idx is None:
            raise RuntimeError("set_transfer_context() must precede HIXL execution")
        phase_started_at = time.perf_counter()
        local_error: Exception | None = None
        try:
            # HIXL's private streams bypass the EPLB stream's consumed-event
            # wait. Finish consumption before a READ reuses the buffer, without
            # waiting for unrelated work subsequently queued on the EPLB stream.
            with gpu_sync_allowed():
                if self._consumed_event is not None:
                    self._consumed_event.synchronize()
                else:
                    # First layer and callers without a consumption event.
                    stream = self._stream if self._stream is not None else torch.accelerator.current_stream()
                    stream.record_event().synchronize()
            session._start_transfers(self._pending_reads)
        except Exception as error:
            local_error = error
        launch_finished_at = time.perf_counter()
        request_count = len(session._requests)
        try:
            session._wait_for_transfers(session._requests)
        except Exception as error:
            local_error = local_error or error
        transfer_finished_at = time.perf_counter()
        try:
            # Publish the layer only after every one-sided READ is complete.
            # The foreground can then defer an unavailable result instead of
            # waiting for transfer safety during workspace commit.
            session._confirm_all_ranks(local_error, "transfer")
        except Exception as error:
            session._error = error
            session._usable = False
            raise
        finally:
            confirmed_at = time.perf_counter()
            self.__dict__.setdefault("_eplb_hixl_phase_timings", []).append(
                _HixlTransferTiming(
                    launch_ms=(launch_finished_at - phase_started_at) * 1000,
                    transfer_ms=(transfer_finished_at - launch_finished_at) * 1000,
                    confirmation_ms=(confirmed_at - transfer_finished_at) * 1000,
                    request_count=request_count,
                    transfer_bytes=self._pending_bytes,
                )
            )
            self._pending_reads.clear()
            self._pending_bytes = 0
            self._expert_to_src_row = None
            self._layer_idx = None

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        return False


def _cpu_byte_view(tensor: torch.Tensor) -> torch.Tensor:
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    raw.set_(tensor.untyped_storage(), tensor.storage_offset() * tensor.element_size(), (tensor.nbytes,))
    return raw


class AscendHcclEplbCommunicator(_LayoutReceiveBuffers, EplbCommunicator):
    """Synchronous NPU-to-NPU EPLB communicator over HCCL ``all_to_all_single``.

    Packs queued expert tensors as raw physical bytes into bounded transient
    round buffers without persistent staging memory or HIXL registration.
    """

    def __init__(
        self,
        device_group: ProcessGroup,
        cpu_group: ProcessGroup | None = None,
        expert_buffer: Sequence[Any] = (),
        all_expert_weights: Sequence[Sequence[Any]] = (),
        max_batch_bytes: int = _DEFAULT_HCCL_MAX_BATCH_BYTES,
    ) -> None:
        if max_batch_bytes <= 0:
            raise ValueError("max_batch_bytes must be positive")
        self._device_group = device_group
        self._cpu_group = cpu_group
        self._rank = device_group.rank()
        self._world_size = device_group.size()
        self._max_batch_bytes = max_batch_bytes
        self._stream: torch.Stream | None = None
        group_buffers = self._init_receive_buffers(expert_buffer, all_expert_weights)
        self._device: torch.device | None = None
        self._stacked_storage_layouts: dict[int, tuple[int, int, int, int]] = {}
        for layer_views in (*all_expert_weights, *group_buffers):
            for view in layer_views:
                self._index_view(view)
        self._pending_sends: _PendingTransfers = {}
        self._pending_recvs: _PendingTransfers = {}
        self._op_seq = 0

    def _index_view(self, view: Any) -> None:
        if not hasattr(view, "data_ptr"):
            if self._device is None and len(view):
                self._device = view[0].device
            return
        if self._device is None:
            self._device = view.device
        if view.ndim < 2 or view.shape[0] <= 0 or not is_internal_npu_format(view):
            return
        # Slicing a padded stacked internal-format tensor advances data_ptr()
        # by logical elements rather than physical slot stride; record the
        # per-slot byte stride from storage.nbytes() for physical addressing.
        if view.storage_offset() != 0:
            raise ValueError("HCCL EPLB stacked internal-format views must start at storage offset zero")
        storage = view.untyped_storage()
        num_slots = int(view.shape[0])
        storage_nbytes = int(storage.nbytes())
        if storage_nbytes <= 0 or storage_nbytes % num_slots:
            raise ValueError("HCCL EPLB internal-format storage must divide evenly into nonempty expert slots")
        self._stacked_storage_layouts[storage.data_ptr()] = (
            int(view.data_ptr()),
            num_slots,
            int(view[0].numel()),
            storage_nbytes // num_slots,
        )

    def set_stream(self, stream: torch.Stream | None) -> None:
        self._stream = stream

    def set_transfer_context(
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        if self._pending_sends or self._pending_recvs:
            raise RuntimeError("HCCL EPLB started a layer with pending transfers")

    def add_send(self, tensors: list[torch.Tensor], dst_rank: int, expert_id: int) -> None:
        if not 0 <= dst_rank < self._world_size:
            raise ValueError(f"Invalid HCCL EPLB destination rank {dst_rank}")
        self._pending_sends.setdefault(dst_rank, []).append((expert_id, self._op_seq, list(tensors)))
        self._op_seq += 1

    def add_recv(self, tensors: list[torch.Tensor], src_rank: int, expert_id: int) -> None:
        if not 0 <= src_rank < self._world_size:
            raise ValueError(f"Invalid HCCL EPLB source rank {src_rank}")
        self._pending_recvs.setdefault(src_rank, []).append((expert_id, self._op_seq, list(tensors)))
        self._op_seq += 1

    def _describe_internal_tensor(self, tensor: torch.Tensor) -> _RawSegment:
        storage = tensor.untyped_storage()
        layout = self._stacked_storage_layouts.get(storage.data_ptr())
        offset = tensor.storage_offset()
        if layout is None:
            if offset != 0:
                raise ValueError("HCCL EPLB standalone internal-format tensors must start at storage offset zero")
            return _RawSegment(nbytes=int(storage.nbytes()), addr=int(tensor.data_ptr()), keepalive=tensor)
        base_ptr, num_slots, logical_slot_elems, slot_bytes = layout
        if logical_slot_elems <= 0 or offset % logical_slot_elems:
            raise ValueError("HCCL EPLB internal-format tensor is not aligned to an expert slot")
        slot = offset // logical_slot_elems
        if not 0 <= slot < num_slots:
            raise ValueError(f"HCCL EPLB internal-format expert slot {slot} is out of range")
        return _RawSegment(nbytes=slot_bytes, addr=base_ptr + slot * slot_bytes, keepalive=tensor)

    def _describe_tensor(
        self,
        tensor: torch.Tensor,
        device: torch.device,
        *,
        for_recv: bool,
        deferred_copies: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> _RawSegment:
        if tensor.device != device:
            raise ValueError(f"HCCL EPLB tensors must be on the same device (expected {device}, got {tensor.device})")
        if tensor.device.type == "npu" and is_internal_npu_format(tensor):
            return self._describe_internal_tensor(tensor)
        if not tensor.is_contiguous():
            if for_recv:
                staging = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
                deferred_copies.append((tensor, staging))
                tensor = staging
            else:
                tensor = tensor.contiguous()
        nbytes = int(tensor.nbytes)
        if tensor.device.type == "npu":
            return _RawSegment(nbytes=nbytes, addr=int(tensor.data_ptr()), keepalive=tensor)
        return _RawSegment(nbytes=nbytes, byte_view=_cpu_byte_view(tensor), keepalive=tensor)

    def _describe_transfers(
        self,
        pending: _PendingTransfers,
        device: torch.device,
        deferred_copies: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        for_recv: bool,
    ) -> tuple[list[list[_RawSegment]], list[int]]:
        segments = []
        totals = []
        for peer in range(self._world_size):
            operations = sorted(pending.get(peer, ()), key=lambda item: item[0])
            peer_segments = [
                self._describe_tensor(tensor, device, for_recv=for_recv, deferred_copies=deferred_copies)
                for _, _, tensors in operations
                for tensor in tensors
            ]
            segments.append(peer_segments)
            totals.append(sum(segment.nbytes for segment in peer_segments))
        return segments, totals

    def _execution_device(self) -> torch.device:
        queued = (
            (seq, tensors[0].device)
            for pending in (self._pending_sends, self._pending_recvs)
            for operations in pending.values()
            for _, seq, tensors in operations
            if tensors
        )
        _, device = min(queued, default=(self._op_seq, self._device))
        if device is not None:
            return device
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device(f"npu:{torch.npu.current_device()}")
        return torch.device("cpu")

    def _global_max_bytes(self, local_max_bytes: int, device: torch.device) -> int:
        if self._cpu_group is not None:
            total = torch.tensor([local_max_bytes], dtype=torch.int64, device="cpu")
            dist.all_reduce(total, op=dist.ReduceOp.MAX, group=self._cpu_group)
            return int(total.item())
        with gpu_sync_allowed():
            total = torch.tensor([local_max_bytes], dtype=torch.int64, device=device)
            dist.all_reduce(total, op=dist.ReduceOp.MAX, group=self._device_group)
            return int(total.item())

    @staticmethod
    def _iter_chunks(
        segments: list[list[_RawSegment]],
        ranges: list[tuple[int, int]],
        splits: list[int],
    ) -> Iterator[tuple[_RawSegment, int, int, int]]:
        buffer_offset = 0
        for peer_segments, (start, end), split in zip(segments, ranges, splits):
            position = 0
            for segment in peer_segments:
                if position >= end:
                    break
                left = max(start, position)
                right = min(end, position + segment.nbytes)
                if left < right:
                    yield segment, left - position, buffer_offset + left - start, right - left
                position += segment.nbytes
            buffer_offset += split

    @staticmethod
    def _copy_chunks(
        npu_stream: tuple[torch.Stream, int] | None,
        buffer: torch.Tensor,
        chunks: Iterator[tuple[_RawSegment, int, int, int]],
        *,
        for_recv: bool,
        drain_stream: bool,
    ) -> None:
        if npu_stream is None:
            for segment, seg_off, buf_off, length in chunks:
                assert segment.byte_view is not None
                raw = segment.byte_view[seg_off : seg_off + length]
                packed = buffer[buf_off : buf_off + length]
                if for_recv:
                    raw.copy_(packed)
                else:
                    packed.copy_(raw)
            return

        buffer_ptr = buffer.data_ptr()

        def copies() -> Iterator[_AclCopy]:
            for segment, seg_off, buf_off, length in chunks:
                assert segment.addr is not None
                src, dst = segment.addr + seg_off, buffer_ptr + buf_off
                if for_recv:
                    src, dst = dst, src
                yield dst, src, length

        AscendHcclEplbCommunicator._copy_acl(npu_stream, copies(), drain_stream=drain_stream)

    @staticmethod
    def _copy_acl(npu_stream: tuple[torch.Stream, int], copies: Iterator[_AclCopy], *, drain_stream: bool) -> None:
        import acl

        stream, stream_ptr = npu_stream
        if drain_stream:
            # Drain torch_npu's host TaskQueue before issuing direct ACL copies.
            with gpu_sync_allowed():
                stream.synchronize()
        completed = False
        try:
            for dst, src, length in copies:
                status = acl.rt.memcpy_async(dst, length, src, length, _ACL_MEMCPY_DEVICE_TO_DEVICE, stream_ptr)
                if status != 0:
                    raise RuntimeError(f"HCCL EPLB acl.rt.memcpy_async failed with status {status}")
            completed = True
        finally:
            # Always wait for submitted ACL copies before transient buffers are
            # released or reused, while preserving the first failure on error.
            with contextlib.nullcontext() if completed else contextlib.suppress(Exception):
                status = acl.rt.synchronize_stream(stream_ptr)
                if status != 0:
                    raise RuntimeError(f"HCCL EPLB acl.rt.synchronize_stream failed with status {status}")

    @staticmethod
    def _duplicate_rows(metadata: TransferMetadata, new_indices: np.ndarray, ep_rank: int) -> list[tuple[int, int]]:
        count = metadata.recv_count
        if count == 0:
            return []
        num_local_experts = metadata.is_unchanged.shape[0]
        base = ep_rank * num_local_experts
        local_experts = new_indices[base + np.arange(num_local_experts, dtype=np.int32)]
        duplicate_mask = np.logical_and(
            np.logical_and(~metadata.is_unchanged, ~metadata.is_received_locally),
            np.logical_and(~metadata.recv_primary_mask, local_experts != -1),
        )
        dup_dst_rows = np.nonzero(duplicate_mask)[0]
        if not dup_dst_rows.size:
            return []
        dup_experts = local_experts[dup_dst_rows]
        prim_experts = metadata.recv_expert_ids[:count]
        order = np.argsort(prim_experts, kind="stable")
        prim_experts_sorted = prim_experts[order]
        prim_dsts_sorted = metadata.recv_dst_rows[:count][order]
        pos = np.searchsorted(prim_experts_sorted, dup_experts)
        valid = np.logical_and(
            pos < prim_experts_sorted.shape[0],
            prim_experts_sorted[np.minimum(pos, prim_experts_sorted.shape[0] - 1)] == dup_experts,
        )
        return list(zip(dup_dst_rows[valid].tolist(), prim_dsts_sorted[pos[valid]].tolist()))

    def _describe_commit_copy(self, dst: torch.Tensor, src: torch.Tensor) -> _AclCopy | None:
        if dst.device.type != "npu" or dst.device != src.device:
            return None
        dst_internal = is_internal_npu_format(dst)
        src_internal = is_internal_npu_format(src)
        if dst_internal and src_internal:
            dst_segment = self._describe_internal_tensor(dst)
            src_segment = self._describe_internal_tensor(src)
            if dst_segment.nbytes != src_segment.nbytes:
                raise ValueError("HCCL EPLB internal-format source and destination byte sizes differ")
            assert dst_segment.addr is not None and src_segment.addr is not None
            return dst_segment.addr, src_segment.addr, dst_segment.nbytes
        if (
            not dst_internal
            and not src_internal
            and dst.is_contiguous()
            and src.is_contiguous()
            and dst.dtype == src.dtype
            and dst.nbytes == src.nbytes
        ):
            return dst.data_ptr(), src.data_ptr(), dst.nbytes
        return None

    @staticmethod
    def _append_acl_copy(copies: list[_AclCopy], copy: _AclCopy) -> None:
        dst, src, length = copy
        if length == 0:
            return
        if copies:
            prev_dst, prev_src, prev_len = copies[-1]
            if prev_dst + prev_len == dst and prev_src + prev_len == src:
                copies[-1] = (prev_dst, prev_src, prev_len + length)
                return
        copies.append(copy)

    def commit_from_buffer(
        self,
        expert_weights: Sequence[torch.Tensor],
        expert_weights_buffers: list[torch.Tensor],
        transfer_metadata: TransferMetadata,
        new_indices: np.ndarray,
        ep_rank: int,
    ) -> None:
        """Copy moved expert weights from the receive buffer into live storage.

        On NPU, coalesces contiguous physical-byte copies (both primaries and
        duplicate replicas read from ``expert_weights_buffers``) through
        ``acl.rt.memcpy_async`` to avoid per-slot format-aware PyTorch copy
        overhead. Strided ND views fall back to ``copy_``, and CPU tensors
        delegate to upstream ``move_from_buffer``.
        """
        metadata = transfer_metadata
        dest_mask = np.logical_and(
            ~metadata.is_unchanged, np.logical_or(metadata.is_received_locally, metadata.recv_primary_mask)
        )
        dest_rows = np.nonzero(dest_mask)[0].tolist()
        duplicates = self._duplicate_rows(metadata, new_indices, ep_rank)
        row_pairs = [(row, row) for row in dest_rows] + duplicates
        if not expert_weights or not row_pairs:
            return
        first = expert_weights[0]
        if not hasattr(first, "device"):
            first = first[0]
        if first.device.type != "npu":
            move_from_buffer(expert_weights, expert_weights_buffers, metadata, new_indices, ep_rank)
            return

        acl_copies: list[_AclCopy] = []
        torch_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        for weight, buffer in zip(expert_weights, expert_weights_buffers):
            for dst_row, src_row in row_pairs:
                dst, src = weight[dst_row], buffer[src_row]
                copy = self._describe_commit_copy(dst, src)
                if copy is None:
                    torch_copies.append((dst, src))
                else:
                    self._append_acl_copy(acl_copies, copy)

        if acl_copies:
            self._copy_acl(self._resolve_npu_stream(), iter(acl_copies), drain_stream=True)
        if torch_copies:
            with self._stream if self._stream is not None else contextlib.nullcontext():
                for dst, src in torch_copies:
                    dst.copy_(src, non_blocking=True)

    def _resolve_npu_stream(self) -> tuple[torch.Stream, int]:
        # Generic torch.Stream lacks .npu_stream; fall back to the active NPU stream.
        stream: Any = self._stream if self._stream is not None else torch.npu.current_stream()
        stream_ptr = getattr(stream, "npu_stream", None)
        if stream_ptr is None:
            stream = torch.npu.current_stream()
            stream_ptr = stream.npu_stream
        return stream, stream_ptr

    def _plan_round(
        self,
        send_totals: list[int],
        recv_totals: list[int],
        round_idx: int,
        num_rounds: int,
    ) -> _HcclRound:
        send_ranges = [
            (round_idx * total // num_rounds, (round_idx + 1) * total // num_rounds) for total in send_totals
        ]
        recv_ranges = [
            (round_idx * total // num_rounds, (round_idx + 1) * total // num_rounds) for total in recv_totals
        ]
        send_splits = [end - start for start, end in send_ranges]
        recv_splits = [end - start for start, end in recv_ranges]
        actual_send_bytes = sum(send_splits)
        actual_recv_bytes = sum(recv_splits)
        # Pad a 1-byte self-loop on empty sends/recvs so HCCL never sees a
        # zero-length collective buffer while peer split offsets stay aligned.
        padding = int(actual_send_bytes == 0 or actual_recv_bytes == 0)
        if padding:
            send_splits[self._rank] += padding
            recv_splits[self._rank] += padding
        return _HcclRound(
            send_ranges=send_ranges,
            recv_ranges=recv_ranges,
            send_splits=send_splits,
            recv_splits=recv_splits,
            actual_send_bytes=actual_send_bytes,
            actual_recv_bytes=actual_recv_bytes,
            total_send=actual_send_bytes + padding,
            total_recv=actual_recv_bytes + padding,
        )

    def execute(self) -> None:
        pending_sends = self._pending_sends
        pending_recvs = self._pending_recvs
        try:
            device = self._execution_device()
            deferred_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
            with self._stream if self._stream is not None else contextlib.nullcontext():
                sends, send_totals = self._describe_transfers(pending_sends, device, deferred_copies, for_recv=False)
                recvs, recv_totals = self._describe_transfers(pending_recvs, device, deferred_copies, for_recv=True)
                global_max_bytes = self._global_max_bytes(max(sum(send_totals), sum(recv_totals)), device)
                if global_max_bytes == 0:
                    return
                num_rounds = (global_max_bytes + self._max_batch_bytes - 1) // self._max_batch_bytes
                rounds = [self._plan_round(send_totals, recv_totals, idx, num_rounds) for idx in range(num_rounds)]
                max_send_bytes = max(plan.total_send for plan in rounds)
                max_recv_bytes = max(plan.total_recv for plan in rounds)
                # Reuse one transient send/recv pool across rounds. After an
                # unpack round, the ACL sync has already drained TaskQueue;
                # after a send-only round, all_to_all_single is still queued so
                # the next pack must drain before overwriting send_pool.
                send_pool = torch.empty(max_send_bytes, dtype=torch.uint8, device=device)
                recv_pool = torch.empty(max_recv_bytes, dtype=torch.uint8, device=device)
                npu_stream = self._resolve_npu_stream() if device.type == "npu" else None
                task_queue_drained = False
                for plan in rounds:
                    send_buf = send_pool[: plan.total_send]
                    recv_buf = recv_pool[: plan.total_recv]
                    if plan.actual_send_bytes:
                        self._copy_chunks(
                            npu_stream,
                            send_buf,
                            self._iter_chunks(sends, plan.send_ranges, plan.send_splits),
                            for_recv=False,
                            drain_stream=not task_queue_drained,
                        )
                        task_queue_drained = True
                    dist.all_to_all_single(
                        recv_buf,
                        send_buf,
                        output_split_sizes=plan.recv_splits,
                        input_split_sizes=plan.send_splits,
                        group=self._device_group,
                    )
                    task_queue_drained = False
                    if plan.actual_recv_bytes:
                        self._copy_chunks(
                            npu_stream,
                            recv_buf,
                            self._iter_chunks(recvs, plan.recv_ranges, plan.recv_splits),
                            for_recv=True,
                            drain_stream=not task_queue_drained,
                        )
                        task_queue_drained = True
                for dst_tensor, staging in deferred_copies:
                    dst_tensor.copy_(staging, non_blocking=True)
        finally:
            self._pending_sends = {}
            self._pending_recvs = {}
            self._op_seq = 0

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        return False
