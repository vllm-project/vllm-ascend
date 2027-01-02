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
        for peer_rank, remote_engine in self._remote_engines.items():
            try:
                self._check_status(
                    self._engine.connect(remote_engine, _TRANSFER_TIMEOUT_SECONDS * 1000),
                    f"connect to rank {peer_rank}",
                )
            except Exception as error:
                local_error = local_error or error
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
        expert_buffer: Sequence[Any] = (),
        direct_slot_mode: bool = False,
    ) -> None:
        self._cpu_group = cpu_group
        self._rank = cpu_group.rank()
        self._world_size = cpu_group.size()
        self._all_expert_weights = all_expert_weights
        self._direct_slot_mode = bool(direct_slot_mode)
        self._staged_fallback_active = False
        if self._direct_slot_mode and not expert_buffer:
            self._expert_buffers_by_layer = [()] * len(all_expert_weights)
            self._expert_buffer: tuple[Any, ...] = ()
        else:
            # HIXL READs land in the buffer of every layout, so the session has to register all of them.
            group_buffers = self._init_receive_buffers(expert_buffer, all_expert_weights)
            self._expert_buffer = tuple(view for group in group_buffers for view in group)
        self._quiesced_local_slots: set[tuple[int, int]] | None = None
        self._stream: torch.Stream | None = None
        self._consumed_event: torch.Event | None = None
        self._session: _HixlSession | None = None
        self._remote_send_meta: dict[int, _ExpertMetadata] = {}
        self._expert_to_src_row: list[dict[int, int]] | None = None
        self._layer_idx: int | None = None
        self._pending_reads: dict[int, list[tuple[int, int, int]]] = {}
        self._pending_bytes = 0

    def _prepare(self) -> None:
        if not self._all_expert_weights or not self._all_expert_weights[0]:
            raise ValueError("HIXL EPLB requires expert weights")
        if not self._direct_slot_mode and not self._expert_buffer:
            raise ValueError("HIXL EPLB requires a receive buffer")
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

    def set_direct_wave_context(
        self,
        quiesced_local_slots: Sequence[tuple[int, int]],
        *,
        wave: Any | None = None,
        live_routing_table: Any | None = None,
        live_replica_counts: Any | None = None,
    ) -> None:
        if not self._direct_slot_mode:
            raise RuntimeError("direct wave context requires direct_slot_mode=True")
        if wave is not None and live_routing_table is not None and live_replica_counts is not None:
            from vllm_ascend.distributed.eplb.zero_copy_planner import assert_wave_targets_detached

            with gpu_sync_allowed():
                tbl_list = (
                    live_routing_table.detach().cpu().tolist()
                    if hasattr(live_routing_table, "detach")
                    else live_routing_table
                )
                cnt_list = (
                    live_replica_counts.detach().cpu().tolist()
                    if hasattr(live_replica_counts, "detach")
                    else live_replica_counts
                )
            assert_wave_targets_detached(
                wave,
                tbl_list,
                cnt_list,
                self._world_size,
                self._num_local_experts,
            )
        self._quiesced_local_slots = {(int(rank), int(slot)) for rank, slot in quiesced_local_slots}

    def add_recv_direct(
        self,
        layer_idx: int,
        dst_slot: int,
        src_rank: int,
        src_slot: int,
        live_dst_views: Sequence[Any],
    ) -> None:
        if not self._direct_slot_mode:
            raise RuntimeError("add_recv_direct requires direct_slot_mode=True")
        if self._quiesced_local_slots is None:
            raise RuntimeError("set_direct_wave_context() must precede direct receives")
        key = (self._rank, int(dst_slot))
        if key not in self._quiesced_local_slots:
            raise RuntimeError(f"direct destination slot {key} was not quiesced")
        if not 0 <= int(src_rank) < self._world_size:
            raise ValueError(f"invalid source rank {src_rank}")
        if not 0 <= int(src_slot) < self._num_local_experts:
            raise ValueError(f"invalid source slot {src_slot}")
        peer_meta = self._remote_send_meta.get(int(src_rank))
        if peer_meta is None:
            raise RuntimeError(f"missing HIXL metadata for source rank {src_rank}")
        if not live_dst_views:
            raise ValueError("direct receive requires destination weight views")
        self._layer_idx = int(layer_idx)
        descriptors = self._pending_reads.setdefault(int(src_rank), [])
        for tensor_idx, view in enumerate(live_dst_views):
            dst_tensors = self._storage_tensors(view)
            if len(dst_tensors) == 1 and hasattr(view, "data_ptr"):
                dst_tensor = dst_tensors[0].narrow(0, int(dst_slot), 1)
                dst_stride = dst_tensors[0].nbytes // self._num_local_experts
            else:
                if not 0 <= int(dst_slot) < len(dst_tensors):
                    raise ValueError(f"invalid destination slot {dst_slot}")
                dst_tensor = dst_tensors[int(dst_slot)]
                dst_stride = dst_tensor.nbytes
            remote_addresses, remote_stride = peer_meta[(int(layer_idx), tensor_idx)]
            if dst_stride != remote_stride or dst_tensor.nbytes != remote_stride:
                raise RuntimeError(
                    f"HIXL direct receive size {dst_tensor.nbytes} does not match remote stride {remote_stride}"
                )
            descriptors.append((dst_tensor.data_ptr(), remote_addresses[int(src_slot)], remote_stride))
            self._pending_bytes += remote_stride

    def can_use_staged_fallback(self, layer_indices: Sequence[int]) -> bool:
        """Return True iff registered staged receive buffers exist for every changed layer."""
        if not self._expert_buffer:
            return False
        return all(bool(self.expert_buffer_for_layer(int(layer_idx))) for layer_idx in layer_indices)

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
        if self._direct_slot_mode:
            if getattr(self, "_staged_fallback_active", False):
                if self._layer_idx is None:
                    raise RuntimeError("set_transfer_context() must precede staged HIXL fallback execution")
            elif self._quiesced_local_slots is None:
                raise RuntimeError("set_direct_wave_context() must precede direct HIXL execution")
        elif self._layer_idx is None:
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
            self._quiesced_local_slots = None

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        return False
