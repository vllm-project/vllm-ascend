# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map a QFA layer's packet cache for direct writes from its PCP peer."""

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.multiprocessing.reductions as reductions
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

_IPC_ERRORS = (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError)


def _packet_view(k_nz: torch.Tensor, k_descale: torch.Tensor, v_nz: torch.Tensor) -> torch.Tensor:
    """Expose whole physical packets, retaining the pool's page pitch and first-page offset."""
    pages, heads, fragments, block, lanes = k_nz.shape
    if (
        pages <= 0
        or block <= 0
        or (heads, fragments, lanes) != (2, 8, 32)
        or k_nz.device.type != "npu"
        or k_nz.dtype != torch.int8
        or v_nz.shape != k_nz.shape
        or v_nz.dtype != torch.int8
        or k_descale.shape != (pages, heads, block, 1)
        or k_descale.dtype != torch.float32
    ):
        raise ValueError("Expected PA_NZ INT8 K/V [pages, 2, 8, block, 32] and FP32 K descale [pages, 2, block, 1]")

    pitch = k_nz.stride(0)
    storage = k_nz.untyped_storage().data_ptr()
    packet_bytes = 0
    for part in (k_nz, k_descale, v_nz):
        if (
            part.device != k_nz.device
            or part.untyped_storage().data_ptr() != storage
            or part.data_ptr() != k_nz.data_ptr() + packet_bytes
            or part.stride(0) * part.element_size() != pitch
            or not part[0].is_contiguous()
        ):
            raise ValueError("Expected consecutive K, K descale and V in one allocation with a common page pitch")
        packet_bytes += part[0].numel() * part.element_size()
    if pitch < packet_bytes:
        raise ValueError("Overlapping PA_NZ cache pages")
    return torch.as_strided(k_nz, (pages, packet_bytes), (pitch, 1), storage_offset=k_nz.storage_offset())


class PCP2Cache:
    """One persistent bidirectional mapping per layer. Both ranks must bind the same layer in order."""

    def __init__(self, group: "GroupCoordinator") -> None:
        self._group = group
        self._initialized = False
        self._signature: tuple | None = None
        self._packets: tuple[torch.Tensor, torch.Tensor] | None = None
        self._addresses: torch.Tensor | None = None

    def bind(self, k_nz: torch.Tensor, k_descale: torch.Tensor, v_nz: torch.Tensor) -> torch.Tensor | None:
        """Return local/peer packet addresses, or persist the group's decision to use the collective fallback."""
        if self._initialized and self._addresses is None:
            return None
        signature = tuple((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in (k_nz, k_descale, v_nz))
        if self._initialized:
            if signature != self._signature:
                raise RuntimeError("PCP2 QFA cache changed after IPC setup, refusing to reuse stale mappings")
            return self._addresses

        # Gloo may update object-collective staging tensors outside inference mode.
        with torch.inference_mode(False):
            self._addresses = self._initialize(k_nz, k_descale, v_nz)
        self._signature = signature
        self._initialized = True
        return self._addresses

    def _exchange(self, value: Any) -> Any:
        gathered: list[Any] = [None, None]
        dist.all_gather_object(gathered, value, group=self._group.cpu_group)
        return gathered[1 - self._group.rank_in_group]

    def _initialize(self, k_nz: torch.Tensor, k_descale: torch.Tensor, v_nz: torch.Tensor) -> torch.Tensor | None:
        if self._group.world_size != 2 or not all(in_the_same_node_as(self._group.cpu_group)):
            logger.warning("QFA cache IPC requires two PCP ranks on the same host, using collective fallback")
            return None

        # Check layout and reducer availability on both ranks before creating any IPC reference counters.
        error = None
        packet = None
        try:
            from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

            packet = _packet_view(k_nz, k_descale, v_nz)
        except _IPC_ERRORS as exc:
            error = f"packet setup: {exc}"
        peer_error = self._exchange(error)
        if error or peer_error or packet is None:
            logger.warning("QFA PCP2 IPC disabled, using collective fallback (%s)", error or peer_error)
            return None

        fields = None
        try:
            rebuild, args = reductions.reduce_tensor(packet)
            if rebuild is not rebuild_npu_tensor or len(args) != 15:
                raise RuntimeError("Unsupported torch_npu IPC reduction")
            fields = args
        except _IPC_ERRORS as exc:
            error = f"export: {exc}"

        # Consume a successful peer export even if our own export failed, so its IPC reference can be released.
        peer = addresses = None
        peer_fields = self._exchange(fields)
        if peer_fields is not None:
            try:
                # torch_npu's 15-field reducer stores storage_device at index 6. Only retarget the mapping,
                # preserving the exporting rank's storage offset, tensor offset and strides.
                import_args = list(peer_fields)
                import_args[6] = packet.device.index
                peer = rebuild_npu_tensor(*import_args)
                if (
                    peer.device != packet.device
                    or peer.dtype != packet.dtype
                    or peer.shape != packet.shape
                    or peer.stride() != packet.stride()
                    or peer.data_ptr() == packet.data_ptr()
                ):
                    raise ValueError("Peer packet mapping has incompatible device, type, layout or address")
                addresses = torch.tensor([packet.data_ptr(), peer.data_ptr()], dtype=torch.int64, device=packet.device)
            except _IPC_ERRORS as exc:
                error = f"import: {exc}"

        # No rank may enter the kernel while its peer takes a different collective path.
        peer_error = self._exchange(error)
        if error or peer_error or peer is None or addresses is None:
            logger.warning("QFA PCP2 IPC disabled, using collective fallback (%s)", error or peer_error)
            return None

        # Raw pointers in the device tensor do not own either storage.
        self._packets = (packet, peer)
        return addresses
