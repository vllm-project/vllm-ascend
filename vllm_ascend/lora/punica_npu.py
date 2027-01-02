# SPDX-License-Identifier: Apache-2.0

import itertools
from collections.abc import Callable, Sequence
from types import ModuleType

import torch
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora import lora_ops as _ascend_lora_ops
from vllm_ascend.lora.lora_ops import (
    _LORA_WRAPPER_IDS,
    _LORA_WRAPPERS,
    _lora_is_capturing,
    can_pack_fused_moe_2slice_w13,
    compute_moe_lora_workspace_rows,
    estimate_moe_lora_workspace_bytes,
    lora_linear,
)
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

__all__ = ["PunicaWrapperNPU", "compute_moe_lora_workspace_rows", "estimate_moe_lora_workspace_bytes"]

_MOE_LORA_META_SLOTS_PER_ROW = 6


class _TensorIdentitySet:
    """Strong, identity-based set for tensors pinned by ACLGraph."""

    def __init__(self) -> None:
        self._items: dict[int, torch.Tensor] = {}

    def add(self, tensor: torch.Tensor) -> None:
        self._items[id(tensor)] = tensor

    def __contains__(self, value: object) -> bool:
        return isinstance(value, torch.Tensor) and self._items.get(id(value)) is value

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()


def _tensor_version_token(tensor: torch.Tensor) -> int | None:
    """Return tensor version counter, or None for inference tensors without version tracking."""
    is_inf = getattr(tensor, "is_inference", None)
    return None if (callable(is_inf) and is_inf()) else int(tensor._version)


def _interleave_expand_indices_2x(indices: torch.Tensor) -> torch.Tensor:
    """Expand per-row indices ``[N]`` to interleaved 2-slice indices ``[2*N]``."""
    active = indices >= 0
    doubled = indices * 2
    even = torch.where(active, doubled, -1)
    odd = torch.where(active, doubled + 1, -1)
    return torch.stack((even, odd), dim=1).reshape(-1).contiguous()


def _compute_prefill_meta_from_slots(
    slots: Sequence[int],
) -> tuple[list[int], list[int], list[int], int, int, int, bool]:
    """Compute SGMV run-length metadata on CPU from resolved slot indices."""
    if not slots:
        return [], [], [], 0, 0, 0, True
    starts: list[int] = []
    lengths: list[int] = []
    loras: list[int] = []
    pos = 0
    max_length = 0
    for slot, group in itertools.groupby(slots):
        run_len = len(list(group))
        starts.append(pos)
        lengths.append(run_len)
        loras.append(int(slot))
        if run_len > max_length:
            max_length = run_len
        pos += run_len
    batch_size = len(loras)
    no_lora = batch_size == 1 and loras[0] == -1
    return starts, lengths, loras, batch_size, max_length, pos, no_lora


def _compute_prefill_meta_from_index_mapping(
    index_mapping: Sequence[int],
    lora_index_to_id: Sequence[int | None],
) -> tuple[list[int], list[int], list[int], int, int, int, bool]:
    """Compute SGMV run-length metadata on CPU directly from request LoRA IDs."""
    if not index_mapping:
        return [], [], [], 0, 0, 0, True
    lora_id_to_index: dict[int, int] = {}
    for index, lora_id in enumerate(lora_index_to_id):
        if lora_id is not None:
            lora_id_to_index.setdefault(lora_id, index)
    resolved = [lora_id_to_index.get(raw_id, -1) if raw_id > 0 else -1 for raw_id in index_mapping]
    return _compute_prefill_meta_from_slots(resolved)


def _apply_matmul_lora_slice(
    target: torch.Tensor,
    x_in: torch.Tensor,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    scale: float,
    add_inputs: bool,
    shrink_buf: torch.Tensor | None = None,
) -> None:
    """Apply one dense single-LoRA matmul slice using 2-op NPU in-place addmm/mm when eligible."""
    if target.device.type == "npu" and shrink_buf is not None and shrink_buf.dtype == x_in.dtype:
        shrink = torch.mm(x_in, a_mat.transpose(0, 1), out=shrink_buf)
    else:
        shrink = torch.matmul(x_in, a_mat.transpose(0, 1))
    if scale != 1.0:
        shrink.mul_(scale)
    if target.device.type == "npu" and target.is_contiguous() and shrink.dtype == b_mat.dtype == target.dtype:
        if add_inputs:
            torch.addmm(target, shrink, b_mat, out=target)
        else:
            torch.mm(shrink, b_mat, out=target)
        return
    delta = torch.matmul(shrink, b_mat)
    if delta.dtype != target.dtype:
        delta = delta.to(target.dtype)
    if add_inputs:
        target.add_(delta)
    else:
        target.copy_(delta)


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    _use_triton_lora = False

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        self._max_num_batched_tokens = max_num_batched_tokens
        self._lora_shrink_buffers: dict[tuple[int, int], torch.Tensor] = {}
        self._lora_delta_buffers: dict[tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self._lora_triton_workspaces: dict[int, torch.Tensor] = {}
        self._moe_lora_meta_buffers: dict[torch.device, torch.Tensor] = {}
        self._moe_lora_shrink_buffers: dict[torch.device, torch.Tensor] = {}
        self._dense_lora_shrink_buffers: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._graph_pinned_buffers = _TensorIdentitySet()
        self._single_lora_all_active_tokens: int = 0
        self._pending_prefill_mapping: tuple[Sequence[int], Sequence[int | None]] | None = None
        self._prefill_meta_cache: tuple[object, ...] | None = None
        self._base_meta_cache: tuple[object, ...] | None = None
        self._token_lora_indices_version: int = 0
        # PunicaWrapperBase allocates _token_lora_indices via torch.empty; initialize
        # to -1 so padded rows in captured decode graphs never expose stale/garbage slots.
        self._token_lora_indices: torch.Tensor
        self.is_prefill: bool
        self._token_lora_indices.fill_(-1)
        self._token_lora_dirty_watermark: int = 0
        self._seq_start_locs: torch.Tensor
        self._seq_lengths: torch.Tensor
        self._lora_indices_per_batch: torch.Tensor
        self._single_lora_mask_bool: torch.Tensor | None = None
        self._single_lora_mask_bool_buf: torch.Tensor | None = None
        self.lora_config = kwargs.get("lora_config")
        ascend_device_type = get_ascend_device_type()
        self._use_triton_lora = ascend_device_type in (AscendDeviceType.A3, AscendDeviceType.A5)
        self._use_torch_ops = not self._use_triton_lora and (
            not get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
            # Match the ranks supported by the BGMV and SGMV expand kernels.
            or (self.lora_config is not None and self.lora_config.max_lora_rank not in (8, 16, 32, 64))
        )
        ops: ModuleType
        if self._use_triton_lora:
            from vllm_ascend.lora import triton_ops

            if ascend_device_type == AscendDeviceType.A3 and HAS_TRITON:
                import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

            ops = triton_ops
            self._profiled_lora_shapes: set[tuple] = set()
            # Graph buckets can include rows that have never held a request.
            self._sampler_indices.fill_(-1)
        elif self._use_torch_ops:
            from vllm.lora.ops import torch_ops

            ops = torch_ops
        else:
            from vllm_ascend.lora import lora_ops

            ops = lora_ops

        self.bgmv_expand = ops.bgmv_expand
        self.bgmv_expand_slice = ops.bgmv_expand_slice
        self.bgmv_shrink = ops.bgmv_shrink
        self.sgmv_expand = ops.sgmv_expand
        self.sgmv_expand_slice = ops.sgmv_expand_slice
        self.sgmv_shrink = ops.sgmv_shrink
        single_lora_slot = (
            self.lora_config is not None
            and self.lora_config.max_loras == 1
            and not self.lora_config.fully_sharded_loras
        )
        # The existing single-slot packed optimization is separate from
        # the general BGMV / SGMV backend.
        self._single_lora_slot = (
            ascend_device_type
            in {
                AscendDeviceType.A2,
                AscendDeviceType.A3,
                AscendDeviceType._310P,
            }
            and single_lora_slot
        )
        self._single_lora_mask: torch.Tensor | None = None
        self.active_lora_slots: set[int] | None = None
        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self
        if single_lora_slot:
            assert self.lora_config is not None
            lora_dtype = self.lora_config.lora_dtype
            if not isinstance(lora_dtype, torch.dtype):
                raise ValueError(f"LoRA dtype must be resolved before creating the Punica wrapper, got {lora_dtype!r}")
            self._single_lora_mask = torch.zeros(
                (max_num_batched_tokens, 1),
                dtype=lora_dtype,
                device=device,
            )
            self._single_lora_mask_bool_buf = torch.zeros(
                (max_num_batched_tokens, 1),
                dtype=torch.bool,
                device=device,
            )
            self._init_preallocated_dense_workspaces(torch.device(device), lora_dtype)

    def _init_preallocated_dense_workspaces(self, device: torch.device, lora_dtype: torch.dtype) -> None:
        """Preallocate fixed-address dense shrink and Triton split-K workspaces outside capture."""
        if self.lora_config is None:
            return
        base_rank = getattr(self.lora_config, "max_lora_rank", 0)
        if base_rank <= 0:
            return
        max_packed_rank = base_rank * 3
        self._dense_lora_shrink_buffers[(device, lora_dtype)] = torch.empty(
            (max(self._max_num_batched_tokens, 1) * max_packed_rank,),
            dtype=lora_dtype,
            device=device,
        )
        if self._single_lora_slot and base_rank in _ascend_lora_ops._LORA_TRITON_RANKS:
            ws_elems = _ascend_lora_ops._LORA_TRITON_K_SPLIT * _ascend_lora_ops._LORA_TRITON_MAX_TOKENS
            ws_buf = torch.empty((ws_elems * max_packed_rank,), dtype=torch.float32, device=device)
            self._lora_triton_workspace_buf = ws_buf
            self._lora_triton_workspaces.clear()
            for packed_rank in (base_rank, base_rank * 2, base_rank * 3):
                self._lora_triton_workspaces[packed_rank] = ws_buf[: ws_elems * packed_rank].view(
                    _ascend_lora_ops._LORA_TRITON_K_SPLIT,
                    _ascend_lora_ops._LORA_TRITON_MAX_TOKENS,
                    packed_rank,
                )

    def _is_capturing(self) -> bool:
        return self._in_graph_mode() or _ascend_lora_ops._lora_is_capturing()

    def _pinned_set(self) -> _TensorIdentitySet:
        pinned = getattr(self, "_graph_pinned_buffers", None)
        if pinned is None:
            pinned = _TensorIdentitySet()
            self._graph_pinned_buffers = pinned
        return pinned

    def clear_graph_pinned_buffers(self) -> None:
        """Release strong references to buffers pinned by retired ACLGraphs."""
        self._pinned_set().clear()

    def _get_1d_workspace(
        self,
        attr: str,
        key: object,
        needed: int,
        alloc_elems: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        fill_value: int | None,
        err_label: str,
    ) -> torch.Tensor:
        """Return a fixed-address 1D workspace slice, pinning on capture and failing fast if undersized."""
        capturing = self._is_capturing()
        buffers = getattr(self, attr, None)
        if buffers is None:
            buffers = {}
            setattr(self, attr, buffers)
        pinned = self._pinned_set()
        buf = buffers.get(key)
        if buf is not None and buf.numel() >= needed:
            if capturing:
                pinned.add(buf)
            return buf[:needed]
        if capturing:
            raise RuntimeError(
                f"ACLGraph capture requires a preallocated {err_label} of at least {needed} elements "
                f"on {device} (got {0 if buf is None else buf.numel()})."
            )
        if fill_value is None:
            new_buf = torch.empty((alloc_elems,), dtype=dtype, device=device)
        elif fill_value == 0:
            new_buf = torch.zeros((alloc_elems,), dtype=dtype, device=device)
        else:
            new_buf = torch.full((alloc_elems,), fill_value, dtype=dtype, device=device)
        # Keep any previously captured buffer alive via ``pinned`` while promoting the larger buffer.
        buffers[key] = new_buf
        return new_buf[:needed]

    def preallocate_moe_lora_workspace(
        self,
        *,
        max_rows: int,
        rank: int,
        num_slices: int = 2,
        device: torch.device | None = None,
    ) -> tuple[int, int]:
        """Preallocate fixed-address MoE shrink and metadata workspaces outside graph capture."""
        if max_rows <= 0 or rank <= 0 or self._is_capturing():
            return (0, 0)
        dev = torch.device(device if device is not None else self.device)
        shrink_buffers = getattr(self, "_moe_lora_shrink_buffers", None)
        if shrink_buffers is None:
            shrink_buffers = {}
            self._moe_lora_shrink_buffers = shrink_buffers
        shrink_elems = max_rows * rank * max(num_slices, 1)
        cur_shrink = shrink_buffers.get(dev)
        if cur_shrink is None or cur_shrink.numel() < shrink_elems:
            shrink_buffers[dev] = torch.zeros((shrink_elems,), dtype=torch.float32, device=dev)

        meta_bytes = 0
        if HAS_TRITON and get_ascend_device_type() == AscendDeviceType.A3:
            meta_buffers = getattr(self, "_moe_lora_meta_buffers", None)
            if meta_buffers is None:
                meta_buffers = {}
                self._moe_lora_meta_buffers = meta_buffers
            meta_elems = max_rows * _MOE_LORA_META_SLOTS_PER_ROW
            cur_meta = meta_buffers.get(dev)
            if cur_meta is None or cur_meta.numel() < meta_elems:
                meta_buffers[dev] = torch.full((meta_elems,), -1, dtype=torch.int64, device=dev)
            meta_bytes = meta_buffers[dev].numel() * meta_buffers[dev].element_size()

        return (shrink_buffers[dev].numel() * shrink_buffers[dev].element_size(), meta_bytes)

    def _get_moe_lora_shrink_buffer(self, num_rows: int, cols: int, device: torch.device) -> torch.Tensor:
        """Return a graph-safe fixed-address fp32 shrink workspace ``[num_rows, cols]``."""
        needed = num_rows * cols
        view = self._get_1d_workspace(
            "_moe_lora_shrink_buffers",
            device,
            needed,
            max(needed, getattr(self, "_max_num_batched_tokens", num_rows) * cols),
            dtype=torch.float32,
            device=device,
            fill_value=0,
            err_label="MoE LoRA shrink buffer",
        ).view(num_rows, cols)
        if self.bgmv_shrink is not _ascend_lora_ops.bgmv_shrink:
            view.zero_()
        return view

    def _get_dense_shrink_buffer(
        self,
        num_tokens: int,
        cols: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a fixed-address shrink buffer ``[num_tokens, cols]`` for dense LoRA matmul."""
        needed = num_tokens * cols
        return self._get_1d_workspace(
            "_dense_lora_shrink_buffers",
            (device, dtype),
            needed,
            max(needed, getattr(self, "_max_num_batched_tokens", num_tokens) * cols),
            dtype=dtype,
            device=device,
            fill_value=None,
            err_label=f"dense LoRA shrink buffer ({dtype})",
        ).view(num_tokens, cols)

    def _write_prefill_metadata(
        self,
        starts: list[int],
        lengths: list[int],
        loras: list[int],
        batch_size: int,
        max_length: int,
        token_nums: int,
        no_lora: bool,
    ) -> None:
        """Write CPU-computed SGMV metadata to device buffers with a single async H2D copy."""
        if batch_size > 0:
            if self._is_capturing():
                raise RuntimeError(
                    "Cannot dynamically stage CPU prefill LoRA metadata via async_tensor_h2d during ACLGraph capture."
                )
            start_buf = self._seq_start_locs
            len_buf = self._seq_lengths
            lora_buf = self._lora_indices_per_batch
            v_start = _tensor_version_token(start_buf)
            v_len = _tensor_version_token(len_buf)
            v_lora = _tensor_version_token(lora_buf)
            use_cache = (
                batch_size <= 8
                and not self._is_capturing()
                and v_start is not None
                and v_len is not None
                and v_lora is not None
            )
            cache_key = (
                (
                    id(start_buf),
                    v_start,
                    id(len_buf),
                    v_len,
                    id(lora_buf),
                    v_lora,
                    tuple(starts),
                    tuple(lengths),
                    tuple(loras),
                )
                if use_cache
                else None
            )
            if cache_key is None or getattr(self, "_prefill_meta_cache", None) != cache_key:
                device = start_buf.device
                dtype = start_buf.dtype
                packed_meta = [starts, lengths, loras]
                if device.type == "cpu":
                    meta = torch.tensor(packed_meta, dtype=dtype, device=device)
                else:
                    meta = async_tensor_h2d(packed_meta, dtype=dtype, device=device)
                start_buf[:batch_size].copy_(meta[0], non_blocking=True)
                len_buf[:batch_size].copy_(meta[1], non_blocking=True)
                lora_buf[:batch_size].copy_(meta[2], non_blocking=True)
                if use_cache:
                    self._prefill_meta_cache = (
                        id(start_buf),
                        _tensor_version_token(start_buf),
                        id(len_buf),
                        _tensor_version_token(len_buf),
                        id(lora_buf),
                        _tensor_version_token(lora_buf),
                        tuple(starts),
                        tuple(lengths),
                        tuple(loras),
                    )
                else:
                    self._prefill_meta_cache = None
        self.batch_size = batch_size
        self.max_length = max_length
        self.token_nums = token_nums
        self.no_lora = no_lora

    def _update_prefill_metadata(self, token_lora_tensor: torch.Tensor) -> None:
        """Compute SGMV prefill metadata on CPU to eliminate NPU unique_consecutive host syncs."""
        pending = getattr(self, "_pending_prefill_mapping", None)
        if pending is not None:
            index_mapping, lora_index_to_id = pending
            if len(index_mapping) == token_lora_tensor.numel():
                self._write_prefill_metadata(*_compute_prefill_meta_from_index_mapping(index_mapping, lora_index_to_id))
                return
        if token_lora_tensor.numel() == 0:
            self._write_prefill_metadata([], [], [], 0, 0, 0, True)
            return
        if self._is_capturing():
            raise RuntimeError(
                "Cannot synchronize token_lora_tensor to CPU during ACLGraph capture "
                "when _pending_prefill_mapping is missing or mismatched."
            )
        slots = token_lora_tensor.detach().cpu().tolist()
        self._write_prefill_metadata(*_compute_prefill_meta_from_slots(slots))

    def _build_decode_meta_cache_key(
        self,
        mapping,
        index_mapping: Sequence[int],
        prompt_mapping: Sequence[int],
        lora_index_to_id: Sequence[int | None],
        max_loras: int,
        vocab_size: int,
    ) -> tuple[object, ...] | None:
        """Build a mutation-safe cache key for steady-state decode metadata updates."""
        if len(index_mapping) > 256 or len(prompt_mapping) > 256:
            return None
        tok_buf = getattr(self, "_token_lora_indices", None)
        samp_buf = getattr(self, "_sampler_indices", None)
        samp_pad_buf = getattr(self, "_sampler_indices_padded", None)
        emb_buf = getattr(self, "_embeddings_indices", None)
        if not all(isinstance(b, torch.Tensor) for b in (tok_buf, samp_buf, samp_pad_buf, emb_buf)):
            return None
        assert isinstance(tok_buf, torch.Tensor)
        assert isinstance(samp_buf, torch.Tensor)
        assert isinstance(samp_pad_buf, torch.Tensor)
        assert isinstance(emb_buf, torch.Tensor)
        mask = self._single_lora_mask
        mask_bool = getattr(self, "_single_lora_mask_bool_buf", None)
        return (
            tuple(index_mapping),
            tuple(prompt_mapping),
            tuple(lora_index_to_id),
            getattr(mapping, "type", None),
            int(max_loras),
            int(vocab_size),
            tuple(self.indices_len),
            getattr(self, "_token_lora_dirty_watermark", 0),
            getattr(self, "_token_lora_indices_version", 0),
            id(tok_buf),
            _tensor_version_token(tok_buf),
            id(samp_buf),
            _tensor_version_token(samp_buf),
            id(samp_pad_buf),
            _tensor_version_token(samp_pad_buf),
            id(emb_buf),
            _tensor_version_token(emb_buf),
            id(mask) if mask is not None else 0,
            _tensor_version_token(mask) if isinstance(mask, torch.Tensor) else None,
            id(mask_bool) if mask_bool is not None else 0,
            _tensor_version_token(mask_bool) if isinstance(mask_bool, torch.Tensor) else None,
        )

    def update_metadata(
        self,
        mapping,
        lora_index_to_id,
        max_loras,
        vocab_size,
        **kwargs,
    ) -> None:
        """Update per-step LoRA metadata with steady-state decode caching, CPU RLE, and tail scrubbing."""
        index_mapping = getattr(mapping, "index_mapping", ())
        prompt_mapping = getattr(mapping, "prompt_mapping", ())
        is_prefill = bool(getattr(mapping, "is_prefill", False))
        capturing = self._is_capturing()
        can_cache_decode = (
            not is_prefill
            and not capturing
            and not kwargs
            and isinstance(index_mapping, (tuple, list))
            and isinstance(prompt_mapping, (tuple, list))
        )
        if can_cache_decode and not getattr(self, "is_prefill", True):
            cached = getattr(self, "_base_meta_cache", None)
            if cached is not None and cached == self._build_decode_meta_cache_key(
                mapping, index_mapping, prompt_mapping, lora_index_to_id, max_loras, vocab_size
            ):
                return
        self._base_meta_cache = None

        old_tokens, old_samples = self.indices_len[:2]
        self._pending_prefill_mapping = (index_mapping, lora_index_to_id) if is_prefill else None
        try:
            super().update_metadata(
                mapping,
                lora_index_to_id,
                max_loras,
                vocab_size,
                **kwargs,
            )
        finally:
            self._pending_prefill_mapping = None
        if not self._use_triton_lora and not self._use_torch_ops:
            # Narrow expand gathers weights for every row in the graph bucket.
            self._token_lora_indices[self.indices_len[0] :].fill_(-1)
        if self._use_triton_lora:
            # Upstream updates only the live prefixes. Invalidate retired sampler rows
            # before replaying a graph whose bucket includes padding.
            samples = self.indices_len[1]
            if old_samples and samples is not None and samples < old_samples:
                self._sampler_indices[samples:old_samples].fill_(-1)
        self._single_lora_all_active_tokens = 0
        self._token_lora_indices_version = getattr(self, "_token_lora_indices_version", 0) + 1
        indices_len = getattr(self, "indices_len", None)
        token_count = int(indices_len[0] or 0) if indices_len else 0
        prev_watermark = max(getattr(self, "_token_lora_dirty_watermark", 0), int(old_tokens or 0))
        mask_bool = getattr(self, "_single_lora_mask_bool_buf", None)
        tok_buf = getattr(self, "_token_lora_indices", None)
        if prev_watermark > token_count and tok_buf is not None:
            scrub_end = min(prev_watermark, tok_buf.shape[0])
            if scrub_end > token_count:
                tok_buf[token_count:scrub_end].fill_(-1)
                if self._single_lora_mask is not None:
                    self._single_lora_mask[token_count:scrub_end].zero_()
                if mask_bool is not None:
                    mask_bool[token_count:scrub_end].fill_(False)
        self._token_lora_dirty_watermark = token_count
        # PunicaWrapperBase computes this only for prefill. Decode must also
        # choose between the active-LoRA and base-only quantized MoE paths.
        # mapping.index_mapping holds request LoRA IDs (0 means base), not resolved slots.
        request_ids = {lora_id for lora_id in index_mapping if lora_id > 0}
        self.no_lora = not request_ids
        self.active_lora_slots = {slot for slot, lora_id in enumerate(lora_index_to_id) if lora_id in request_ids}
        if self._single_lora_mask is not None:
            slot0_id = lora_index_to_id[0] if lora_index_to_id else None
            all_slot0 = (
                token_count > 0
                and slot0_id is not None
                and slot0_id > 0
                and len(index_mapping) == token_count
                and all(lora_id == slot0_id for lora_id in index_mapping)
            )
            if all_slot0:
                self._single_lora_mask[:token_count].fill_(1)
                if mask_bool is not None:
                    mask_bool[:token_count].fill_(True)
                    self._single_lora_mask_bool = mask_bool
                self._single_lora_all_active_tokens = token_count
            elif token_count > 0:
                active_bool = self._token_lora_indices[:token_count].eq(0).unsqueeze(1)
                if mask_bool is not None:
                    mask_bool[:token_count].copy_(active_bool)
                    self._single_lora_mask_bool = mask_bool
                self._single_lora_mask[:token_count].copy_(active_bool)
        if can_cache_decode:
            self._base_meta_cache = self._build_decode_meta_cache_key(
                mapping, index_mapping, prompt_mapping, lora_index_to_id, max_loras, vocab_size
            )

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        self.bgmv_shrink(x, w_t_all, y, self._get_token_lora_indices(x), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        self.bgmv_expand(x, w_t_all, y, self._get_token_lora_indices(x), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        self.bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _in_graph_mode(self) -> bool:
        try:
            return torch.npu.is_current_stream_capturing() is True
        except Exception:
            return False

    def _get_moe_lora_meta_buffer(self, total_elems: int, device: torch.device) -> torch.Tensor:
        """Return a graph-safe fixed-address int64 metadata workspace ``[total_elems]``."""
        return self._get_1d_workspace(
            "_moe_lora_meta_buffers",
            device,
            total_elems,
            max(total_elems, getattr(self, "_max_num_batched_tokens", 1) * _MOE_LORA_META_SLOTS_PER_ROW),
            dtype=torch.int64,
            device=device,
            fill_value=-1,
            err_label="MoE LoRA metadata buffer",
        )

    def _use_sgmv(self) -> bool:
        if not self.is_prefill:
            return False
        if self._use_triton_lora:
            # Standalone TP projections and embeddings may be traced before
            # capture. A fixed segment count can miss new segments on replay.
            return not (torch.compiler.is_compiling() or _lora_is_capturing())
        # Torch SGMV uses repeat_interleave without output_size, which needs
        # synchronization to determine the output shape. During capture, use
        # Torch BGMV with the existing per-token indices. Eager still uses SGMV.
        return not (self._use_torch_ops and self._in_graph_mode())

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """

        # TP can split a projection below the rank accepted by the direct
        # expand op. Keep slot selection on device during graph replay.
        if y_slice_size < x.size(-1) and not self._use_torch_ops and not self._use_triton_lora:
            if self.is_prefill and self.no_lora:
                return
            from vllm.lora.ops import torch_ops

            torch_ops.bgmv_expand_slice(
                x,
                w_t_all[:, :, :y_slice_size, :],
                y,
                self._get_token_lora_indices(x),
                y_offset,
                y_slice_size,
                add_inputs,
            )
            return

        expand_slice_fun: Callable = self._expand_slice_prefill if self._use_sgmv() else self._expand_slice_decode
        expand_slice_fun(y, x, w_t_all, y_offset, y_slice_size, add_inputs)

    def _apply_shrink(self, y: torch.Tensor, x: torch.Tensor, w_t_all: torch.Tensor, scale: float):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = self._shrink_prefill if self._use_sgmv() else self._shrink_decode
        shrink_fun(y, x, w_t_all, scale)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.view(-1, x.shape[-1])
        # TODO fuse these kernels
        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(y[slice_idx], x, lora_a_stacked[slice_idx], scale)

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (Tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self, y: torch.Tensor, x: torch.Tensor, lora_b_stacked: torch.Tensor, add_inputs: bool = True, **kwargs
    ) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """

        # Embedding layer only need expand op
        expand_fun: Callable = self._expand_prefill if self._use_sgmv() else self._expand_decode
        x = x.to(torch.float32)
        expand_fun(y, x, lora_b_stacked, add_inputs)

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> None:
        """
        Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0) @ lora_a_stacked[
                    indices[i], layer_idx, :, :] @ lora_b_stacked[
                    indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[torch.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[torch.Tensor, ...]]): Defaults to None.
        """

        if self.no_lora:
            return

        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        if buffer is not None:
            self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
            self.add_expand(y, buffer, lora_b_stacked, output_slices, **kwargs)
            return

        lora_linear(
            self._wrapper_id,
            y,
            x,
            list(lora_a_stacked),
            list(lora_b_stacked),
            scale,
            list(output_slices),
            kwargs.get("packed_lora_a"),
            kwargs.get("packed_lora_b"),
            kwargs.get("add_inputs", True),
        )

    def _lora_linear_kernel(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        add_inputs: bool = True,
    ) -> None:
        lora_a = tuple(lora_a_stacked)
        lora_b = tuple(lora_b_stacked)
        slices = tuple(output_slices)

        if self._use_triton_lora:
            from vllm_ascend.lora import triton_ops

            return triton_ops.lora_linear(self, x, y, lora_a, lora_b, slices, scale, add_inputs)

        r = lora_b[0].size(-1)
        buffer = self._get_shrink_buffer(len(slices), x.size(0), r, x.device)
        self.add_shrink(buffer, x, lora_a, scale)
        self.add_expand(y, buffer, lora_b, slices, add_inputs=add_inputs)

    def get_lora_delta_buffer(
        self,
        num_tokens: int,
        output_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return zeroed scratch for serial projection calls on this wrapper.

        The caller must consume the delta before the next request on the same
        stream. DSA disables compressor stream overlap for LoRA. Sharing by
        output width avoids retaining a full token buffer for every layer;
        reserving the token capacity keeps storage stable across graph sizes.
        """
        key = (output_size, dtype, device)
        capturing = self._is_capturing()
        pinned = self._pinned_set()
        buffer = self._lora_delta_buffers.get(key)
        if buffer is not None and buffer.shape[0] >= num_tokens:
            if capturing:
                pinned.add(buffer)
            return buffer[:num_tokens].zero_()
        if capturing:
            raise RuntimeError(
                f"ACLGraph capture requires a preallocated LoRA delta buffer for key={key} "
                f"with >= {num_tokens} tokens (got {0 if buffer is None else buffer.shape[0]})."
            )
        new_buf = torch.empty(
            (max(num_tokens, self._max_num_batched_tokens), output_size),
            dtype=dtype,
            device=device,
        )
        self._lora_delta_buffers[key] = new_buf
        return new_buf[:num_tokens].zero_()

    def _get_shrink_buffer(
        self,
        n_slices: int,
        num_tokens: int,
        rank: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        key = (n_slices, rank)
        capturing = self._is_capturing()
        pinned = self._pinned_set()
        buf = self._lora_shrink_buffers.get(key)
        if buf is not None and buf.shape[1] >= num_tokens:
            if capturing:
                pinned.add(buf)
            if self._use_triton_lora:
                return buf[:, :num_tokens].unbind(0)
            return tuple(buf[i][:num_tokens] for i in range(n_slices))
        if capturing:
            raise RuntimeError(
                f"ACLGraph capture requires a preallocated LoRA shrink buffer for key={key} "
                f"with >= {num_tokens} tokens (got {0 if buf is None else buf.shape[1]})."
            )
        alloc_rows = max(num_tokens, self._max_num_batched_tokens)
        new_buf = torch.zeros(
            (n_slices, alloc_rows, rank),
            dtype=torch.float32,
            device=device,
        )
        self._lora_shrink_buffers[key] = new_buf
        if self._use_triton_lora:
            return new_buf[:, :num_tokens].unbind(0)
        return tuple(new_buf[i][:num_tokens] for i in range(n_slices))

    def _lora_linear_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
        packed_lora_a: torch.Tensor | None,
        packed_lora_b: torch.Tensor | None,
        add_inputs: bool,
    ) -> None:
        x = x.view(-1, x.shape[-1])
        y = y.view(-1, y.shape[-1])
        # Leave trailing padding untouched for both single and packed projections.
        output_width = sum(output_slices)
        if y.size(-1) > output_width:
            y = y[:, :output_width]
        num_tokens = x.size(0)
        if num_tokens == 0:
            return
        all_active = not self._is_capturing() and getattr(self, "_single_lora_all_active_tokens", 0) >= num_tokens
        if all_active:
            x_masked = x
        else:
            assert self._single_lora_mask is not None
            mask_bool = getattr(self, "_single_lora_mask_bool", None)
            active_mask = (
                mask_bool[:num_tokens]
                if mask_bool is not None and mask_bool.shape[0] >= num_tokens
                else self._single_lora_mask[:num_tokens].bool()
            )
            # Zero inactive rows once before any cross-dtype cast or matmul so
            # overflowing base rows never form inf * 0 = NaN and every downstream
            # slice sees exact zero rows without repeating [M, N] torch.where.
            x_masked = torch.where(active_mask, x, x.new_zeros(()))

        if len(lora_b_stacked) == 1:
            a_mat = lora_a_stacked[0][0, 0]
            if packed_lora_b is not None and packed_lora_b.shape[-1] >= output_slices[0]:
                b_mat = (
                    packed_lora_b[0, 0]
                    if packed_lora_b.shape[-1] == output_slices[0]
                    else packed_lora_b[0, 0, :, : output_slices[0]]
                )
            else:
                b_mat = lora_b_stacked[0][0, 0, : output_slices[0]].transpose(0, 1)
            x_in = x_masked if x_masked.dtype == a_mat.dtype else x_masked.to(a_mat.dtype)
            shrink_buf = self._get_dense_shrink_buffer(num_tokens, a_mat.size(0), a_mat.dtype, x_in.device)
            _apply_matmul_lora_slice(y, x_in, a_mat, b_mat, scale, add_inputs, shrink_buf)
            return

        if packed_lora_a is not None and packed_lora_b is not None:
            a_mat = packed_lora_a[0, 0]
            b_mat = packed_lora_b[0, 0]
            x_in = x_masked if x_masked.dtype == a_mat.dtype else x_masked.to(a_mat.dtype)
            shrink_buf = self._get_dense_shrink_buffer(num_tokens, a_mat.size(0), a_mat.dtype, x_in.device)
            _apply_matmul_lora_slice(y, x_in, a_mat, b_mat, scale, add_inputs, shrink_buf)
            return

        offset = 0
        for slice_idx, out_size in enumerate(output_slices):
            a_mat = lora_a_stacked[slice_idx][0, 0]
            b_mat = lora_b_stacked[slice_idx][0, 0, :out_size].transpose(0, 1)
            x_in = x_masked if x_masked.dtype == a_mat.dtype else x_masked.to(a_mat.dtype)
            shrink_buf = self._get_dense_shrink_buffer(num_tokens, a_mat.size(0), a_mat.dtype, x_in.device)
            _apply_matmul_lora_slice(
                y[:, offset : offset + out_size], x_in, a_mat, b_mat, scale, add_inputs, shrink_buf
            )
            offset += out_size

    def _cast_for_shrink(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self._use_triton_lora or not weight.is_floating_point() or x.dtype == weight.dtype:
            return x
        return x.to(weight.dtype)

    def _expand_with_dtype_guard(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        run_expand: Callable[[torch.Tensor, torch.Tensor, int, bool], object],
        *,
        y_offset: int = 0,
        y_slice_size: int | None = None,
        add_inputs: bool = True,
        token_indices: torch.Tensor | None = None,
    ) -> None:
        """Invoke a LoRA expand kernel with strict weight-to-output dtype parity."""
        x_fp32 = x if x.dtype == torch.float32 else x.to(torch.float32)
        if self._use_triton_lora or y.dtype == weight.dtype:
            run_expand(y, x_fp32, y_offset, add_inputs)
            return
        slice_size = y.size(1) if y_slice_size is None else y_slice_size
        op_dtype = weight.dtype if weight.dtype in (torch.half, torch.bfloat16) else torch.bfloat16
        delta = torch.zeros((y.size(0), slice_size), dtype=op_dtype, device=y.device)
        run_expand(delta, x_fp32, 0, True)
        target = y[:, y_offset : y_offset + slice_size]
        if add_inputs:
            target.add_(delta.to(y.dtype))
        else:
            indices = self._get_token_lora_indices(x) if token_indices is None else token_indices
            target.copy_(torch.where((indices >= 0).unsqueeze(-1), delta.to(y.dtype), target))

    def _build_moe_lora_indices(
        self,
        lora_mapping: torch.Tensor,
        expert_idx: torch.Tensor,
        adapter_enabled: torch.Tensor,
        num_experts: int,
        *,
        has_shared_factor: bool,
        need_expand_2x: bool,
        expand_2x_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Build per-row combined, shared, and optional 2x interleaved expand indices."""
        num_rows = lora_mapping.numel()
        num_slots = adapter_enabled.numel()
        if HAS_TRITON and lora_mapping.device.type == "npu" and get_ascend_device_type() == AscendDeviceType.A3:
            import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

            slots_needed = 1 + int(has_shared_factor) + (2 if need_expand_2x else 0)
            meta_buf = self._get_moe_lora_meta_buffer(num_rows * slots_needed, lora_mapping.device)
            per_expert_idx = meta_buf[:num_rows]
            cursor = num_rows
            if has_shared_factor:
                shared_idx = meta_buf[cursor : cursor + num_rows]
                cursor += num_rows
            else:
                shared_idx = per_expert_idx
            if need_expand_2x:
                expand_2x_idx: torch.Tensor | None = meta_buf[cursor : cursor + 2 * num_rows]
                expand_2x_arg = expand_2x_idx
            else:
                expand_2x_idx = None
                expand_2x_arg = per_expert_idx
            torch.ops.vllm.build_moe_lora_indices_inplace(
                lora_mapping,
                expert_idx,
                adapter_enabled,
                per_expert_idx,
                shared_idx,
                expand_2x_arg,
                num_experts,
                has_shared_factor,
                need_expand_2x,
                expand_2x_shared,
            )
            return per_expert_idx, shared_idx, expand_2x_idx

        valid_expert = (expert_idx >= 0) if num_experts == 1 else ((expert_idx >= 0) & (expert_idx < num_experts))
        eff_expert = torch.zeros_like(expert_idx) if num_experts == 1 else expert_idx
        inactive = torch.full_like(lora_mapping, -1)
        if num_slots == 1:
            enabled = (lora_mapping == 0) & valid_expert & adapter_enabled[0].bool()
            per_expert_idx = torch.where(enabled, eff_expert, inactive).contiguous()
            shared_idx = (
                torch.where(enabled, torch.zeros_like(lora_mapping), inactive).contiguous()
                if has_shared_factor
                else per_expert_idx
            )
        else:
            lora_idx_safe = lora_mapping.clamp(min=0, max=num_slots - 1)
            valid_slot = (lora_mapping >= 0) & (lora_mapping < num_slots)
            enabled = valid_slot & valid_expert & adapter_enabled[lora_idx_safe].bool()
            per_expert_idx = torch.where(enabled, lora_idx_safe * num_experts + eff_expert, inactive).contiguous()
            shared_idx = (
                torch.where(enabled, lora_idx_safe, inactive).contiguous() if has_shared_factor else per_expert_idx
            )
        expand_2x_idx = None
        if need_expand_2x:
            expand_2x_idx = _interleave_expand_indices_2x(shared_idx if expand_2x_shared else per_expert_idx)
        return per_expert_idx, shared_idx, expand_2x_idx

    def _apply_fused_moe_2slice_w13(
        self,
        y2d: torch.Tensor,
        x2d: torch.Tensor,
        lora_a_packed: torch.Tensor,
        lora_b_packed: torch.Tensor,
        shrink_idx: torch.Tensor,
        expand_idx_2x: torch.Tensor,
        topk_weights: torch.Tensor | None,
        mul_routed_weight: bool,
    ) -> None:
        """Fuse 2-slice gated MoE w13 into 1 bgmv_shrink + 1 zero-copy interleaved bgmv_expand."""
        num_rows = x2d.shape[0]
        rank = lora_a_packed.shape[-2]
        out_size = lora_b_packed.shape[-2]
        a_flat = lora_a_packed.view(-1, 2 * rank, lora_a_packed.shape[-1])
        b_flat = lora_b_packed.view(-1, out_size, lora_b_packed.shape[-1])

        shrink_packed = self._get_moe_lora_shrink_buffer(num_rows, 2 * rank, x2d.device)
        x_in = self._cast_for_shrink(x2d, a_flat)
        self.bgmv_shrink(x_in, a_flat, shrink_packed, shrink_idx, 1.0)

        if mul_routed_weight and topk_weights is not None:
            shrink_packed.mul_(topk_weights.view(-1, 1))
        y_interleaved = y2d.view(2 * num_rows, out_size)
        delta_interleaved = shrink_packed.view(2 * num_rows, rank)
        self._expand_with_dtype_guard(
            y_interleaved,
            delta_interleaved,
            b_flat,
            lambda out, inp, slice_off, add_in: self.bgmv_expand_slice(
                inp,
                b_flat,
                out,
                expand_idx_2x,
                slice_off,
                out_size,
                add_inputs=add_in,
            ),
            y_offset=0,
            y_slice_size=out_size,
            add_inputs=True,
            token_indices=expand_idx_2x,
        )

    def _resolve_moe_lora_indices(
        self,
        num_rows: int,
        token_lora_mapping: torch.Tensor,
        expert_ids: torch.Tensor,
        adapter_enabled: torch.Tensor,
        num_experts: int,
        *,
        has_shared_factor: bool,
        use_fused_2slice: bool,
        expand_2x_shared: bool,
        precomputed_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Reuse valid precomputed MoE indices or build them via Atlas A3 Triton / PyTorch."""
        if precomputed_indices is not None and precomputed_indices[3] == num_experts:
            cand_per_expert, cand_shared, cand_2x, _ = precomputed_indices
            if cand_per_expert.numel() == num_rows and (not has_shared_factor or cand_shared is not None):
                shared_idx = cand_shared if has_shared_factor else cand_per_expert
                assert shared_idx is not None
                expand_2x_idx = None
                if use_fused_2slice:
                    if cand_2x is not None and cand_2x.numel() == 2 * num_rows:
                        expand_2x_idx = cand_2x
                    else:
                        expand_2x_idx = _interleave_expand_indices_2x(
                            shared_idx if expand_2x_shared else cand_per_expert
                        )
                return cand_per_expert, shared_idx, expand_2x_idx
        return self._build_moe_lora_indices(
            token_lora_mapping.view(-1).to(torch.long),
            expert_ids.view(-1).to(torch.long),
            adapter_enabled,
            num_experts,
            has_shared_factor=has_shared_factor,
            need_expand_2x=use_fused_2slice,
            expand_2x_shared=expand_2x_shared,
        )

    def _apply_unfused_moe_slices(
        self,
        y2d: torch.Tensor,
        x2d: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        per_expert_idx: torch.Tensor,
        shared_idx: torch.Tensor,
        *,
        offset: int,
        topk_weights: torch.Tensor | None,
        mul_routed_weight: bool,
        lora_a_flat: tuple[torch.Tensor, ...] | None = None,
        lora_b_flat: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        rank = lora_a_stacked[0].shape[-2]
        shrink_out = self._get_moe_lora_shrink_buffer(x2d.shape[0], rank, x2d.device)
        cur_offset = offset
        for slice_idx, (a, b) in enumerate(zip(lora_a_stacked, lora_b_stacked, strict=True)):
            out_size = b.shape[-2]
            if lora_a_flat is not None and slice_idx < len(lora_a_flat):
                a_flat = lora_a_flat[slice_idx]
            else:
                a_flat = a.reshape(-1, a.shape[-2], a.shape[-1])
                if not a_flat.is_contiguous():
                    a_flat = a_flat.contiguous()
            if lora_b_flat is not None and slice_idx < len(lora_b_flat):
                b_flat = lora_b_flat[slice_idx]
            else:
                b_flat = b.reshape(-1, out_size, b.shape[-1])
                if not b_flat.is_contiguous():
                    b_flat = b_flat.contiguous()
            shrink_idx = shared_idx if a.shape[1] == 1 else per_expert_idx
            expand_idx = shared_idx if b.shape[1] == 1 else per_expert_idx
            if slice_idx > 0 and self.bgmv_shrink is not _ascend_lora_ops.bgmv_shrink:
                shrink_out.zero_()
            x_in = self._cast_for_shrink(x2d, a_flat)
            self.bgmv_shrink(x_in, a_flat, shrink_out, shrink_idx, 1.0)
            if mul_routed_weight and topk_weights is not None:
                shrink_out.mul_(topk_weights.view(-1, 1))
            if (self._use_triton_lora or y2d.dtype == b_flat.dtype) and shrink_out.dtype == torch.float32:
                self.bgmv_expand_slice(shrink_out, b_flat, y2d, expand_idx, cur_offset, out_size, add_inputs=True)
            else:

                def _run_expand_slice(
                    out: torch.Tensor,
                    inp: torch.Tensor,
                    slice_off: int,
                    add_in: bool,
                    *,
                    b_w: torch.Tensor = b_flat,
                    e_idx: torch.Tensor = expand_idx,
                    slice_len: int = out_size,
                ) -> None:
                    self.bgmv_expand_slice(inp, b_w, out, e_idx, slice_off, slice_len, add_inputs=add_in)

                self._expand_with_dtype_guard(
                    y2d,
                    shrink_out,
                    b_flat,
                    _run_expand_slice,
                    y_offset=cur_offset,
                    y_slice_size=out_size,
                    add_inputs=True,
                    token_indices=expand_idx,
                )
            cur_offset += out_size

    def add_lora_fused_moe(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        *,
        topk_weights: torch.Tensor | None = None,
        sorted_token_ids: torch.Tensor | None = None,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor | None = None,
        max_lora_rank: int = 0,
        top_k_num: int = 1,
        shrink_config=None,
        expand_config=None,
        adapter_enabled: torch.Tensor,
        mul_routed_weight: bool = False,
        fully_sharded: bool = False,
        offset: int = 0,
        token_lora_mapping: torch.Tensor | None = None,
        lora_a_packed: torch.Tensor | None = None,
        lora_b_packed: torch.Tensor | None = None,
        lora_a_flat: tuple[torch.Tensor, ...] | None = None,
        lora_b_flat: tuple[torch.Tensor, ...] | None = None,
        precomputed_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None:
        """Apply Ascend MoE LoRA with fixed-address workspaces and fused 2-slice w13 BGMV."""
        del sorted_token_ids, num_tokens_post_padded, max_lora_rank
        del shrink_config, expand_config, fully_sharded
        assert top_k_num == 1, "Ascend MoE LoRA v1 expects pre-expanded rows (top_k_num=1)."
        if not lora_a_stacked or not lora_b_stacked:
            return None
        assert len(lora_a_stacked) == len(lora_b_stacked)
        if token_lora_mapping is None:
            if getattr(self, "no_lora", False) and not self._is_capturing():
                return None
            token_lora_mapping = self.token_lora_indices

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        num_rows = x2d.shape[0]
        if num_rows == 0 or adapter_enabled.numel() == 0:
            return None
        num_experts = max(max(a.shape[1], b.shape[1]) for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True))
        for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True):
            assert a.shape[1] in (1, num_experts) and b.shape[1] in (1, num_experts), (
                f"Expected MoE LoRA expert dim 1 or {num_experts}, got a.shape[1]={a.shape[1]}, "
                f"b.shape[1]={b.shape[1]}, num_experts={num_experts}."
            )

        has_shared_factor = num_experts > 1 and any(
            a.shape[1] == 1 or b.shape[1] == 1 for a, b in zip(lora_a_stacked, lora_b_stacked, strict=True)
        )
        rank = lora_a_stacked[0].shape[-2]
        out_size_0 = lora_b_stacked[0].shape[-2]
        use_fused_2slice = (
            len(lora_a_stacked) == 2
            and lora_a_packed is not None
            and lora_b_packed is not None
            and offset == 0
            and y2d.is_contiguous()
            and y2d.shape[1] == 2 * out_size_0
            and lora_a_stacked[0].shape == lora_a_stacked[1].shape
            and lora_b_stacked[0].shape == lora_b_stacked[1].shape
            and y2d.dtype == lora_b_packed.dtype
            and can_pack_fused_moe_2slice_w13(
                rank,
                x2d.shape[1],
                y2d.dtype,
                use_triton_lora=self._use_triton_lora,
                use_torch_ops=self._use_torch_ops,
                out_size=out_size_0,
            )
        )
        per_expert_idx, shared_idx, expand_2x_idx = self._resolve_moe_lora_indices(
            num_rows,
            token_lora_mapping,
            expert_ids,
            adapter_enabled,
            num_experts,
            has_shared_factor=has_shared_factor,
            use_fused_2slice=use_fused_2slice,
            expand_2x_shared=use_fused_2slice and lora_b_stacked[0].shape[1] == 1,
            precomputed_indices=precomputed_indices,
        )
        if use_fused_2slice:
            assert lora_a_packed is not None and lora_b_packed is not None
            shrink_idx = shared_idx if lora_a_stacked[0].shape[1] == 1 else per_expert_idx
            expand_idx = shared_idx if lora_b_stacked[0].shape[1] == 1 else per_expert_idx
            if expand_2x_idx is None:
                expand_2x_idx = _interleave_expand_indices_2x(expand_idx)
            self._apply_fused_moe_2slice_w13(
                y2d, x2d, lora_a_packed, lora_b_packed, shrink_idx, expand_2x_idx, topk_weights, mul_routed_weight
            )
        else:
            self._apply_unfused_moe_slices(
                y2d,
                x2d,
                lora_a_stacked,
                lora_b_stacked,
                per_expert_idx,
                shared_idx,
                offset=offset,
                topk_weights=topk_weights,
                mul_routed_weight=mul_routed_weight,
                lora_a_flat=lora_a_flat,
                lora_b_flat=lora_b_flat,
            )
        return (per_expert_idx, shared_idx if has_shared_factor else None, expand_2x_idx, num_experts)

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
        """
        if self.no_lora and not self._is_capturing():
            return
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)

        indices = torch.narrow(self._sampler_indices, 0, 0, x.size(0))

        if not self._use_triton_lora and y.size(1) < r:
            # Ascend bgmv_expand requires hidden_out >= hidden_in (LoRA rank).
            # The sequence-classification LoRA head (#53555) can have
            # num_labels < rank, so use the matmul fallback.
            self._add_lora_logits_matmul(y, x, lora_a_stacked, lora_b_stacked, scale, indices)
            y = y.view_as(y_org)
            return

        if buffer is None:
            buffer = self._get_moe_lora_shrink_buffer(x.size(0), r, x.device)

        if self._use_triton_lora and not torch.compiler.is_compiling() and get_mrv2_in_profile_run() and x.size(0) > 1:
            from vllm_ascend.lora.triton_ops import warmup_logits

            warmup_logits(x, lora_a_stacked, buffer, lora_b_stacked, y, scale)
        self.bgmv_shrink(x, lora_a_stacked, buffer, indices, scale)
        if self._use_triton_lora or y.dtype in (torch.half, torch.bfloat16):
            self.bgmv_expand(buffer, lora_b_stacked, y, indices, add_inputs=True)
        else:
            # Ascend bgmv_expand only writes half/bf16 outputs. Compute
            # the LoRA delta into a workspace of the weight dtype (matching
            # the kernel's output dtype) and merge it back, so fp32
            # classification outputs (classifier LoRA, #53555) work on
            # vLLM main without quantizing the base logits.
            op_dtype = lora_b_stacked.dtype
            delta = torch.zeros(y.shape, dtype=op_dtype, device=y.device)
            self.bgmv_expand(buffer, lora_b_stacked, delta, indices, add_inputs=True)
            y.add_(delta.to(y.dtype))

        y = y.view_as(y_org)

    def _add_lora_logits_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale: float,
        indices: torch.Tensor,
    ) -> None:
        """Per-adapter matmul fallback for add_lora_logits (see call site)."""
        active = indices >= 0
        idx = indices.clamp(min=0)
        lora_a = lora_a_stacked[idx]
        lora_b = lora_b_stacked[idx]
        if lora_a.ndim == 4:
            lora_a = lora_a[:, 0]
        if lora_b.ndim == 4:
            lora_b = lora_b[:, 0]

        delta = torch.bmm(x.to(torch.float32).unsqueeze(1), lora_a.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta = torch.bmm(delta.unsqueeze(1), lora_b.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta.mul_(scale)
        delta.masked_fill_(~active.unsqueeze(1), 0)
        y.add_(delta.to(y.dtype))

    def apply_lora_full_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight_stacked: torch.Tensor,
        bias_stacked: torch.Tensor,
        module_enabled: torch.Tensor,
    ) -> None:
        """Apply request-routed full linear weights to selected rows.

        Mirrors vLLM's CPU implementation (the stacked weight carries the full
        linear weight, so rank == out_features). The Ascend BGMV shrink kernel
        is intentionally avoided here: it requires half/bf16 inputs and
        ``hidden_in > hidden_out``, neither of which holds for a classification
        head, and it writes in the input dtype rather than fp32.
        """
        indices = self.sampler_indices
        selected = weight_stacked[indices.clamp_min(0)]
        if selected.dim() == 4:
            selected = selected.squeeze(1)
        adapter_y = torch.einsum("bi,boi->bo", x.to(torch.float32), selected.to(torch.float32))
        result = self._select_full_linear_output(y, adapter_y, bias_stacked, module_enabled)
        y.copy_(result)
