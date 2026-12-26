# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Punica entry points for A3/A5. No dependency on native LoRA schemas."""

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.lora import use_batch_invariant_lora
from vllm_ascend.lora.lora_ops import _lora_is_capturing

if HAS_TRITON:
    from vllm_ascend.ops.triton import lora_expand, lora_shrink
    from vllm_ascend.ops.triton.batch_invariant.matmul import bmm_batch_invariant

if TYPE_CHECKING:
    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def lora_linear(
    wrapper: "PunicaWrapperNPU",
    x: torch.Tensor,
    y: torch.Tensor,
    weights_a: tuple[torch.Tensor, ...],
    weights_b: tuple[torch.Tensor, ...],
    widths: tuple[int, ...],
    scale: float,
    add_inputs: bool,
) -> None:
    """Route all slices together and update the active rows of y in place."""
    x = x.view(-1, x.size(-1))
    y = y.view(-1, y.size(-1))
    rows, rank = x.size(0), weights_b[0].size(-1)

    if HAS_TRITON and get_mrv2_in_profile_run() and x.device.type == "npu" and rows:
        seen = wrapper._profiled_lora_shapes
        max_seqs = wrapper._seq_start_locs.size(0)
        warmup_linear(seen, x, y, weights_a, weights_b, widths, scale, add_inputs, max_seqs)

    # The fused small-batch kernel needs neither scratch space nor prefill metadata.
    # Fused decode and segmented prefill reduce K in different orders.
    invariant = use_batch_invariant_lora()
    fast_path = HAS_TRITON and add_inputs and rank == 8 and not invariant
    if fast_path and rows <= 4 and not _lora_is_capturing():
        ids = wrapper._get_token_lora_indices(x)
        if lora_expand.try_bgmv_linear(x, weights_a, weights_b, y, ids, scale, widths):
            return

    buffer = wrapper._get_shrink_buffer(len(widths), rows, rank, x.device)
    if not invariant and wrapper._use_sgmv():
        starts, lengths, ids, _, max_len, _ = wrapper.prefill_metadata
        if fast_path and lora_expand.try_sgmv_linear(
            x, weights_a, weights_b, y, ids, lengths, scale, widths, buffer[0]
        ):
            return
    else:
        ids = wrapper._get_token_lora_indices(x)
        starts = lengths = None
        max_len = 0

    for a, z in zip(weights_a, buffer):
        _project(x, a, z, ids, 0, rank, starts=starts, lengths=lengths, max_len=max_len, scale=scale)
    offset = 0
    for b, z, width in zip(weights_b, buffer, widths):
        _project(z, b, y, ids, offset, width, starts=starts, lengths=lengths, max_len=max_len, add_inputs=add_inputs)
        offset += width


# Match the vector, grouped-row and dot thresholds in _launch_bgmv and
# _launch_expand. Fused rank-8 decode first uses separate kernels at 5 rows.
_BGMV_WARMUP_ROWS = (1, 4, 16, 32, 33, 64, 129, 256)


def warmup_logits(x, a, z, b, y, scale):
    """The sampler profiles the largest batch, which can skip smaller decode tiles."""
    if not HAS_TRITON or x.device.type != "npu":
        return
    ids = torch.full((min(x.size(0), _BGMV_WARMUP_ROWS[-1]),), -1, dtype=torch.long, device=x.device)
    for rows in _BGMV_WARMUP_ROWS:
        if rows >= x.size(0):
            break
        lora_shrink.try_lora_shrink(x[:rows], a, z[:rows], ids[:rows], scale)
    # At 64 rows Expand may switch from vector to dot. The actual profile
    # covers the larger schedule, so only the vector launch can be missing.
    if x.size(0) >= 64:
        width = min(b.size(-2), y.size(1))
        lora_expand.try_lora_expand(z[:1], b, y[:1], ids[:1], 0, width, True)


def warmup_linear(seen, x, y, weights_a, weights_b, widths, scale, add_inputs, max_seqs):
    """Exercise the other launch shapes with inactive IDs during the model profile."""

    # The MC2 profile can run a smaller batch before the main profile.
    limit = min(x.size(0), 257)
    key = (x.device, x.dtype, y.dtype, x.size(1), widths, weights_a[0].shape, weights_a[0].dtype, add_inputs, limit)
    if key in seen:
        return
    # Reuse the profiled tensors. No adapter is selected, so the launches
    # preserve both the dummy forward's output and the live routing buffers.
    ids = torch.full((limit,), -1, dtype=torch.long, device=x.device)
    invariant = use_batch_invariant_lora()
    fused = (
        not invariant
        and add_inputs
        and lora_expand.try_bgmv_linear(x[:1], weights_a, weights_b, y[:1], ids[:1], scale, widths)
    )
    offset = 0
    for a, b, width in zip(weights_a, weights_b, widths):
        z = torch.empty((limit, a.size(-2)), dtype=torch.float32, device=x.device)
        # In BI mode the per-token kernels also handle prefill beyond max_seqs.
        for rows in (5, 16, 256) if fused else _BGMV_WARMUP_ROWS:
            if rows > (limit if invariant else min(limit, max_seqs)):
                break
            lora_shrink.try_lora_shrink(x[:rows], a, z[:rows], ids[:rows], scale)
            lora_expand.try_lora_expand(z[:rows], b, y[:rows], ids[:rows], offset, width, add_inputs)
        if invariant:
            offset += width
            continue
        # Clamp the last tile to the actual profile capacity.
        for capacity in (4, 16, 32, 64, 257):
            rows = min(capacity, limit)
            if fused and rows <= 4:
                continue
            lengths = torch.full_like(ids[:1], rows)
            lora_shrink.try_lora_shrink(x[:rows], a, z[:rows], ids[:1], scale, lengths, rows)
            lora_expand.try_lora_expand(z[:rows], b, y[:rows], ids[:1], offset, width, add_inputs, lengths, rows)
            if rows == limit:
                break
        # Rank 8 switches to dot above 256 total rows. With nine or more
        # segments, the longest segment can still select a 32-row tile.
        if a.size(-2) == 8 and limit > 256 and max_seqs >= 9 and width >= 64:
            lengths = torch.full_like(ids[:1], 32)
            lora_expand.try_lora_expand(z, b, y[:limit], ids[:1], offset, width, add_inputs, lengths, 32)
        offset += width
    seen.add(key)


def _torch_project(x, weight, out, ids, lengths, scale, add_inputs):
    """Static-shape fallback without a per-token copy of the full adapter bank."""
    # Bound the FP32 gather for large vocabularies and expert matrices.
    row_bytes = 4 * (weight.size(1) * weight.size(2) + ids.numel())
    chunk = max(1, (32 * 1024 * 1024) // row_bytes)
    # Standalone calls can precede the engine's aten::bmm registration.
    # Keep the contraction independent of chunk size for unsupported ranks.
    bmm = bmm_batch_invariant if HAS_TRITON and x.device.type == "npu" and use_batch_invariant_lora() else torch.bmm
    ends = lengths.cumsum(0) if lengths is not None else None
    for start in range(0, x.size(0), chunk):
        stop = min(start + chunk, x.size(0))
        if ends is None:
            slots = ids[start:stop]
        else:
            # repeat_interleave without a fixed output size synchronizes during capture.
            rows = torch.arange(start, stop, device=x.device)
            seq = (rows[:, None] >= ends[None, :]).sum(1)
            slots = torch.where(seq < ids.numel(), ids[seq.clamp_max(ids.numel() - 1)], -1)
        active = (slots >= 0) & (slots < weight.size(0))
        selected = weight[slots.clamp(0, weight.size(0) - 1).long()]
        value = bmm(selected.float(), x[start:stop].float().unsqueeze(2)).squeeze(2)
        if scale != 1.0:
            value.mul_(scale)
        target = out[start:stop]
        if add_inputs:
            value.add_(target.float())
        target.copy_(torch.where(active[:, None], value.to(target.dtype), target))


def _project(x, weight, y, ids, offset, width, *, lengths=None, starts=None, max_len=0, scale=None, add_inputs=False):
    # The Triton entry points validate the full layout before launching.
    # Only redo the generic shape checks when using the Torch implementation.
    if HAS_TRITON and x.device.type == "npu" and x.numel() and width and ids.numel():
        if scale is not None:
            if lora_shrink.try_lora_shrink(x, weight, y, ids, scale, lengths, max_len, starts):
                return
        else:
            if lora_expand.try_lora_expand(x, weight, y, ids, offset, width, add_inputs, lengths, max_len, starts):
                return

    if weight.ndim == 4 and weight.size(1) == 1:
        weight = weight.squeeze(1)
    if (
        x.ndim != 2
        or y.ndim != 2
        or weight.ndim != 3
        or not weight.size(0)
        or x.size(0) != y.size(0)
        or weight.size(2) != x.size(1)
        or offset < 0
        or width < 0
        or offset + width > y.size(1)
        or width > weight.size(1)
        or (scale is not None and (width != weight.size(1) or width != y.size(1)))
    ):
        raise ValueError("Invalid LoRA projection shape or slice")
    if (
        ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not (x.device == y.device == weight.device == ids.device)
        or (lengths is None and ids.numel() != x.size(0))
        or (
            lengths is not None
            and (
                lengths.device != x.device
                or lengths.shape != ids.shape
                or lengths.dtype not in (torch.int32, torch.int64)
            )
        )
    ):
        raise ValueError("Invalid LoRA routing metadata")
    if not width or not x.size(0) or not ids.numel():
        return
    _torch_project(
        x, weight[:, :width], y[:, offset : offset + width], ids, lengths, 1.0 if scale is None else scale, add_inputs
    )


def bgmv_shrink(inputs, lora_a_weights, output_tensor, lora_indices_tensor, scaling=1.0):
    _project(inputs, lora_a_weights, output_tensor, lora_indices_tensor, 0, output_tensor.size(1), scale=scaling)


def sgmv_shrink(
    inputs,
    lora_a_weights,
    output_tensor,
    b_seq_start_loc,
    seq_len_tensor,
    lora_indices_tensor,
    batches,
    max_seq_length,
    token_nums,
    scaling,
):
    _project(
        inputs,
        lora_a_weights,
        output_tensor,
        lora_indices_tensor,
        0,
        output_tensor.size(1),
        lengths=seq_len_tensor,
        starts=b_seq_start_loc,
        max_len=max_seq_length,
        scale=scaling,
    )


def bgmv_expand(inputs, lora_b_weights, output_tensor, lora_indices_tensor, add_inputs=True):
    width = min(lora_b_weights.size(-2), output_tensor.size(1))
    return bgmv_expand_slice(inputs, lora_b_weights, output_tensor, lora_indices_tensor, 0, width, add_inputs)


def bgmv_expand_slice(
    inputs,
    lora_b_weights,
    output_tensor,
    lora_indices_tensor,
    slice_offset,
    slice_size,
    add_inputs=True,
):
    _project(
        inputs,
        lora_b_weights,
        output_tensor,
        lora_indices_tensor,
        slice_offset,
        slice_size,
        add_inputs=add_inputs,
    )
    return output_tensor


def sgmv_expand(
    inputs,
    lora_b_weights,
    output_tensor,
    b_seq_start_loc,
    seq_len_tensor,
    lora_indices_tensor,
    batches,
    max_seq_length,
    token_nums,
    add_inputs=False,
):
    width = min(lora_b_weights.size(-2), output_tensor.size(1))
    _project(
        inputs,
        lora_b_weights,
        output_tensor,
        lora_indices_tensor,
        0,
        width,
        lengths=seq_len_tensor,
        starts=b_seq_start_loc,
        max_len=max_seq_length,
        add_inputs=add_inputs,
    )
    return output_tensor


def sgmv_expand_slice(
    inputs,
    lora_b_weights,
    output_tensor,
    b_seq_start_loc,
    seq_len_tensor,
    lora_indices_tensor,
    batches,
    max_seq_length,
    token_nums,
    slice_offset,
    slice_size,
    add_inputs=False,
):
    _project(
        inputs,
        lora_b_weights,
        output_tensor,
        lora_indices_tensor,
        slice_offset,
        slice_size,
        lengths=seq_len_tensor,
        starts=b_seq_start_loc,
        max_len=max_seq_length,
        add_inputs=add_inputs,
    )
    return output_tensor
