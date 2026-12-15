# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Punica entry points for A3/A5. No dependency on native LoRA schemas."""

import torch
from vllm.triton_utils import HAS_TRITON


def warmup_linear(seen, x, y, weights_a, weights_b, widths, scale, add_inputs, max_seqs):
    """Exercise the other launch shapes with inactive IDs during the model profile."""
    from vllm_ascend.ops.triton.lora_expand import try_bgmv_linear, try_lora_expand
    from vllm_ascend.ops.triton.lora_shrink import try_lora_shrink

    # The MC2 profile can run a smaller batch before the main profile.
    limit = min(x.size(0), 257)
    key = (x.device, x.dtype, y.dtype, x.size(1), widths, weights_a[0].shape, weights_a[0].dtype, add_inputs, limit)
    if key in seen:
        return
    # Reuse the profiled tensors. No adapter is selected, so the launches
    # preserve both the dummy forward's output and the live routing buffers.
    ids = torch.full((limit,), -1, dtype=torch.long, device=x.device)
    fused = add_inputs and try_bgmv_linear(x[:1], weights_a, weights_b, y[:1], ids[:1], scale, widths)
    # Match the row thresholds in _launch_bgmv, _launch_sgmv and _launch_expand.
    # Five rows cover the first non-fused decode and 257 the long rank-8 prefill.
    decode_sizes = (1, 4, 5, 16, 32, 64, 129, 256)
    prefill_sizes = (4, 8, 32, 64, 257)
    offset = 0
    for a, b, width in zip(weights_a, weights_b, widths):
        z = torch.empty((limit, a.size(-2)), dtype=torch.float32, device=x.device)
        # Cover vector, grouped-row and dot schedules reachable by this model.
        for rows in decode_sizes:
            if rows > min(limit, max_seqs) or (fused and rows <= 4):
                continue
            try_lora_shrink(x[:rows], a, z[:rows], ids[:rows], scale)
            try_lora_expand(z[:rows], b, y[:rows], ids[:rows], offset, width, add_inputs)
        for rows in prefill_sizes:
            if rows > limit or (fused and rows <= 4):
                continue
            lengths = torch.full_like(ids[:1], rows)
            try_lora_shrink(x[:rows], a, z[:rows], ids[:1], scale, lengths, rows)
            try_lora_expand(z[:rows], b, y[:rows], ids[:1], offset, width, add_inputs, lengths, rows)
        offset += width
    seen.add(key)


def _torch_project(x, weight, out, ids, lengths, scale, add_inputs):
    """Static-shape fallback without a per-token copy of the full adapter bank."""
    # Bound the FP32 gather for large vocabularies and expert matrices.
    row_bytes = 4 * (weight.size(1) * weight.size(2) + ids.numel())
    chunk = max(1, (32 * 1024 * 1024) // row_bytes)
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
        value = torch.bmm(selected.float(), x[start:stop].float().unsqueeze(2)).squeeze(2)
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
            from vllm_ascend.ops.triton.lora_shrink import try_lora_shrink

            if try_lora_shrink(x, weight, y, ids, scale, lengths, max_len, starts):
                return
        else:
            from vllm_ascend.ops.triton.lora_expand import try_lora_expand

            if try_lora_expand(x, weight, y, ids, offset, width, add_inputs, lengths, max_len, starts):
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
