# SPDX-License-Identifier: Apache-2.0

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available


def axis_masks(half, sections, device, schedule):
    key = ("axes", half, sections[1], sections[2], device)
    if schedule is not None and key in schedule:
        return schedule[key]
    columns = torch.arange(half, device=device, dtype=torch.int32)
    lane = columns % 3
    masks = tuple(((lane == i) & (columns < sections[i] * 3)).repeat(2) for i in (1, 2))
    if schedule is not None:
        schedule[key] = masks
    return masks


def interleaved_rope_table(cache, sections, positions=None):
    """Main Q/K supply prepared rows. Indexer positions can refer to earlier groups."""
    schedule = None
    if is_forward_context_available():
        schedule = vars(get_forward_context()).setdefault("_qsa_310p_rope", {})
    capturing = schedule is not None and torch.npu.is_current_stream_capturing()
    if capturing:
        from vllm_ascend.models.qwen4_exp.input_adapter import _tensor_storage_signature

        key = (
            _tensor_storage_signature(cache),
            _tensor_storage_signature(positions) if positions is not None else None,
            tuple(sections),
        )
        if key in schedule:
            return schedule[key][0]

    rows = cache if positions is None else cache[positions.clamp(0, cache.shape[0] - 1).contiguous()]
    table = merge_interleaved_mrope(rows, sections, cache.device, schedule)
    if capturing:
        # Keep both source views alive until capture ends to prevent address reuse.
        schedule[key] = table, positions, cache
    return table


def merge_interleaved_mrope(cos_sin, sections, device, schedule):
    # Select the same axis for both halves without strided in-place writes.
    half = cos_sin.shape[-1] // 2
    axis1, axis2 = axis_masks(half, sections, device, schedule)
    cos_sin = torch.where(axis2, cos_sin[2], torch.where(axis1, cos_sin[1], cos_sin[0]))
    return cos_sin


def apply_310p_rope(delegate, positions, query, key, offsets, rows):
    from vllm_ascend.models.qwen4_exp.qsa import _apply_qsa_rotary, apply_qsa_rope

    if rows is not None:
        if positions.ndim == 2:
            rows = interleaved_rope_table(rows, delegate.mrope_section)
        cos, sin = rows.chunk(2, dim=-1)
    else:
        if offsets is not None:
            positions = positions + offsets
        if positions.ndim == 2 and not getattr(delegate, "mrope_section", None):
            positions = positions[0]

    def rotate(x):
        heads = x.unflatten(-1, (-1, delegate.head_size))
        if rows is None:
            return apply_qsa_rope(delegate, positions, heads).reshape_as(x)
        return _apply_qsa_rotary(delegate, heads, cos, sin).reshape_as(x)

    return rotate(query), rotate(key) if key is not None else None
