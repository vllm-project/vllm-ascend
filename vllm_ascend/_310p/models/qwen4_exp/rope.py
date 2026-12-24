# SPDX-License-Identifier: Apache-2.0

import torch

from .native_qsa_prepare import axis_masks, rope_schedule


def interleaved_rope_table(positions, cache, sections, schedule=None):
    """Reuse the gather and axis selection within a single captured forward."""
    if schedule is not None:
        key = (
            positions.data_ptr(),
            positions.shape,
            positions.stride(),
            positions.dtype,
            cache.data_ptr(),
            cache.shape,
            cache.stride(),
            cache.dtype,
            tuple(sections),
        )
        if key in schedule:
            return schedule[key][0]

    cos_sin = cache[positions.clamp(0, cache.shape[0] - 1).contiguous()]
    if schedule is None:
        return merge_interleaved_mrope(cos_sin, sections, positions.device)

    with rope_schedule(schedule):
        table = merge_interleaved_mrope(cos_sin, sections, positions.device)
    # Keep both source views alive so their addresses cannot be recycled during capture.
    schedule[key] = table, positions, cache
    return table


def merge_interleaved_mrope(cos_sin, sections, device):
    # Select the same axis for both halves without strided in-place writes.
    half = cos_sin.shape[-1] // 2
    axis1, axis2 = axis_masks(half, sections, device)
    cos_sin = torch.where(axis2, cos_sin[2], torch.where(axis1, cos_sin[1], cos_sin[0]))
    return cos_sin


def apply_prepared_rope(delegate, positions, query, key, offsets):
    from vllm_ascend.models.qwen4_exp.qsa import apply_qsa_rope

    if offsets is not None:
        positions = positions + offsets
    if positions.ndim == 2 and not getattr(delegate, "mrope_section", None):
        # Text-only RoPE may be constructed without an MRoPE section.
        positions = positions[0]
    head_size = delegate.head_size
    q = apply_qsa_rope(delegate, positions, query.unflatten(-1, (-1, head_size))).reshape_as(query)
    k = None
    if key is not None:
        k = apply_qsa_rope(delegate, positions, key.unflatten(-1, (-1, head_size))).reshape_as(key)
    return q, k
