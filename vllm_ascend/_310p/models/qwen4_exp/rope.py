# SPDX-License-Identifier: Apache-2.0

import torch

from .native_qsa_prepare import axis_masks


def merge_interleaved_mrope(cos_sin, sections, device):
    # Select the same axis for both halves without strided in-place writes.
    half = cos_sin.shape[-1] // 2
    axis1, axis2 = axis_masks(half, sections, device)
    cos_sin = torch.where(axis2, cos_sin[2], torch.where(axis1, cos_sin[1], cos_sin[0]))
    return cos_sin


def try_fused_qsa_rope(rotary_emb, tensor, cos, sin):
    rotary_dim = int(rotary_emb.rotary_dim)
    if (
        rotary_dim == 64
        and getattr(rotary_emb, "is_neox_style", False)
        and tensor.ndim == 3
        and 0 < tensor.shape[0] <= 128
        and 0 < tensor.shape[1] <= 8
        and tensor.shape[2] in (128, 256)
        and tensor.device.type == "npu"
        and tensor.dtype == cos.dtype == sin.dtype == torch.float16
        and cos.shape == sin.shape == (tensor.shape[0], 32)
        and torch.npu.is_current_stream_capturing()
    ):
        op = getattr(torch.ops._C_ascend, "qwen4_qsa_rope_310", None)
        if op is not None:
            return op(tensor.contiguous(), cos.contiguous(), sin.contiguous())
    return None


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
