# SPDX-License-Identifier: Apache-2.0
"""Torch Ascend adapters for the upstream vision encoder's CUDA operations."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F


def gather_patches(pixels, offsets, patch_size, mean, clip_std, std):
    line = torch.arange(patch_size, device=pixels.device)
    channels = torch.arange(3, device=pixels.device)
    gather = (
        offsets.long()[:, None, None, None]
        + line[None, :, None, None] * (pixels.shape[1] * 3)
        + line[None, None, :, None] * 3
        + channels
    )
    values = pixels.flatten().index_select(0, gather.flatten()).view_as(gather).float()
    mean, clip_std, std = (torch.tensor(t, device=pixels.device) for t in (mean, clip_std, std))
    normalized = ((values / 255 - mean) / clip_std).to(pixels.dtype)
    return (2 * (normalized.float() * std + mean) - 1).to(pixels.dtype).flatten(1)


def embed_tokens(
    patches,
    patch_rows,
    position,
    meta,
    class_embed,
    class_position,
    pre_norm,
    layer_norm,
):
    entries = meta.tolist()
    chunks = []
    offset = 0
    while offset < len(entries):
        y, x, height, width = entries[offset]
        assert y == x == -1
        count = height * width
        pos = F.interpolate(
            position.float().permute(2, 0, 1).unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        pos = pos.squeeze(0).permute(1, 2, 0).reshape(count, -1).to(patches.dtype)
        rows = patch_rows[offset + 1 : offset + count + 1].long()
        image_patches = (patches.index_select(0, rows).float() + pos.float()).to(patches.dtype)
        cls = (class_embed.float() + class_position.float()).to(patches.dtype).view(1, -1)
        chunks.append(torch.cat((cls, image_patches)))
        offset += count + 1
    hidden = pre_norm(torch.cat(chunks).contiguous())
    return hidden, layer_norm(hidden)


def residual_norm(hidden, update, gamma, norm):
    scaled = (update.float() * gamma.float()).to(hidden.dtype)
    hidden.copy_(hidden.float() + scaled.float())
    return None if norm is None else norm(hidden)


def vision_attention(self, hidden, metadata):
    qkv = self.qkv_proj(hidden)
    q, k, v = qkv.reshape(-1, 3, self.num_heads, self.head_dim).unbind(1)
    exponents = [10000.0 ** (-dim / self.head_dim) for dim in range(0, self.head_dim, 4)]
    freq = torch.tensor(exponents, device=hidden.device)
    angles = (metadata.meta[:, [1, 0]].float() + 1).unsqueeze(-1) * freq
    cos, sin = angles.flatten(1).cos()[:, None], angles.flatten(1).sin()[:, None]

    def rotate(tensor):
        even, odd = tensor.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    q, k = rotate(q).to(v.dtype), rotate(k).to(v.dtype)
    encoded = self.mm_attention.forward_oot(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        cu_seqlens=metadata.cu_seqlens,
    )
    return self.out_proj(encoded.reshape_as(hidden))


def install():
    from vllm.models.inkling2.nvidia import vision

    vision.gather_patches = gather_patches
    vision.embed_tokens = embed_tokens
    vision.scaled_residual_norm_ = residual_norm


@contextmanager
def attention_load_scope():
    """Substitute vision attention while the upstream encoder is constructed."""
    from vllm.models.inkling2.nvidia import vision

    from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention

    class AscendInkling2VisionAttention(vision.Inkling2VisionAttention):
        def __init__(self, width, num_heads):
            super().__init__(width, num_heads)
            self.mm_attention = AscendMMEncoderAttention(num_heads, self.head_dim)

        forward = vision_attention

    with patch.object(vision, "Inkling2VisionAttention", AscendInkling2VisionAttention):
        yield
