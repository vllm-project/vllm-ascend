# SPDX-License-Identifier: Apache-2.0
"""Torch Ascend adapters for the upstream vision encoder's CUDA operations."""

from functools import cache

import torch
import torch.nn.functional as F
from vllm.models.inkling2.nvidia.ops.vision import _rope_inv_freq


@cache
def _channel_values(values, device):
    return torch.tensor(values, dtype=torch.float32, device=device)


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
    mean, clip_std, std = (_channel_values(t, pixels.device) for t in (mean, clip_std, std))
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
    freq = _rope_inv_freq(self.head_dim, hidden.device)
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
