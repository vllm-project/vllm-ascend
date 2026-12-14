"""Schedule the native TextGatedResidual GEMMs by logical position within each prompt."""

from contextvars import ContextVar
from functools import lru_cache

import torch
import torch.nn.functional as F


scheduled_rows = ContextVar("q4_textgr_scheduled_rows", default=None)


@lru_cache(maxsize=64)
def plan(spans, rows):
    """Return (packed row, real count, left padding, canonical width); width 0 uses 128-row caps."""
    if spans is None:
        return ()
    parts = []
    packed = 0
    for start, count, cut in spans:
        if min(start, count, cut) < 0:
            raise ValueError("Invalid prompt span")
        # Short prompts and all generated rows use the established 128-row kernel.
        wide_end = cut // 512 * 512
        left, end = start, min(start + count, wide_end)
        while left < end:
            # Pick the same tile from the complete prompt for both full and interrupted prefill.
            block_start = left // 8192 * 8192
            remaining = wide_end - block_start
            tile = 8192
            while tile >= 512:
                if remaining >= tile:
                    if left < block_start + tile:
                        break
                    block_start += tile
                    remaining -= tile
                tile //= 2
            size = min(end, block_start + tile) - left
            if tile < 512 or size <= 0:
                raise ValueError("Invalid native prompt tile boundary")
            parts.append((packed + left - start, size, left - block_start, tile))
            left += size
        packed += count
    if packed > rows:
        raise ValueError("Scheduled rows exceed the hidden state tensor")
    if not parts:
        return ()
    layout = []
    cursor = 0
    for offset, count, pad, tile in parts:
        if cursor < offset:
            layout.append((cursor, offset - cursor, 0, 0))
        layout.append((offset, count, pad, tile))
        cursor = offset + count
    if cursor < rows:
        layout.append((cursor, rows - cursor, 0, 0))
    from q4_wide_prompt_layout import pack_wide

    return pack_wide(tuple(layout))


def execute(x, down, up, gate, gamma, channels, eps, save, layout):
    from q4_textgr_chunks import forward

    parts = []
    for offset, count, pad, width in layout:
        block = x[:, offset : offset + count].contiguous()
        if width:
            if count != width:
                block = F.pad(block, (0, 0, pad, width - count - pad))
            values = torch.ops.cann_ops_transformer.text_gated_residual(
                block,
                down,
                up,
                w_gate=gate,
                channels=channels,
                gamma=gamma,
                eps=eps,
                need_backward=save,
            )
            if count != width:
                values = tuple(v[:, pad : pad + count] if v.numel() else v for v in values)
        else:
            values = forward(block, down, up, gate, gamma, channels, eps, save)
        parts.append(values)
    if len(parts) == 1:
        return parts[0]
    return tuple(
        torch.cat(tensors, 1) if tensors[0].numel() else tensors[0]
        for tensors in zip(*parts, strict=True)
    )
