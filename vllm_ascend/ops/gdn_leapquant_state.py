# SPDX-License-Identifier: Apache-2.0
"""K64 checkpoint fields in INT32 words and request-local FP32 history."""

from dataclasses import dataclass

import torch

RANK = 4
WINDOW = 16


@dataclass(frozen=True)
class GDNPageLayout:
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int

    def __post_init__(self):
        if (self.key_heads, self.value_heads, self.key_dim, self.value_dim) != (8, 24, 128, 128):
            raise ValueError("K64 requires 8 key and 24 value heads of width 128 per TP rank")

    @property
    def offsets(self):
        # Match Page::Make. Only the first key_heads smoothing vectors
        # are populated. The FP16 factors use [head, half, rank, 64].
        h, v, k = self.value_heads, self.value_dim, self.key_dim
        smooth = h * v * k // 4
        scale = smooth + h * k
        left = scale + h * 2 * v
        right = left + h * v * RANK // 2
        cursor = right + h * k * RANK // 2
        # History offsets are relative to the request slot, independent of page IDs.
        keys = WINDOW * h * v
        gates = keys + WINDOW * self.key_heads * k
        return cursor, (smooth, scale, left, right, 0, keys, gates)

    @property
    def ring_words(self) -> int:
        return self.offsets[1][-1] + WINDOW * self.value_heads

    @property
    def checkpoint_words(self) -> int:
        return self.offsets[0] + 8  # padded 32-byte cursor

    def basis(self, device: torch.device) -> torch.Tensor:
        generator = torch.Generator(device="cpu").manual_seed(42)
        basis = torch.randn(self.value_dim, RANK, device="cpu", dtype=torch.float32, generator=generator)
        return basis.t().contiguous().view(self.value_dim, RANK).to(device)
