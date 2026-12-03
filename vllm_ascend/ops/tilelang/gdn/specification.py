# SPDX-License-Identifier: Apache-2.0
"""CPU-only specialization contract shared by build, dispatch and allocation."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Specification:
    key_heads: int = 8
    value_heads: int = 24
    activation: str = "sigmoid"
    max_tokens: int = 8192
    max_sequences: int = 128
    max_chunks: int = 256
    chunk: int = 64
    head_dim: int = 128

    def __post_init__(self):
        if self.key_heads not in (2, 4, 8, 16) or self.value_heads not in (
            2 * self.key_heads,
            3 * self.key_heads,
            4 * self.key_heads,
        ):
            raise ValueError("Requires 2, 4, 8 or 16 rank-local K heads and 2, 3 or 4 V heads per K head")
        if self.activation not in ("silu", "sigmoid"):
            raise ValueError("Unsupported output gate")
        if self.chunk != 64 or self.head_dim != 128:
            raise ValueError("Requires Chunk64 and head dimension 128")
        if not (0 < self.max_tokens <= 16384 and 0 < self.max_sequences <= 128):
            raise ValueError("Unsupported token/sequence capacity")
        # The largest number of nonempty fragments for N tokens and S sequences.
        active = min(self.max_tokens, self.max_sequences)
        required = active + (self.max_tokens - active) // self.chunk
        if not required <= self.max_chunks <= 384:
            raise ValueError(f"Chunk capacity must cover {required} fragments")

    @property
    def ratio(self):
        return self.value_heads // self.key_heads

    @property
    def key_heads_per_task(self) -> int:
        # A pair of AIVs handles two K heads at a time. Ratio2 normally
        # groups two such pairs; a two-head rank needs only the first window.
        return min(4, self.key_heads) if self.ratio == 2 else 2

    @property
    def value_heads_per_task(self) -> int:
        return self.key_heads_per_task * self.ratio

    @property
    def value_heads_per_window(self) -> int:
        """Per-AIV live sibling heads; ratio4 reuses two slots in two windows."""
        return 2 if self.ratio == 4 else self.ratio

    @property
    def value_head_window_stride(self) -> int:
        """Distance between an AIV's first V head in consecutive windows."""
        return 4 if self.ratio == 2 else 2

    @property
    def windows_per_task(self) -> int:
        return self.value_heads_per_task // (2 * self.value_heads_per_window)

    def to_dict(self):
        return asdict(self)


def validate_boundaries(cu, spec):
    if len(cu) < 2 or cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        raise ValueError("Invalid CPU sequence boundaries")
    if cu[-1] > spec.max_tokens or len(cu) - 1 > spec.max_sequences:
        raise ValueError("Exceeds precompiled capacity")
    count = sum((b - a + spec.chunk - 1) // spec.chunk for a, b in zip(cu, cu[1:]))
    if count > spec.max_chunks:
        raise ValueError("Exceeds precompiled chunk capacity")
    return count
