# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side geometry for a single-host, aligned prefill benchmark."""

import random
from dataclasses import dataclass

BLOCK = 128
TILE = 8
DIM = 256
KV_HEADS = 2
Q_HEADS = 32
PAYLOAD = BLOCK * KV_HEADS * DIM
SCALE_BYTES = BLOCK * KV_HEADS * 4
PAGE_BYTES = 2 * PAYLOAD + SCALE_BYTES


@dataclass(frozen=True)
class Layout:
    ranks: int
    tokens: int

    def __post_init__(self):
        if self.ranks not in (2, 4):
            raise ValueError("Launch with two or four local workers")
        if self.tokens > 2**31 // (DIM * Q_HEADS):
            raise ValueError("Token count exceeds the benchmark index range")
        if self.tokens <= 0 or self.tokens % BLOCK or self.tokens % (2 * self.ranks * TILE):
            raise ValueError("Use a positive whole number of pages and tile-aligned half shards")

    @property
    def local(self):
        return self.tokens // self.ranks

    @property
    def pages(self):
        return self.tokens // BLOCK

    def page_table(self, receiver):
        # Keep page zero and the final page as canaries. Each replica has
        # its own physical page numbering even for the same logical token.
        pages = list(range(1, self.pages + 1))
        random.Random(47 + receiver).shuffle(pages)
        return pages

    def destinations(self, sender):
        """First physical slot per tile per receiver, local destination first."""
        half = self.local // 2
        tables = [self.page_table((sender + i) % self.ranks) for i in range(self.ranks)]
        result = []
        for start in range(0, self.local, TILE):
            logical = sender * half + start if start < half else self.tokens - (sender + 1) * half + (start - half)
            page, pos = divmod(logical, BLOCK)
            result.append([table[page] * BLOCK + pos for table in tables])
        return result


def split_programs(cores, q_programs):
    if not 0 < q_programs < cores:
        raise ValueError("Reserve at least one program each for Q and KV")
    return q_programs, cores - q_programs
