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

    def slot_rows(self, sender):
        """Expand local-first tile starts into [receiver, row] in absolute rank order."""
        starts = self.destinations(sender)
        return [
            [tile[(receiver - sender) % self.ranks] + offset for tile in starts for offset in range(TILE)]
            for receiver in range(self.ranks)
        ]


def split_programs(cores, q_programs):
    if not 0 < q_programs < cores:
        raise ValueError("Reserve at least one program each for Q and KV")
    return q_programs, cores - q_programs


@dataclass(frozen=True)
class Case:
    name: str
    target: str
    launches: tuple[tuple[int, int], ...]
    native_q: bool = False

    @property
    def writes_q(self):
        return self.native_q or any(nq > 0 for nq, _ in self.launches)


def cases(cores, split, breakdown):
    """Hold the worker budget fixed when comparing local and peer stores."""
    nq, nkv = split
    result = []
    if breakdown:
        result.append(Case("native_q", "none", (), native_q=True))
        result.append(Case("kv_ipc_native_q", "ipc", ((0, cores),), native_q=True))
        for budget, q_count, kv_count in (("full", cores, cores), ("split", nq, nkv)):
            result.append(Case(f"q_{budget}", "none", ((q_count, 0),)))
            for target in ("local", "peer", "local_pair", "ipc"):
                result.append(Case(f"kv_{target}_{budget}", target, ((0, kv_count),)))
    return result + [
        Case("serial", "ipc", ((0, cores), (cores, 0))),
        Case("serial_split", "ipc", ((0, nkv), (nq, 0))),
        Case("concurrent", "ipc", (split,)),
    ]
