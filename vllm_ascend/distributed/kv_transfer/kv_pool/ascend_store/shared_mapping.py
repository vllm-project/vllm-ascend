# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logical sequence mapping, independent of pool keys and physical addresses.

All positions here are uncompressed logical token positions. A caller must
resolve a component's effective sharding first. Compression, head slicing,
replicated indexer packing and physical block/stride conversion are separate
adapters; these helpers do not establish support for those layouts.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SequenceLayout:
    shard_count: int = 1
    interleave: int = 1

    def __post_init__(self):
        for value in (self.shard_count, self.interleave):
            if type(value) is not int or value < 1:
                raise ValueError("Sequence shard count and interleave must be positive integers")

    def locate(self, token: int) -> tuple[int, int]:
        """Return the sequence owner and rank-local token offset."""
        if type(token) is not int or token < 0:
            raise ValueError("Logical token must be a nonnegative integer")
        stripe, inner = divmod(token, self.interleave)
        return stripe % self.shard_count, stripe // self.shard_count * self.interleave + inner


@dataclass(frozen=True)
class SequenceCopy:
    global_start: int
    source_rank: int
    source_start: int
    destination_start: int
    token_count: int


def map_sequence_range(
    source: SequenceLayout,
    destination: SequenceLayout,
    destination_rank: int,
    first: int,
    last: int,
) -> tuple[SequenceCopy, ...]:
    """Map [first, last) into one destination sequence shard.

    Skip stripes owned by other destination ranks. Split at either peer's
    stripe boundary so each result is contiguous on both sides. No source
    replicas, physical blocks, pool objects or DMA operations are selected.
    """
    if type(destination_rank) is not int or not 0 <= destination_rank < destination.shard_count:
        raise ValueError("Invalid destination sequence rank")
    if type(first) is not int or type(last) is not int or not 0 <= first <= last:
        raise ValueError("Sequence interval must satisfy 0 <= first <= last")
    copies: list[SequenceCopy] = []
    cursor = first
    while cursor < last:
        owner, destination_start = destination.locate(cursor)
        if owner != destination_rank:
            stripe = cursor // destination.interleave
            cursor = (stripe + (destination_rank - owner) % destination.shard_count) * destination.interleave
            continue
        source_rank, source_start = source.locate(cursor)
        stop = last
        if source.shard_count > 1:
            stop = min(stop, (cursor // source.interleave + 1) * source.interleave)
        if destination.shard_count > 1:
            stop = min(stop, (cursor // destination.interleave + 1) * destination.interleave)
        copies.append(SequenceCopy(cursor, source_rank, source_start, destination_start, stop - cursor))
        cursor = stop
    return tuple(copies)
