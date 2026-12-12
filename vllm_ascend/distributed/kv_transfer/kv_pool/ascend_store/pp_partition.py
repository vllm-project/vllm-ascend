# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline ownership for cache descriptors; independent of tensor layout."""

import hashlib
import re
from bisect import bisect_right
from collections.abc import Sequence


def resolve_pp_partitions(num_layers: int, pp_size: int, value: str | None = None) -> tuple[int, ...]:
    """Match Core's contiguous partition policy, including uneven defaults."""
    if num_layers <= 0 or pp_size <= 0:
        raise ValueError("Layer count and PP size must be positive")
    if value is None:
        parts = [num_layers // pp_size] * pp_size
        for offset in range(2, num_layers % pp_size + 2):
            parts[-offset] += 1
    else:
        try:
            parts = [int(item.strip()) for item in value.split(",")]
        except (ValueError, AttributeError) as error:
            raise ValueError(f"Invalid PP layer partition: {value!r}") from error
    if len(parts) != pp_size or sum(parts) != num_layers or any(part < 0 for part in parts):
        raise ValueError(f"PP partition {parts} must contain {pp_size} nonnegative counts summing to {num_layers}")
    return tuple(parts)


def layer_pp_rank(layer: int, partitions: Sequence[int]) -> int:
    """Physical draft layers follow target layers and belong to the final stage."""
    if layer < 0 or not partitions or any(part < 0 for part in partitions) or sum(partitions) <= 0:
        raise ValueError("Invalid physical layer or PP partition")
    ends = []
    end = 0
    for count in partitions:
        end += count
        ends.append(end)
    return min(bisect_right(ends, layer), len(partitions) - 1)


def cache_entry_layer_ids(layers: Sequence[int], offsets: Sequence[int], num_entries: int) -> tuple[int, ...]:
    """Expand physical layer ownership using actual descriptor boundaries."""
    if (
        len(offsets) != len(layers) + 1
        or not offsets
        or offsets[0] != 0
        or offsets[-1] != num_entries
        or any(a > b for a, b in zip(offsets, offsets[1:]))
        or len(set(layers)) != len(layers)
        or any(layer < 0 for layer in layers)
    ):
        raise ValueError("Invalid cache layer descriptor offsets/physical IDs")
    return tuple(layer for layer, start, end in zip(layers, offsets, offsets[1:]) for _ in range(end - start))


class PPTransferAddresses(list[int]):
    """List-compatible addresses carrying ownership through partial-block clipping."""

    def __init__(self, addresses: Sequence[int], layer_ids: Sequence[int], head_ranks: Sequence[int] | None = None):
        super().__init__(addresses)
        if len(addresses) != len(layer_ids):
            raise ValueError("Every transfer descriptor must have a physical layer owner")
        if head_ranks is not None and len(head_ranks) != len(addresses):
            raise ValueError("Every head-sharded descriptor must have a head owner")
        self.layer_ids = tuple(layer_ids)
        self.head_ranks = tuple(head_ranks) if head_ranks is not None else None


def pp_pool_namespace(namespace: str, partitions: Sequence[int] | None) -> str:
    """Never mix old equal-slice objects or objects from different PP plans."""
    if partitions is None or len(partitions) <= 1:
        return namespace
    encoded = ",".join(map(str, partitions))
    digest = hashlib.sha256(encoded.encode()).hexdigest()[:16]
    return f"{namespace}@pp-layout-v1:{digest}"


def replace_pp_rank(key: str, rank: int) -> str:
    result, count = re.subn(r"@pp_rank:\d+(?=@|$)", f"@pp_rank:{rank}", key)
    if count != 1:
        raise ValueError("A pool key must contain exactly one PP rank field")
    return result


def replace_head_rank(key: str, rank: int) -> str:
    result, count = re.subn(r"@head_or_tp_rank:\d+(?=@|$)", f"@head_or_tp_rank:{rank}", key)
    if count != 1:
        raise ValueError("A pool key must contain exactly one head rank field")
    return result
