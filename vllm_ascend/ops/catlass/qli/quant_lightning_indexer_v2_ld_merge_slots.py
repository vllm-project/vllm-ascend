from __future__ import annotations

CHUNK = 128


N_BINS = 256


UB_LIMIT_BYTES = 219136


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


def _topk_pad(topk: int) -> int:
    return (topk + 255) // 256 * 256


def estimate_ld_merge_ub(topk: int, parts_per_round: int) -> int:
    topk_pad = _topk_pad(topk)
    allocations = (
        (topk_pad + parts_per_round * topk) * 2,  # merge keys
        2 * topk_pad * 8,  # carry indices, two Int64 slots
        topk_pad * 2,  # carry keys
        (topk_pad + CHUNK) * 2,  # selected merge positions
        N_BINS * 4,  # histogram
        (N_BINS + 32) * 4,  # prefix scalars
    )
    return sum(_align256(size) for size in allocations)


def choose_parts_per_round(topk: int) -> int:
    best = 0
    for parts in range(1, 65):
        if _topk_pad(topk) + parts * topk > 32767:
            break
        if estimate_ld_merge_ub(topk, parts) <= UB_LIMIT_BYTES:
            best = parts
    if best < 1:
        raise ValueError(f"topk={topk} cannot fit an LD merge round")
    return best
