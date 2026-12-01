from __future__ import annotations

CHUNK = 128


N_BINS = 256


UB_LIMIT_BYTES = 219136


MAX_TOPK = 8192


DEFAULT_TRUNK = 16384


TRUNK_CHOICES = (16384, 8192, 4096, 2048, 1024, 512, 256, 128)


def _align256(value: int) -> int:
    return (value + 255) // 256 * 256


def _topk_pad(topk: int) -> int:
    return (topk + 255) // 256 * 256


def estimate_local_topk_ub(topk: int, trunk: int) -> int:
    topk_pad = _topk_pad(topk)
    trunk_pad = (trunk + CHUNK - 1) // CHUNK * CHUNK
    allocations = (
        (topk_pad + trunk_pad) * 2,  # merge keys, UINT16
        2 * topk_pad * 2,  # history keys, two slots
        2 * topk_pad * 8,  # history indices, two Int64 slots
        (topk_pad + CHUNK) * 2,  # selected merge positions, Int16
        N_BINS * 4,  # radix histogram
        (N_BINS + 32) * 4,  # prefix / target scalars
    )
    return sum(_align256(size) for size in allocations)


def choose_local_trunk(topk: int) -> int:
    for trunk in TRUNK_CHOICES:
        if estimate_local_topk_ub(topk, trunk) <= UB_LIMIT_BYTES:
            return trunk
    raise ValueError(f"topk={topk} does not fit the {UB_LIMIT_BYTES} B UB budget")
