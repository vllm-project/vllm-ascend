"""Pack consecutive wide prompt rows before invoking the native TextGatedResidual op."""

from functools import lru_cache


@lru_cache(maxsize=128)
def pack_wide(layout):
    """Preserve 128- and 512-row arithmetic and group only the 1K–8K prompt tiles."""
    result = []
    index = 0
    while index < len(layout):
        offset, count, pad, width = layout[index]
        index += 1
        if width < 1024:
            result.append((offset, count, pad, width))
            continue
        end = offset + count
        while index < len(layout) and layout[index][0] == end and layout[index][3] >= 1024:
            end += layout[index][1]
            index += 1
        while offset < end:
            real = min(8192, end - offset)
            target = max(1024, 1 << (real - 1).bit_length())
            result.append((offset, real, 0, target))
            offset += real
    return tuple(result)
