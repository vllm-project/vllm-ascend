# SPDX-License-Identifier: Apache-2.0
"""Mamba convolution-state offsets shared by pull reads and layerwise writes."""

from collections.abc import Iterator
from typing import Any


def conv_state_slices(
    config: Any,
    *,
    producer_tp: int,
    tp_ratio: int,
    shard: int,
    state_len: int,
    producer_width: int,
    dim_first: bool,
    item_size: int,
) -> Iterator[tuple[int, int, int]]:
    """Yield P offset, D offset and byte count for each packed Q/K/V slice."""
    linear_attn = getattr(config, "linear_attn_config", None)
    if linear_attn is not None:
        key_width = value_width = linear_attn["num_heads"] * linear_attn["head_dim"] // producer_tp
    else:
        key_width = config.linear_num_key_heads // producer_tp * config.linear_key_head_dim
        value_width = config.linear_num_value_heads // producer_tp * config.linear_value_head_dim

    if 2 * key_width + value_width != producer_width:
        raise ValueError("Mamba convolution state width does not match the producer Q/K/V projections")

    # SD interleaves the shards once per state row. DS stores an entire
    # state vector contiguously per channel, so each component needs one copy.
    rows, channel_bytes = (1, state_len * item_size) if dim_first else (state_len, item_size)
    offset = 0
    for _ in range(rows):
        for width in (key_width, key_width, value_width):
            size = width * channel_bytes
            yield offset, offset * tp_ratio + shard * size, size
            offset += size
