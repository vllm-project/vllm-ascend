# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only descriptor planning for GDN head-sharded state transfers."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class StateSegment:
    component: int
    offset_bytes: int
    size_bytes: int


def plan_gdn_head_shards(
    conv_shape: Sequence[int],
    conv_stride: Sequence[int],
    conv_parts: Sequence[int],
    ssm_shape: Sequence[int],
    ssm_stride: Sequence[int],
    element_sizes: Sequence[int],
    num_shards: int,
) -> tuple[tuple[StateSegment, ...], ...]:
    """Describe Q/K/V and SSM slices in producer-shard serialization order.

    Shapes/strides exclude the cache-block axis. Offsets are relative to each
    component's block address. Both convolution orientations are supported;
    inner state views must be dense, but blocks may have an outer slab stride.
    A consumer with fewer head shards uses these descriptors to read each
    producer object directly into the corresponding slice of its own state.
    """
    if num_shards <= 0 or len(element_sizes) != 2 or any(x <= 0 for x in element_sizes):
        raise ValueError("Positive shard count and two element sizes are required")
    if len(conv_shape) != 2 or len(conv_stride) != 2 or len(conv_parts) != 3:
        raise ValueError("Expected a two-axis Q/K/V convolution state")
    if len(ssm_shape) != 3 or len(ssm_stride) != 3:
        raise ValueError("Expected SSM state [heads, value_dim, key_dim]")
    if any(x <= 0 for x in (*conv_shape, *conv_stride, *conv_parts, *ssm_shape, *ssm_stride)):
        raise ValueError("State geometry must be positive")
    channels = sum(conv_parts)
    axes = [axis for axis, width in enumerate(conv_shape) if width == channels]
    if len(axes) != 1:
        raise ValueError("Convolution channel axis must be unambiguous")
    axis = axes[0]
    if tuple(conv_stride) != (conv_shape[1], 1):
        raise ValueError("Convolution state must be dense inside each block")
    if tuple(ssm_stride) != (ssm_shape[1] * ssm_shape[2], ssm_shape[2], 1):
        raise ValueError("SSM state must be dense inside each block")
    if any(width % num_shards for width in conv_parts) or ssm_shape[0] % num_shards:
        raise ValueError("Every Q/K/V width and SSM head count must divide the shard count")

    plans = []
    for shard in range(num_shards):
        segments = []
        rows = range(conv_shape[0]) if axis == 1 else range(1)
        for row in rows:
            part_start = 0
            for width in conv_parts:
                local_width = width // num_shards
                channel_start = part_start + shard * local_width
                offset = row * conv_stride[0] + channel_start if axis == 1 else channel_start * conv_stride[0]
                count = local_width if axis == 1 else local_width * conv_shape[1]
                segments.append(StateSegment(0, offset * element_sizes[0], count * element_sizes[0]))
                part_start += width
        ssm_bytes = prod(ssm_shape) * element_sizes[1] // num_shards
        segments.append(StateSegment(1, shard * ssm_bytes, ssm_bytes))
        plans.append(tuple(segments))
    return tuple(plans)


def resolve_gdn_wire_heads(model_type, role, local_tp, local_pcp, peer_tp, peer_pcp, layerwise=False):
    """Enable only the validated Qwen4 blockwise producer-PCP to consumer layout."""
    if model_type not in ("qwen4_exp", "qwen4_exp_text") or local_pcp == peer_pcp:
        return 0
    if role not in ("kv_producer", "kv_consumer"):
        raise NotImplementedError("Cross-PCP GDN transfer requires explicit producer/consumer roles")
    producer_pcp = peer_pcp if role == "kv_consumer" else local_pcp
    consumer_pcp = local_pcp if role == "kv_consumer" else peer_pcp
    if layerwise or peer_tp != local_tp or consumer_pcp != 1 or producer_pcp <= 1:
        raise NotImplementedError("GDN head transfer requires equal TP, producer PCP>1, consumer PCP=1")
    return local_tp * producer_pcp
