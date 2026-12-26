# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV inference limits and vector quantization constants."""

from collections.abc import Sequence

NOVA_KV_CACHE_DTYPE = "nova_kv_2bit"

HEAD_DIM = 256
GROUP_SIZE = 4
NUM_GROUPS = HEAD_DIM // GROUP_SIZE
CODEBOOK_SIZE = 256
SCALE_LANES = 2
SCALE_FLOOR = 1e-8

DECODE_QUERY_TILE = 16
PREFILL_TILE_TOKENS = 8192


def is_nova_kv(vllm_config) -> bool:
    return getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None) == NOVA_KV_CACHE_DTYPE


def attention_layer_types(text) -> Sequence[str]:
    """Resolve the same layer order for hybrid cache planning and codebook loading."""
    types = getattr(text, "layer_types", None)
    if types is not None:
        return types
    interval = getattr(text, "full_attention_interval", 4)
    if not isinstance(interval, int) or interval < 1:
        raise ValueError("Invalid NOVA-KV full_attention_interval")
    return tuple(
        "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(text.num_hidden_layers)
    )
