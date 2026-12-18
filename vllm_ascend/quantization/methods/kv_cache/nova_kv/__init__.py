# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV inference limits and vector quantization constants."""

from copy import copy

NOVA_KV_CACHE_DTYPE = "nova_kv_2bit"

HEAD_DIM = 256
GROUP_SIZE = 4
NUM_GROUPS = HEAD_DIM // GROUP_SIZE
CODEBOOK_SIZE = 256
SCALE_FLOOR = 1e-8

DECODE_QUERY_TILE = 16
PREFILL_TILE_TOKENS = 8192


def is_nova_kv(vllm_config) -> bool:
    return getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None) == NOVA_KV_CACHE_DTYPE


def configure_nova_kv_draft(target, draft) -> None:
    """Keep MTP on the native BF16 backend without altering the shared target cache config."""
    if is_nova_kv(target):
        draft.cache_config = copy(draft.cache_config)
        draft.cache_config.cache_dtype = "bfloat16"
