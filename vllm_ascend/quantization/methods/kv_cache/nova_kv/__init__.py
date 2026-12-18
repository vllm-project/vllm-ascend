# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV inference limits and vector quantization constants."""

from vllm_ascend.quantization.quant_type import NOVA_KV_CACHE_DTYPE

HEAD_DIM = 256
GROUP_SIZE = 4
NUM_GROUPS = HEAD_DIM // GROUP_SIZE
CODEBOOK_SIZE = 256
SCALE_FLOOR = 1e-8

MAX_DECODE_REQUESTS = 32
MAX_CONTEXT_TOKENS = 262144
DECODE_QUERY_TILE = 16
MAX_PREFILL_TOKENS = 8192


def is_nova_kv(vllm_config) -> bool:
    return getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None) == NOVA_KV_CACHE_DTYPE
