# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional FP8 pool retrieval for replicated decode."""

from collections.abc import Callable

import torch
from vllm import envs
from vllm.config import VllmConfig

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available

from .pool_cache_layout import HEAD_DIM, NUM_HEADS, POOL_SIZE, TOKEN_TOPK


def build_pool_selector(
    config: VllmConfig,
    cache,
    heads: int,
    dim: int,
    pool: int,
    topk: int,
    output: torch.Tensor | None,
) -> Callable[..., bool] | None:
    """Register retrieval for eligible workers. Warmup runs after KV binding."""
    if (
        (heads, dim, pool, topk) != (NUM_HEADS, HEAD_DIM, POOL_SIZE, TOKEN_TOPK)
        or getattr(cache, "dtype", None) != torch.float8_e4m3fn
        or output is None
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.parallel_config.decode_context_parallel_size != 1
        or envs.VLLM_BATCH_INVARIANT
        or not config.kernel_config.enable_jit_warmup
        or not is_ascend_tilelang_available()
    ):
        return None

    transfer = config.kv_transfer_config
    if transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer:
        return None

    from .pool_key_indexer import pool_key_kernel, select_pools

    pool_key_kernel(output.device).register_warmup(cache, output.shape[1], config.model_config.max_model_len)
    return select_pools
