# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 C2 ring compressor, ratio-1 path, and fused RMS normalization."""

from typing import cast

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
)
from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS, uses_a5_packed_cache
from vllm_ascend.ops.triton.dsv41_long_kv_store import LongKVStore, normalize_and_store_c1


class DeepseekV41Compressor(nn.Module):
    def __init__(self, config, ratio, vllm_config=None, prefix="compressor"):
        super().__init__()
        self.ratio = ratio
        self.width = config.head_dim
        dim = config.hidden_size
        self.wkv = nn.Linear(dim, self.width, bias=False, dtype=torch.float32 if ratio == 2 else torch.bfloat16)
        self.norm = RMSNorm(self.width, eps=config.rms_norm_eps, dtype=torch.bfloat16)
        if ratio == 2:
            self.wgate = nn.Linear(dim, self.width, bias=False, dtype=torch.float32)
            # Allocate persistent output before memory profiling, so its footprint
            # is included in the cache budget rather than added after allocation.
            if vllm_config is not None:
                capacity = getattr(vllm_config.scheduler_config, "max_num_batched_tokens", 4096)
                self.register_buffer(
                    "_ring_pooled",
                    torch.empty(capacity, self.width, dtype=torch.bfloat16, device=self.wkv.weight.device),
                    persistent=False,
                )
            # Standalone unfused-reference tests may supply pages explicitly.
            if vllm_config is not None:
                state_spec = AscendCircularBufferSpec if uses_a5_packed_cache() else CircularBufferSpec
                self.state_cache = DeepseekV41CacheLayer(
                    vllm_config,
                    f"{prefix}.state_cache",
                    state_spec(
                        block_size=STATE_RING_ROWS,
                        num_kv_heads=1,
                        head_size=2 * self.width,
                        dtype=torch.float32,
                        head_size_v=0,
                    ),
                )

    def prepare_ring_compressor(self, max_tokens, device):
        """Resolve ring-compressor hardware before capture."""
        from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num

        self._ring_num_cores = _cube_core_num()

    def pool_projected(
        self, kv, scores, metadata, *, prev_rows, prev_row_indices, cache_store: LongKVStore | None = None
    ):
        from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected

        ring_state = cast(torch.Tensor, self.state_cache.kv_cache)
        store_kwargs = {} if cache_store is None else {"cache_store": cache_store}
        pooled = compressor_from_projected(
            kv,
            scores,
            ring_state.squeeze(-2),
            metadata.c2_ring_metadata,
            self._ring_pooled[: kv.shape[0]],
            # Metadata keeps the graph descriptor bound. A C2 launch cannot
            # consume more rows than its physical projection carrier.
            max_query_len=min(metadata.max_query_len, kv.shape[0]),
            num_cores=self._ring_num_cores,
            prev_rows=prev_rows,
            prev_row_indices=prev_row_indices,
            **store_kwargs,
        )
        return self.norm(pooled) if cache_store is None else pooled

    def forward(self, x, *, cache_store: LongKVStore | None = None):
        """Project an uncompressed source; ratio-2 uses ``pool_projected``."""
        projected = self.wkv(x)
        if cache_store is not None:
            return normalize_and_store_c1(projected, cache_store)
        return self.norm(projected)
