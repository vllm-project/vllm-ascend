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


class DeepseekV41Compressor(nn.Module):
    def __init__(self, config, ratio, vllm_config=None, prefix="compressor"):
        super().__init__()
        self.ratio = ratio
        self.use_packed_c2 = False
        self.c2_projection_rows: tuple[int, ...] = ()
        self.register_buffer("c2_projection_weight", None, persistent=False)
        if vllm_config is not None and ratio == 2 and config.head_dim == 512 and config.hidden_size == 5120:
            from vllm_ascend.ascend_config import get_ascend_config

            self.use_packed_c2 = uses_a5_packed_cache() and get_ascend_config().enable_deepgemm_c2_projection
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
        if self.use_packed_c2 and self._ring_num_cores == 32:
            from vllm_ascend.models.deepseek_v41.input_projections import warmup_c2_projection

            self.c2_projection_rows = warmup_c2_projection(device, max_tokens)
            if self.c2_projection_rows:
                self.refresh_c2_projection_weight()

    def refresh_c2_projection_weight(self):
        if not self.c2_projection_rows:
            return
        with torch.no_grad():
            if self.c2_projection_weight is None:
                self.c2_projection_weight = self.wkv.weight.new_empty(
                    (2 * self.width, self.wkv.in_features), dtype=torch.bfloat16
                )
            self.c2_projection_weight[: self.width].copy_(self.wgate.weight)
            self.c2_projection_weight[self.width :].copy_(self.wkv.weight)

    def project_c2(self, hidden_states, *, before_matmul):
        if hidden_states.dtype == torch.bfloat16 and hidden_states.shape[0] in self.c2_projection_rows:
            from vllm_ascend.models.deepseek_v41.input_projections import c2_project

            before_matmul()
            score, kv = c2_project(hidden_states, self.c2_projection_weight).split(self.width, dim=-1)
            return kv, score

        hidden_states_fp32 = hidden_states.float()
        # Finish the input cast before staging the independent indexer projection.
        before_matmul()
        return self.wkv(hidden_states_fp32), self.wgate(hidden_states_fp32)

    def pool_projected(self, kv, scores, metadata, *, prev_rows, prev_row_indices):
        from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected

        ring_state = cast(torch.Tensor, self.state_cache.kv_cache)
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
        )
        return self.norm(pooled)

    def forward(self, x):
        """Project an uncompressed source; ratio-2 uses ``pool_projected``."""
        return self.norm(self.wkv(x))
