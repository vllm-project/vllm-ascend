# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 C2 ring compressor, ratio-1 path, and fused RMS normalization."""

from typing import cast

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer, DeepseekV41StateBackend
from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS, uses_a5_packed_cache


class DeepseekV41Compressor(nn.Module):
    c2_projection_weight: torch.Tensor | None

    def __init__(self, config, ratio, vllm_config=None, prefix="compressor"):
        super().__init__()
        self.ratio = ratio
        self.width = config.head_dim
        self.register_buffer("c2_projection_weight", None, persistent=False)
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
                state_manager = AscendCircularBufferManager if uses_a5_packed_cache() else CircularBufferManager
                self.state_cache = DeepseekV41CacheLayer(
                    vllm_config,
                    f"{prefix}.state_cache",
                    state_manager.layer_config(
                        AttentionSpec(
                            block_size=STATE_RING_ROWS,
                            num_kv_heads=1,
                            head_size=2 * self.width,
                            dtype=torch.float32,
                            head_size_v=0,
                            dcp_sharded=False,
                        )
                    ),
                    DeepseekV41StateBackend,
                )

    def prepare_ring_compressor(self, max_tokens, device):
        """Resolve ring-compressor hardware before capture."""
        from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num

        self._ring_num_cores = _cube_core_num()

    def refresh_c2_projection_weight(self):
        with torch.no_grad():
            weight = self.c2_projection_weight
            if weight is None:
                weight = self.wkv.weight.new_empty((2 * self.width, self.wkv.in_features), dtype=torch.bfloat16)
                self.c2_projection_weight = weight
            weight[: self.width].copy_(self.wgate.weight)
            weight[self.width :].copy_(self.wkv.weight)

    def project_c2(self, hidden_states):
        from vllm_ascend.models.deepseek_v41.input_projections import c2_project

        weight = self.c2_projection_weight
        assert weight is not None
        score, kv = c2_project(hidden_states, weight).split(self.width, dim=-1)
        return kv, score

    def pool_projected(self, kv, scores, metadata, *, prev_rows, prev_row_indices, normalize=True):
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
        return self.norm(pooled) if normalize else pooled

    def forward(self, x):
        """Project an uncompressed source; ratio-2 uses ``pool_projected``."""
        return self.norm(self.wkv(x))
