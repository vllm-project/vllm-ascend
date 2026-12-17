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
            if vllm_config is not None:
                # Keep Triton loading scoped to the worker's ratio-2 owner.
                from vllm_ascend.ops.triton.compressor.compressor_triton import _C2_POOL_KERNEL

                # Registration only records keys inside the runner's active
                # model-construction window; the worker owns compile timing.
                _C2_POOL_KERNEL.register_warmup(head_dim=self.width)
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
            max_query_len=min(metadata.max_query_len, kv.shape[0]),
            num_cores=self._ring_num_cores,
            prev_rows=prev_rows,
            prev_row_indices=prev_row_indices,
            norm_w=self.norm.weight if normalize else None,
            norm_b=self.norm.bias if normalize and getattr(self.norm, "bias_loaded", False) else None,
            rms_eps=self.norm.variance_epsilon if normalize else 1e-20,
        )
        # Normalization, when requested, is already performed by the pool kernel.
        return pooled

    def forward(self, x):
        """Project an uncompressed source; ratio-2 uses ``pool_projected``."""
        return self.norm(self.wkv(x))
