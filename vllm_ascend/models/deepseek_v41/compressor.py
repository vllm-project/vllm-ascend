# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 C2 ring compressor, ratio-1 path, and fused RMS normalization."""

from typing import cast

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.v1.kv_cache_interface import CircularBufferSpec

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS, uses_a5_packed_cache


class DeepseekV41Compressor(nn.Module):
    def __init__(self, config, ratio, vllm_config=None, prefix="compressor"):
        super().__init__()
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.device.device_config import is_950

        self.use_mega_compressor = vllm_config is not None and get_ascend_config().enable_flashinfer_mega_compressor
        self.mega_compressor = None
        self.use_packed_c2 = (
            vllm_config is not None
            and ratio == 2
            and config.head_dim == 512
            and config.hidden_size == 5120
            and (get_ascend_config().enable_deepgemm_c2_projection or self.use_mega_compressor)
            and is_950()
        )
        self.register_buffer("decode_weight", None, persistent=False)
        self.register_buffer("decode_norm_weight", None, persistent=False)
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
        if self.use_packed_c2 and self._ring_num_cores == 32:
            self.refresh_packed_c2()
            if self.use_mega_compressor and max_tokens >= 256:
                from vllm_ascend.models.deepseek_v41.pr23_compressor import PreparedSP

                x = self.decode_weight.new_zeros((256, self.wkv.in_features))
                ring = torch.zeros(5, 64, device=device, dtype=torch.int32)
                state = torch.zeros(65, STATE_RING_ROWS, 2 * self.width, dtype=torch.float32, device=device)
                self.mega_compressor = PreparedSP(x, state, ring)
                self.run_mega_compressor(x, state, ring)

    def refresh_packed_c2(self):
        with torch.no_grad():
            if self.decode_weight is None:
                self.decode_weight = self.wgate.weight.new_empty(
                    (2 * self.width, self.wkv.in_features), dtype=torch.bfloat16
                )
            self.decode_weight[: self.width].copy_(self.wgate.weight)
            self.decode_weight[self.width :].copy_(self.wkv.weight)
            if self.use_mega_compressor:
                if self.decode_norm_weight is None:
                    self.decode_norm_weight = torch.empty_like(self.norm.weight, dtype=torch.float32)
                self.decode_norm_weight.copy_(self.norm.weight)

    def run_mega_compressor(self, x, state, ring):
        score_weight, kv_weight = self.decode_weight.split(self.width)
        return self.mega_compressor.run(
            x, kv_weight, score_weight, state, self.decode_norm_weight, ring, self.norm.variance_epsilon
        )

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
