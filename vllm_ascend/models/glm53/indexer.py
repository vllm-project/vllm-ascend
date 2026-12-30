# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 indexer backends. Cache ownership stays with the standard IndexerWrapper."""

from dataclasses import replace

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder
from vllm_ascend.models.glm53 import mx_cache, qli_prolog


class Glm53IndexerMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    """Reuse the base builder for slots, RoPE, PCP ordering and draft buffers."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if (
            self.kernel_block_size != 128
            or kv_cache_spec.scale_dtype != mx_cache.MX
            or kv_cache_spec.scale_dim != 4
            or self.use_sharded_dcp
        ):
            raise ValueError("Incompatible MX indexer cache metadata")
        # Never pass grouped MX scales to the native per-token C8 selector.
        self._qli_metadata_buffers = None
        self.mx_plans = mx_cache.MXPlans(vllm_config, self._max_num_reqs)

    def _build(self, common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs):
        meta = super()._build(common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs)
        if common_attn_metadata.num_reqs:
            meta.topk_selector = self.mx_plans.build(buffer_key, common_attn_metadata, meta)
        return meta


class Glm53MXIndexerBackend(AscendSFAIndexerBackend):
    """Own the MX format for the entire lifetime of this indexer, including K-only steps."""

    prolog: qli_prolog.Adapter | None = None

    def __init__(self, vllm_indexer, qk_rope_head_dim):
        super().__init__(vllm_indexer, qk_rope_head_dim)
        # GLM MTP keeps the target's interleaved index RoPE after the upstream
        # loader remaps its model type to DeepSeek MTP.
        self.is_rope_neox_style = False

    @staticmethod
    def get_builder_cls():
        return Glm53IndexerMetadataBuilder

    def process_weights_after_loading(self):
        super().process_weights_after_loading()
        self.prolog = qli_prolog.prepare(self, get_current_vllm_config())
        if self.prolog is None:
            raise RuntimeError("Cannot initialize QLIProlog for the shared MX indexer cache")

    def forward(self, hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk=True):
        selector = indexer_metadata.topk_selector
        if compute_topk and indexer_metadata.num_actual_tokens and not isinstance(selector, mx_cache.MXPlan):
            raise RuntimeError("MX indexer selection requires the matching FlashInfer plan")
        projected = None
        if self.prolog is not None and compute_topk:
            projected = self.prolog.run(self, hidden_states, q_c, k_hidden_states, indexer_metadata)
        if projected is None:
            # K-only layers, ranks with no queries and split projections still
            # use MX quantization, MX writes and the same step-local selector.
            return super().forward(hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk)

        query, scale, key, key_scale, weights = projected
        gathered = self._gather_cache_inputs(key, key_scale, indexer_metadata)
        key, key_scale, slots = gathered() if callable(gathered) else gathered
        self.write_cache(key, key_scale, slots, indexer_metadata.cache_scatter_indices)
        return selector(query, weights, self, indexer_metadata, scale)

    def _build_cache_spec(self, source, vllm_config):
        spec = super()._build_cache_spec(source, vllm_config)
        if (
            not HAS_TRITON
            or not spec.cache_sparse_li_c8
            or spec.cache_sparse_li_c4
            or spec.dtype != mx_cache.FP8
            or (self.n_head, self.head_dim, self.topk_tokens) != (32, 128, 2048)
        ):
            raise ValueError("GLM-5.3 MX cache requires the FP8 PA128 indexer and Triton")
        self.c8_k_scale_cache_dtype = mx_cache.MX
        return replace(spec, scale_dim=4, scale_dtype=mx_cache.MX)

    def _quantize_transformed_li_tensor(self, x, *, defer_scale_cast=False):
        codes, scales = torch_npu.npu_dynamic_mx_quant(x.view(-1, self.head_dim), dst_type=mx_cache.FP8)
        return codes, scales.view(mx_cache.MX).view(*x.shape[:-1], 2, 2)

    def _gather_cache_inputs(self, k_li, k_li_scale, indexer_metadata):
        if k_li.dtype != mx_cache.FP8 or k_li_scale is None or k_li_scale.dtype != mx_cache.MX:
            raise RuntimeError("Cannot write native indexer scales to MX pages")
        # HCCL and replicated-prefix concatenation need raw bytes. Both K-only
        # and fused projections must present the same trailing shape to PCP.
        return super()._gather_cache_inputs(
            k_li.view(torch.uint8), k_li_scale.view(torch.uint8).view(-1, 4), indexer_metadata
        )

    def write_cache(self, k_li, k_li_scale, slot_mapping, cache_scatter_indices=None):
        mx_cache.store_mx(self.k_cache.kv_cache, k_li.view(mx_cache.FP8), k_li_scale.view(mx_cache.MX), slot_mapping)
