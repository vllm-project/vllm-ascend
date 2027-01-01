# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 indexer backends. Cache ownership stays with the standard IndexerWrapper."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.attention.indexer import (
    AscendHiSparseIndexerBackend,
    AscendHiSparseIndexerMetadataBuilder,
    AscendSFAIndexerBackend,
    AscendSFAIndexerMetadataBuilder,
)
from vllm_ascend.attention.utils import apply_prefill_as_decode_mask
from vllm_ascend.models.glm5 import env_enabled, mx_cache, qli_prolog


class Glm53IndexerMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    """Reuse the base builder for slots, RoPE, PCP ordering and draft buffers."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if (
            self.kernel_block_size != 128
            or kv_cache_spec.dtype != mx_cache.FP8
            or kv_cache_spec.scale_dtype != mx_cache.MX
            or kv_cache_spec.scale_dim != 4
        ):
            raise ValueError("Incompatible MX indexer cache metadata")
        # Never pass grouped MX scales to the native per-token C8 selector.
        self._qli_metadata_buffers = None
        self.mx_plans = mx_cache.MXPlans(vllm_config, self._max_num_reqs)
        self.eager_pcp = not self.mx_plans.decode and vllm_config.parallel_config.prefill_context_parallel_size == 8
        self.short_kv = self.eager_pcp and mx_cache.supports_max_kv_len(self.mx_plans.qli)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs):
        # A rank can have only prefill rows while a peer owns the decode rows.
        # Only the live target builder has a global batch safe to specialize.
        pcp_prefill = False
        if self.eager_pcp and common_attn_metadata.pcp_partitioned:
            batch = getattr(common_attn_metadata.pcp_context, "global_batch", None)
            if batch is not None and batch.num_reqs:
                flags = apply_prefill_as_decode_mask(
                    batch.is_prefilling_np, getattr(batch, "prefill_runs_as_decode_np", None)
                )
                pcp_prefill = bool(flags[: batch.num_reqs].all())
        return super().build(common_prefix_len, common_attn_metadata, fast_build, pcp_prefill=pcp_prefill, **kwargs)

    def _build(self, common_attn_metadata, buffer_key, use_cached_rope, copy_rope, *, pcp_prefill=False, **kwargs):
        meta = super()._build(common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs)
        if common_attn_metadata.num_reqs:
            meta.topk_selector = self.mx_plans.build(
                buffer_key,
                common_attn_metadata,
                meta,
                pcp_prefill=pcp_prefill and not meta.num_decode_tokens,
                short_kv=self.short_kv,
            )
        return meta


@dataclass
class PCPOverlap:
    """One SFA invocation. Never attach communication handles to shared step metadata."""

    indexer: AscendSFAIndexerBackend
    pending: tuple[torch.Tensor, torch.distributed.Work | None, Callable[[], None]] | None = None

    def wait(self) -> Callable[[], None] | None:
        # Consume exactly once, including when the collective itself fails.
        if self.pending is None:
            return None
        # Retain the packed send buffer through the wait.
        _packed, work, scatter = self.pending
        self.pending = None
        if work is not None:
            work.wait()
        return scatter


pcp_overlap: ContextVar[PCPOverlap | None] = ContextVar("glm53_pcp_overlap", default=None)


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
        self.prolog = qli_prolog.prepare(self) if env_enabled("GLM53_FI_QLI_PROLOG") else None

    def can_overlap_pcp(self, metadata, rows: int) -> bool:
        plan = metadata.topk_selector
        return (
            self.prolog is not None
            and isinstance(plan, mx_cache.MXPlan)
            and plan.pcp_prefill
            and 0 < metadata.num_actual_tokens <= rows <= qli_prolog.MAX_ROWS
            and metadata.slot_mapping.shape[0] == self.pcp_size * rows
            and metadata.kv_gather_block_ids is None
        )

    def forward(self, hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk=True):
        selector = indexer_metadata.topk_selector
        has_plan = isinstance(selector, mx_cache.MXPlan)
        if compute_topk and indexer_metadata.num_actual_tokens and not has_plan:
            raise RuntimeError("MX indexer selection requires a matching MX plan")
        projected = None
        if self.prolog is not None and compute_topk:
            projected = self.prolog.run(self, hidden_states, q_c, k_hidden_states, indexer_metadata)
        overlap = pcp_overlap.get() if has_plan and selector.pcp_prefill else None
        scatter = overlap.wait() if overlap is not None and overlap.indexer is self else None
        if projected is None:
            if scatter is not None:
                scatter()
            # K-only layers, ranks with no queries and split projections still
            # use MX quantization, MX writes and the same step-local selector.
            return super().forward(hidden_states, q_c, k_hidden_states, indexer_metadata, compute_topk)

        query, scale, key, key_scale, weights = projected
        gathered = self._gather_cache_inputs(key, key_scale, indexer_metadata)
        try:
            if scatter is not None:
                scatter()
        finally:
            # The async gather owns both send buffers, even if the main write fails.
            key, key_scale, slots = gathered() if callable(gathered) else gathered
        if scatter is not None and callable(gathered):
            logger.info_once("GLM-5.3 PCP8 overlapped main KV with QLIProlog and index KV with main scatter.")
        self.write_cache(key, key_scale, slots, indexer_metadata.cache_scatter_indices)
        return selector(query, weights, self, indexer_metadata, scale)

    def _build_cache_spec(self, source, vllm_config):
        spec = super()._build_cache_spec(source, vllm_config)
        if (
            not spec.cache_sparse_li_c8
            or spec.cache_sparse_li_c4
            or spec.dtype != mx_cache.FP8
            or (self.n_head, self.head_dim, self.qk_rope_head_dim, self.q_lora_rank, self.topk_tokens)
            != (32, 128, 64, 2048, 2048)
        ):
            raise ValueError(
                "GLM-5.3 MX cache requires an FP8 indexer with 32 heads of width 128, RoPE 64, Q rank and top-k 2048"
            )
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


class Glm53HiSparseIndexerMetadataBuilder(Glm53IndexerMetadataBuilder, AscendHiSparseIndexerMetadataBuilder):
    """Run HiSparse's slot and page remap before the MX plan snapshots the table."""


class Glm53HiSparseMXIndexerBackend(Glm53MXIndexerBackend, AscendHiSparseIndexerBackend):
    """Use MX writes on the HiSparse slab. Top-k stays in logical token coordinates."""

    @staticmethod
    def get_builder_cls():
        return Glm53HiSparseIndexerMetadataBuilder
