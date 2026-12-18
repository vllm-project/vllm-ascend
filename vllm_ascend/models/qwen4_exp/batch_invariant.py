# SPDX-License-Identifier: Apache-2.0
"""Qwen4 model eligibility, attention metadata and per-instance operator selection."""

from types import MethodType

import torch

from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
from vllm_ascend.ops.batch_invariant.lightning_indexer import select_prefill

from . import lightning_indexer, qsa


class PackedMetadataBuilder(qsa.AscendQSAMetadataBuilder):
    """Packed BF16 rows bypass the request-wise Union planner."""

    per_query_pages = True


class IndexMetadataBuilder(qsa.QSAIndexerMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if (
            common_attn_metadata.max_query_len > 1
            and common_attn_metadata.num_reqs > 1
            and not qsa._qsa_full_graph_replay.get()
        ):
            offsets = common_attn_metadata.query_start_loc_cpu[: common_attn_metadata.num_reqs + 1]
            metadata.qsa_bi_prefill_offsets = offsets.tolist()
        return metadata


class _PackedBackend(qsa.AscendQSABackend):
    @staticmethod
    def get_builder_cls():
        return PackedMetadataBuilder


class _LargePageIndexBackend(qsa.AscendQSACompressedKeyBackend):
    @staticmethod
    def get_builder_cls():
        return IndexMetadataBuilder


class _CompressedKeyCache(qsa.AscendQSACompressedKeyCache):
    def get_attn_backend(self):
        # Preserve the native transfer and page negotiation before selecting a builder.
        backend = super().get_attn_backend()
        if backend is qsa.AscendQSACompressedKeyBackend:
            return _LargePageIndexBackend
        if backend is qsa.QSAIndexerBackend:
            return getattr(self, "small_page_backend", backend)
        return backend


class _Indexer(qsa.AscendQSAIndexer):
    def _select(self, query, metadata, out, **kwargs):
        offsets = getattr(metadata, "qsa_bi_prefill_offsets", None)
        keys = self.compressed_key_cache.kv_cache
        if offsets is None or lightning_indexer._cache_quant_mode(keys):
            return super()._select(query, metadata, out, **kwargs)
        return select_prefill(
            offsets,
            lightning_indexer,
            query,
            keys,
            metadata,
            self.token_topk,
            self.compress_ratio,
            out,
            indexer_format=getattr(self, "qsa_indexer_format", None),
            **kwargs,
        )


def register_qsa_backends():
    """Use the same upstream constructor bindings as the native Ascend model."""
    qsa.upstream_indexer.QSACompressedKeyCache = _CompressedKeyCache
    qsa.upstream_qsa.QSAIndexer = _Indexer
    qsa.upstream_qsa.Qwen4ExpQSABackend = _PackedBackend


class _MetadataBuilder(PackedMetadataBuilder):
    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, *, for_capture=False, is_runtime_idle_dp=False
    ):
        # Keep the shared BI page mapping and request isolation. Replayed
        # decode tokens must use the same query layout as prompt tokens.
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build,
            for_capture=for_capture,
            is_runtime_idle_dp=is_runtime_idle_dp,
        )
        metadata.qsa_graph_query_offsets = None
        metadata.qsa_request_cu_q = None
        metadata.qsa_qli_decode = False
        return metadata


class BatchInvariantQSABackend(qsa.AscendQSABackend):
    @staticmethod
    def get_builder_cls():
        return _MetadataBuilder


def supports_batch_invariance(config) -> bool:
    """Keep QSA and GDN on the same scheduling-independent path."""
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        return False
    model = config.model_config
    return (
        model.hf_text_config.num_hidden_layers == 40
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
        and config.speculative_config is None
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and config.attention_config.hisparse_config is None
    )


class _SmallPageIndexBackend(qsa.QSAIndexerBackend):
    """Reuse the per-request indexer schedule without opting into large pages."""

    @staticmethod
    def get_builder_cls():
        return IndexMetadataBuilder


def _dispatch_fixed_gbsa(
    impl,
    layer,
    query,
    kv_cache,
    attn_metadata,
    output,
    token_to_req,
    logical_positions,
    seq_lens,
    current_kv=None,
    dcp_topk=None,
):
    """The fixed-width adapter only receives ordinary BF16 cache pages."""
    rows = attn_metadata.num_actual_tokens
    if output.shape[0] > rows:
        output[rows:].zero_()
    if not rows:
        return output
    return batch_invariant_gbsa(
        query[:rows],
        qsa.canonicalize_singleton_dim_strides(kv_cache[0]),
        qsa.canonicalize_singleton_dim_strides(kv_cache[1]),
        qsa._compact_qsa_indices(layer, rows),
        attn_metadata.block_table,
        token_to_req[:rows],
        logical_positions[:rows],
        seq_lens,
        output[:rows],
        fixed_width=True,
    )


def install(model, config):
    if not supports_batch_invariance(config):
        return

    from vllm_ascend.ops.batch_invariant.gdn import prefill_core

    # Some vLLM versions patch the upstream GDN class in place. Use the
    # decoder's actual attention owner rather than testing its subclass.
    for block in model.layers[model.start_layer : model.end_layer]:
        if hasattr(block, "linear_attn"):
            layer = block.linear_attn
            if getattr(layer, "_ascend_internal_checkpoint_enabled", False):
                raise ValueError("Qwen4 batch invariance requires gdn_internal_prefill_checkpoints=False")
            layer._forward_core = MethodType(prefill_core, layer)
    for layer in model.modules():
        if isinstance(layer, qsa.AscendQwen4ExpQSAAttention):
            if layer.qsa_kv_format is not qsa.QSAKVCacheFormat.BF16:
                raise ValueError("Qwen4 batch invariance requires BF16 QSA cache pages")
            layer.attn_backend = BatchInvariantQSABackend
            layer.impl._dispatch_qsa = MethodType(_dispatch_fixed_gbsa, layer.impl)
            # Cache geometry is negotiated after the model is constructed.
            # The large-page backend already builds isolated request offsets.
            layer.indexer.compressed_key_cache.small_page_backend = _SmallPageIndexBackend
