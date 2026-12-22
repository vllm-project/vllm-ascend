# SPDX-License-Identifier: Apache-2.0
"""QSA backend and layer overrides for packed batch-invariant attention."""

from vllm_ascend.attention.batch_invariant import validate_attention_config
from vllm_ascend.models.qwen4_exp import lightning_indexer, qsa
from vllm_ascend.ops.batch_invariant.lightning_indexer import select_prefill


def _is_full_graph() -> bool:
    full_graph, _ = qsa._qsa_metadata_options.get()
    return full_graph


class PackedMetadataBuilder(qsa.AscendQSAMetadataBuilder):
    """Use per-query BF16 pages without building a request-wise Union plan."""

    # Multi-request prefill needs live CPU request boundaries. Preserve the
    # parent builder's stronger NEVER restriction for context parallelism.
    _cudagraph_support = qsa.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, *, for_capture=False, is_runtime_idle_dp=False
    ):
        common = common_attn_metadata
        if self.uses_quantized_cache():
            raise ValueError("QSA batch invariance requires BF16 cache pages")
        if getattr(common, "pcp_context", None) is not None:
            raise ValueError("QSA batch invariance does not support prefill context parallelism")
        if for_capture:
            # Capture has no live phase flags. The native builder skips the Union planner here.
            metadata = super().build(
                common_prefix_len, common, fast_build, for_capture=True, is_runtime_idle_dp=is_runtime_idle_dp
            )
        else:
            # Start from upstream metadata to avoid creating an unused Ascend Union plan.
            metadata = qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder.build(self, common_prefix_len, common, fast_build)
            metadata.pcp_full_graph = False
            metadata.qsa_idle_eager = is_runtime_idle_dp and not _is_full_graph()

        # Prefill, decode and replay must all reach the same per-query GBSA operator.
        metadata.qsa_request_plan = None
        metadata.qsa_graph_query_offsets = None
        metadata.qsa_request_cu_q = None
        metadata.qsa_qli_decode = False
        return metadata


class IndexMetadataBuilder(qsa.QSAIndexerMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if common_attn_metadata.max_query_len > 1 and common_attn_metadata.num_reqs > 1 and not _is_full_graph():
            offsets = common_attn_metadata.query_start_loc_cpu[: common_attn_metadata.num_reqs + 1]
            metadata.qsa_bi_prefill_offsets = offsets.tolist()
        return metadata


class BatchInvariantQSABackend(qsa.AscendQSABackend):
    @staticmethod
    def get_builder_cls():
        return PackedMetadataBuilder


class _RawKeyBackend(qsa.QSAIndexerBackend):
    # Raw keys retain the original metadata builder and page layout.
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class _RawKeyCache(qsa.QSARawKeyCache):
    def get_attn_backend(self):
        return _RawKeyBackend


class _LargePageIndexBackend(qsa.AscendQSACompressedKeyBackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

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
            return _SmallPageIndexBackend
        return backend


class _Indexer(qsa.AscendQSAIndexer):
    def _select(self, query, metadata, out, **kwargs):
        offsets = getattr(metadata, "qsa_bi_prefill_offsets", None)
        keys = self.compressed_key_cache.kv_cache
        if lightning_indexer._cache_quant_mode(keys):
            raise ValueError("QSA batch invariance requires unquantized indexer keys")
        if offsets is None:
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


class _SmallPageIndexBackend(_RawKeyBackend):
    """Reuse the per-request indexer schedule without opting into large pages."""

    @staticmethod
    def get_builder_cls():
        return IndexMetadataBuilder


class BatchInvariantQSAAttention(qsa.AscendQwen4ExpQSAAttention):
    """Validate the actual attention layout while constructing each layer."""

    def __init__(self, *, vllm_config, **kwargs):
        validate_attention_config(vllm_config, "QSA")
        if vllm_config.attention_config.hisparse_config is not None:
            raise ValueError("QSA batch invariance does not support HiSparse")
        if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("QSA batch invariance requires BF16 cache pages")
        super().__init__(vllm_config=vllm_config, **kwargs)
        if self.qsa_kv_format is not qsa.QSAKVCacheFormat.BF16:
            raise ValueError("QSA batch invariance requires BF16 cache pages")
        if self.indexer.qsa_indexer_format is not qsa.QSAIndexerFormat.BF16:
            raise ValueError("QSA batch invariance requires BF16 indexer keys")


def register_qsa_backends():
    """Register the same constructor bindings as native QSA, before layer creation."""
    qsa.upstream_indexer.QSARawKeyCache = _RawKeyCache
    qsa.upstream_indexer.QSACompressedKeyCache = _CompressedKeyCache
    qsa.upstream_qsa.QSAIndexer = _Indexer
    qsa.upstream_qsa.Qwen4ExpQSABackend = BatchInvariantQSABackend
    return BatchInvariantQSAAttention
