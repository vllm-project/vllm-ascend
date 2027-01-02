# SPDX-License-Identifier: Apache-2.0
"""QSA backend and layer overrides for packed batch-invariant attention."""

from copy import copy

from vllm_ascend.attention.batch_invariant import validate_attention_config
from vllm_ascend.batch_invariant import use_batch_invariant_impl
from vllm_ascend.models.qwen4_exp import qsa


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
        if common_attn_metadata.max_query_len > 1 and not _is_full_graph():
            metadata.qsa_bi_prefill_max_len = common_attn_metadata.max_seq_len
            if common_attn_metadata.num_reqs == 1:
                return metadata
            offsets = common_attn_metadata.query_start_loc_cpu[: common_attn_metadata.num_reqs + 1]
            metadata.qsa_bi_prefill_offsets = offsets.tolist()
        return metadata


class BatchInvariantQSABackend(qsa.AscendQSABackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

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


class _SmallPageIndexBackend(_RawKeyBackend):
    """Reuse the per-request indexer schedule without opting into large pages."""

    @staticmethod
    def get_builder_cls():
        return IndexMetadataBuilder


@use_batch_invariant_impl(
    "vllm.models.qwen4_exp.amd.model",
    "Qwen4ExpQSAAttention",
    expected="vllm_ascend.models.qwen4_exp.qsa:AscendQwen4ExpQSAAttention",
)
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
        self.attn_backend = BatchInvariantQSABackend
        _bind_cache_backends(self.indexer, vllm_config)


def _bind_cache_backends(indexer, vllm_config):
    """Install cache owners before planning, without changing upstream classes."""
    raw = indexer.raw_key_cache
    compressed = indexer.compressed_key_cache
    context = vllm_config.compilation_config.static_forward_context
    if context.get(raw.prefix) is not raw or context.get(compressed.prefix) is not compressed:
        raise ValueError("QSA batch invariance requires the original cache owners")

    # Upstream creates the cache descriptors inside its indexer constructor.
    # Stage both in an isolated context, so a failed constructor leaves the
    # real context and the indexer pointing at the same original owners.
    local = copy(vllm_config)
    local.compilation_config = copy(vllm_config.compilation_config)
    local.compilation_config.static_forward_context = {}
    new_raw = _RawKeyCache(
        vllm_config=local,
        head_size=raw.key_head_size,
        dtype=raw.dtype,
        cache_rope_positions=raw.cache_rope_positions,
        cache_config=raw.cache_config,
        prefix=raw.prefix,
        compress_ratio=raw.compress_ratio,
    )
    new_compressed = _CompressedKeyCache(
        vllm_config=local,
        head_size=compressed.head_size,
        dtype=compressed.dtype,
        cache_config=compressed.cache_config,
        prefix=compressed.prefix,
        compress_ratio=compressed.compress_ratio,
    )
    indexer.raw_key_cache = new_raw
    indexer.compressed_key_cache = new_compressed
    context.update({raw.prefix: new_raw, compressed.prefix: new_compressed})


@use_batch_invariant_impl(
    "vllm_ascend.models.qwen4_exp.input_adapter:Qwen4ExpPreparedInputAdapter", "_prepare_gbsa", factory=True
)
def make_prepare_gbsa(original):
    """The packed operator builds its own schedule. Other layers still need the native one."""

    def prepare(self, layer, main, raw, *, full_graph, kv_format=None, prepared_this_step):
        if isinstance(layer, BatchInvariantQSAAttention):
            main.qsa_gbsa_metadata = None
            return
        return original(
            self, layer, main, raw, full_graph=full_graph, kv_format=kv_format, prepared_this_step=prepared_this_step
        )

    return prepare
