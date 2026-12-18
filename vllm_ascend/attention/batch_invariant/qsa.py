# SPDX-License-Identifier: Apache-2.0
"""QSA backend and layer overrides for packed batch-invariant attention."""

from types import MethodType

from vllm_ascend.models.qwen4_exp import lightning_indexer, qsa
from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
from vllm_ascend.ops.batch_invariant.lightning_indexer import select_prefill


class PackedMetadataBuilder(qsa.AscendQSAMetadataBuilder):
    """Use per-query BF16 pages without building a request-wise Union plan."""

    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, *, for_capture=False, is_runtime_idle_dp=False
    ):
        common = common_attn_metadata
        use_dcp, pcp_context, full_pcp_graph = qsa._qsa_cp_layout(self.vllm_config, common)
        if (
            for_capture
            or use_dcp
            or full_pcp_graph
            or self.uses_quantized_cache()
            or self.vllm_config.attention_config.hisparse_config is not None
        ):
            return super().build(
                common_prefix_len,
                common,
                fast_build,
                for_capture=for_capture,
                is_runtime_idle_dp=is_runtime_idle_dp,
            )

        # Start from vLLM metadata. Ascend's native builder would allocate
        # the Union plan before returning and packed rows never consume it.
        metadata = qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder.build(self, common_prefix_len, common, fast_build)
        metadata.pcp_full_graph = False
        metadata.qsa_request_plan = None
        replay = qsa._qsa_full_graph_replay.get()
        if pcp_context is not None:
            if pcp_context.local_token_indices is not None:
                slots = pcp_context.global_slot_mappings[common.pcp_cache_group_idx]
                metadata.slot_mapping = slots.narrow(0, 0, pcp_context.global_batch.num_tokens)
        elif replay:
            n = common.num_reqs
            starts = common.query_start_loc_cpu[: n + 1].tolist()
            if (
                n > 0
                and n == metadata.block_table.shape[0]
                and len(starts) == n + 1
                and starts[0] == 0
                and starts[-1] == metadata.num_actual_tokens
                and all(end >= start for start, end in zip(starts, starts[1:]))
            ):
                metadata.qsa_graph_query_offsets = common.query_start_loc

        metadata.qsa_idle_eager = is_runtime_idle_dp and not replay
        phases = common.is_prefilling
        if phases is None or phases.device.type != "cpu":
            raise ValueError("QSA phase dispatch requires scheduler CPU is_prefilling metadata")
        metadata.qsa_qli_decode = not any(phases.tolist())
        return metadata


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


def bind_qsa(layer):
    """Select the fixed-width dispatch only for the requested QSA instance."""
    if layer.qsa_kv_format is not qsa.QSAKVCacheFormat.BF16:
        raise ValueError("Qwen4 batch invariance requires BF16 QSA cache pages")
    layer.attn_backend = BatchInvariantQSABackend
    layer.impl._dispatch_qsa = MethodType(_dispatch_fixed_gbsa, layer.impl)
    # Large pages already have per-request offsets. Small pages negotiate
    # their backend after model construction.
    layer.indexer.compressed_key_cache.small_page_backend = _SmallPageIndexBackend
