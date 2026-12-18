# SPDX-License-Identifier: Apache-2.0
"""Qwen4 model eligibility, attention metadata and per-instance operator selection."""

from functools import partial

import torch

from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
from vllm_ascend.ops.batch_invariant.lightning_indexer import index_prefill_requests

from . import qsa
from .gbsa import qsa_gbsa_attention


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
            metadata.qsa_prefill_indexer = partial(index_prefill_requests, offsets.tolist())
        return metadata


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


def install(model, config):
    if not supports_batch_invariance(config):
        return

    from vllm_ascend.ops.batch_invariant.gdn import recurrent_prefill_op

    # Some vLLM versions patch the upstream GDN class in place. Use the
    # decoder's actual attention owner rather than testing its subclass.
    for block in model.layers[model.start_layer : model.end_layer]:
        if hasattr(block, "linear_attn"):
            layer = block.linear_attn
            if getattr(layer, "_ascend_internal_checkpoint_enabled", False):
                raise ValueError("Qwen4 batch invariance requires gdn_internal_prefill_checkpoints=False")
            layer.gdn_prefill_op = recurrent_prefill_op
    for layer in model.modules():
        if isinstance(layer, qsa.AscendQwen4ExpQSAAttention):
            if layer.qsa_kv_format is not qsa.QSAKVCacheFormat.BF16:
                raise ValueError("Qwen4 batch invariance requires BF16 QSA cache pages")
            layer.attn_backend = BatchInvariantQSABackend
            layer.impl.gbsa_op = partial(qsa_gbsa_attention, packed_op=partial(batch_invariant_gbsa, fixed_width=True))
            # Cache geometry is negotiated after the model is constructed.
            # The large-page backend already builds isolated request offsets.
            layer.indexer.compressed_key_cache.small_page_backend = _SmallPageIndexBackend
