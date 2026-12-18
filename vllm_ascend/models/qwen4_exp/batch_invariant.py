# SPDX-License-Identifier: Apache-2.0
"""Qwen4 model eligibility, attention metadata and per-instance operator selection."""

from functools import cache, partial
from types import MethodType

import torch

from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa

from . import qsa
from .gbsa import qsa_gbsa_attention


class _MetadataBuilder(qsa.AscendQSAMetadataBuilder):
    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, *, for_capture=False, is_runtime_idle_dp=False
    ):
        # Use the standard page mapping but skip the request-wise Union plan.
        # Replayed decode tokens and prompt tokens both use one logical GBSA row.
        metadata = qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder.build(
            self, common_prefix_len, common_attn_metadata, fast_build
        )
        metadata.pcp_full_graph = False
        metadata.qsa_request_plan = None
        metadata.qsa_request_cu_q = None
        metadata.qsa_qli_decode = False
        return metadata


class BatchInvariantQSABackend(qsa.AscendQSABackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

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


@cache
def _bi_cache_backend(base):
    """Keep a stable backend class per cache layout without patching the base."""

    class BatchInvariantCacheBackend(base):
        @classmethod
        def supports_batch_invariance(cls) -> bool:
            return True

    # vLLM groups cache backends by qualified name as well as by cache spec.
    BatchInvariantCacheBackend.__name__ = f"BatchInvariant{base.__name__}"
    BatchInvariantCacheBackend.__qualname__ = BatchInvariantCacheBackend.__name__
    return BatchInvariantCacheBackend


def _index_backend(layer):
    # Preserve compressed-key page negotiation which happens after __init__.
    backend = type(layer).get_attn_backend(layer)
    if backend in (qsa.QSAIndexerBackend, qsa.AscendQSACompressedKeyBackend):
        return _bi_cache_backend(backend)
    return backend


def _ple_backend(layer):
    from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend

    return _bi_cache_backend(AscendPLEBackend)


def install(model, config):
    if not supports_batch_invariance(config):
        return

    from vllm_ascend.ops.batch_invariant.gdn import recurrent_prefill_op

    from . import ple
    from .hc_fused import AscendTextGatedResidual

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
            layer.impl.gbsa_op = partial(batch_invariant_gbsa, qsa_gbsa_attention)
            for cache in (layer.indexer.raw_key_cache, layer.indexer.compressed_key_cache):
                cache.get_attn_backend = MethodType(_index_backend, cache)
        elif isinstance(layer, ple.Qwen4ExpPLELayer):
            layer.get_attn_backend = MethodType(_ple_backend, layer)
        elif isinstance(layer, AscendTextGatedResidual):
            # Both mix and combine must use upstream injection logits.
            layer._textgr_enabled = False
