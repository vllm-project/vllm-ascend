# SPDX-License-Identifier: Apache-2.0
"""Register shared Qwen backends and select layer overrides at construction."""

import torch

from vllm_ascend import batch_invariant as bi


def register_backends():
    from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionBackend

    from .qsa import QSAIndexerBackend

    bi.declare_batch_invariance_support(QSAIndexerBackend, PleShortConvAttentionBackend)
    if bi.batch_invariant_enabled():
        from vllm_ascend.attention.batch_invariant.qsa import register_qsa_backends

        register_qsa_backends()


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


def install(model, config):
    if not supports_batch_invariance(config):
        return

    from vllm_ascend.attention.batch_invariant.gdn import bind_gdn
    from vllm_ascend.attention.batch_invariant.qsa import bind_qsa

    from .qsa import AscendQwen4ExpQSAAttention

    # vLLM may patch the upstream GDN class in place. Select the decoder's owner.
    for block in model.layers[model.start_layer : model.end_layer]:
        if hasattr(block, "linear_attn"):
            bind_gdn(block.linear_attn)
    for layer in model.modules():
        if isinstance(layer, AscendQwen4ExpQSAAttention):
            bind_qsa(layer)
