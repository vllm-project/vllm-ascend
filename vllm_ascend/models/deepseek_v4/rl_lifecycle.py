# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install the DeepSeek V4 Vision projection and KV-page adaptations."""

import torch


def vision_rl_enabled(vllm_config, ascend_config):
    """Restrict the adapters to the BF16 Flash Vision rollout path."""
    model = vllm_config.model_config
    hf = getattr(model, "hf_config", None)
    return (
        getattr(hf, "model_type", None) == "deepseek_v4"
        and getattr(hf, "vision_n_layers", 0) > 0
        and hf.hidden_size == 4096
        and hf.index_n_heads == 64
        and model.dtype == torch.bfloat16
        and vllm_config.quant_config is None
        and ascend_config.rl_config.enabled
    )


def image_ranges(req_ids, mm_features, modulus):
    """Match V1's inclusive image intervals, excluding leading alignment tokens."""
    ranges = {}
    for i, req_id in enumerate(req_ids):
        for feature in mm_features.get(req_id, ()):
            if feature.modality == "image":
                pos = feature.mm_position
                start = pos.offset + modulus - 1 - pos.offset % modulus
                ranges.setdefault(i, []).append((start, pos.offset + pos.length - 1))
    return ranges


def install(runner):
    from . import c4_pages, projection
    from .model import DeepseekV4DecoderLayer

    layers = [layer for layer in runner.model.modules() if isinstance(layer, DeepseekV4DecoderLayer)]
    for layer in layers:
        impl = layer.self_attn.dsa_attn.dsa_attn.impl
        projection.install(layer)
        if impl.compress_ratio == 4:
            assert impl.turboquant is None
            impl._vision_rl = True
            impl.get_kv_plan = c4_pages.get_plan_wrapper(impl.get_kv_plan, runner)
    if runner.vllm_config.use_v2_model_runner:
        from vllm_ascend.patch.worker.patch_v2.patch_model_runner import install_vision_dp_sync

        install_vision_dp_sync()
    runner._vision_rl = True


def restore_expert_checkpoint_layout(model):
    for module in model.modules():
        w13 = getattr(module, "w13_weight", None)
        w2 = getattr(module, "w2_weight", None)
        if w13 is None or w2 is None or w13.dim() != 3 or w2.dim() != 3:
            continue
        # Inference layout: w13 [E, hidden, 2i], w2 [E, i, hidden]; the checkpoint
        # layout pairs w13.shape[2] with w2.shape[1] instead.
        if w13.shape[1] == w2.shape[2] and w13.shape[2] == 2 * w2.shape[1]:
            # Views preserve captured storage and avoid a multi-GiB copy per layer.
            module.w13_weight.data = w13.data.transpose(1, 2)
            module.w2_weight.data = w2.data.transpose(1, 2)
