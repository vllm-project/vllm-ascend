# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Separate Qwen4 target/draft groups while retaining MTP transfer policy."""

from dataclasses import replace


def get_qwen4_target_and_draft_groups(vllm_config, layer_configs, group_layers):
    """Group authoritative native ownership before legacy spec views lose it.

    Both P and D can execute MTP, including full prompt cache writes on the
    last P pipeline stage. Preserve the grouping policy's transfer flag for
    MTP; do not infer that a draft layer is consumer-private. The current
    DFlash deployment uses a target-only producer and cold private draft KV,
    so only that method disables draft transfer. Target groups retain their
    policy and order, followed by independently grouped draft layers.
    """
    model = getattr(vllm_config, "model_config", None)
    hf = getattr(model, "hf_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    if getattr(hf, "model_type", None) not in ("qwen4_exp", "qwen4_exp_text"):
        return None
    if getattr(spec, "method", None) not in ("mtp", "dflash"):
        return None
    draft = {name: layer for name, layer in layer_configs.items() if layer.is_draft}
    if not draft:
        return None
    target = {name: layer for name, layer in layer_configs.items() if not layer.is_draft}
    groups = group_layers(vllm_config, target) if target else []
    draft_groups = group_layers(vllm_config, draft)
    seen = set()
    for group in draft_groups:
        names = set(group.layer_names)
        if not names or not names <= draft.keys():
            raise ValueError("Qwen4 draft grouping contains foreign target layers")
        if seen & names:
            raise ValueError("Qwen4 draft grouping repeats a layer")
        seen.update(names)
    if seen != draft.keys():
        raise ValueError("Qwen4 draft grouping omitted a layer")
    if spec.method == "dflash":
        draft_groups = [replace(group, enable_kv_transfer=False) for group in draft_groups]
    return groups + draft_groups
