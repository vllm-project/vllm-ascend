# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Keep Qwen4 target KV and consumer-private drafting KV in separate groups."""

from dataclasses import replace


def get_qwen4_private_draft_groups(vllm_config, layer_configs, group_layers):
    """Group authoritative native ownership before legacy spec views lose it.

    MTP and DFlash consumers have draft layers absent from a target-only
    producer. Those groups remain allocated locally, but must not participate
    in external transfer or be reported as loaded by the connector. Target
    groups keep their original policy and order; private groups follow them.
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
            raise ValueError("Private Qwen4 draft grouping contains foreign target layers")
        if seen & names:
            raise ValueError("Private Qwen4 draft grouping repeats a layer")
        seen.update(names)
    if seen != draft.keys():
        raise ValueError("Private Qwen4 draft grouping omitted a layer")
    return groups + [replace(group, enable_kv_transfer=False) for group in draft_groups]
