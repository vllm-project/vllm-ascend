# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint-name mappings shared by original and quantized DeepSeek V4 loaders."""


def normalize_deepseek_v4_weight_name(name: str) -> str:
    """Keep the original DeepSeek V4 loader's checkpoint-to-parameter mapping."""
    if not name.startswith("model"):
        name = f"model.{name}"
    if ".w1." in name:
        name = name.replace(".w1.", ".gate_proj.")
    if ".w2." in name:
        name = name.replace(".w2.", ".down_proj.")
    if ".w3." in name:
        name = name.replace(".w3.", ".up_proj.")
    if "model.head." in name and "model.lm_head." not in name:
        name = name.replace("model.head.", "lm_head.")
    if "model.lm_head." in name:
        name = name.replace("model.lm_head.", "lm_head.")
    if "embed." in name and "embed_token." not in name:
        name = name.replace("embed.", "embed_tokens.")
    if "attn" in name and "self_attn" not in name:
        name = name.replace(".attn.", ".self_attn.")
    if ".ffn." in name:
        name = name.replace(".ffn.", ".mlp.")
    if ".ffn_norm." in name:
        name = name.replace(".ffn_norm.", ".post_attention_layernorm.")
    if ".attn_norm." in name:
        name = name.replace(".attn_norm.", ".input_layernorm.")
    if name.endswith(".scale"):
        name = name.replace(".scale", ".weight_scale")
    # Ascend's vision-only hash-router correction bias retains its own name.
    if ".gate.bias_vl" not in name and ".gate.bias" in name:
        name = name.replace(".gate.bias", ".gate.e_score_correction_bias")
    return name
