# SPDX-License-Identifier: Apache-2.0
"""Translate Inferact's physical layer names into Ascend ModelSlim schemes."""

GLM_MXFP4 = "glm54_mxfp4"
GROUP_SIZE = 32
BF16_PROJECTIONS = (".self_attn.kv_b_proj", ".self_attn.indexer.wk")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
EXPERT_SCHEME = "W4A8_MXFP"
LINEAR_SCHEME = "W8A8FP8_DYNAMIC"


def modelslim_description(config: dict) -> dict:
    """Build a physical-layer recipe. ModelSlim handles the loop slot mapping."""
    channels = config.get("fp8_channelwise_layers")
    if config.get("quant_method") != "mxfp4" or not isinstance(channels, list) or not channels:
        raise ValueError("Expected an MXFP4 checkpoint with fp8_channelwise_layers")
    if any(not isinstance(name, str) or ".experts." in name for name in channels):
        raise ValueError("Invalid channelwise FP8 projection name")
    ignored = config.get("ignore", [])
    if not isinstance(ignored, list) or any(not isinstance(name, str) for name in ignored):
        raise ValueError("Expected a list of ignored projection names")
    if set(channels).intersection(ignored):
        raise ValueError("A projection cannot be both ignored and channelwise FP8")
    result = {"group_size": GROUP_SIZE}
    for name in ignored:
        result[name + ".weight"] = "FLOAT"
    for name in channels:
        result[name + ".weight"] = "FLOAT" if name.endswith(BF16_PROJECTIONS) else LINEAR_SCHEME
        # ModelSlim selects the fused expert scheme from the three shards of
        # expert zero. Each routed layer in this checkpoint has a shared MLP.
        if name.endswith(".mlp.shared_experts.down_proj"):
            base = name.removesuffix("shared_experts.down_proj")
            for proj in PROJECTIONS:
                result[f"{base}experts.0.{proj}.weight"] = EXPERT_SCHEME
    if EXPERT_SCHEME not in result.values():
        raise ValueError("Missing shared expert projections in GLM Loop checkpoint")
    return result
