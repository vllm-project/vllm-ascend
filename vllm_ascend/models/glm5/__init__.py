# SPDX-License-Identifier: Apache-2.0
"""GLM-5 attention adapters. Only eligible GLM-5.3 checkpoints opt in."""

import os

import torch


def env_enabled(name: str) -> bool:
    value = os.getenv(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def tensor_signature(t: torch.Tensor) -> tuple:
    # Views can change layout without changing the address or version.
    # Inference tensors have no version counter and require fixed weights.
    return t.data_ptr(), t.device, t.dtype, t.shape, t.stride(), None if torch.is_inference(t) else t._version


def supports_prepacked_weights(vc) -> bool:
    model = vc.model_config
    return model.dtype == torch.bfloat16 and vc.lora_config is None and not model.enable_sleep_mode


def is_glm53(hf) -> bool:
    # Earlier GLM checkpoints can share this geometry. The operator opt-in
    # always comes from the deployment, never from the dimensions alone.
    return (
        getattr(hf, "model_type", None) == "glm_moe_dsa"
        and getattr(hf, "num_hidden_layers", None) == 78
        and getattr(hf, "hidden_size", None) == 6144
    )


def matches_model(vc) -> bool:
    hf = getattr(vc.model_config, "hf_text_config", None)
    if is_glm53(hf):
        return True
    # A separate MTP config may have been remapped by the upstream loader.
    # A GLM target alone must not opt in an unrelated draft model.
    spec = getattr(vc, "speculative_config", None)
    return (
        getattr(spec, "method", None) == "mtp"
        and getattr(spec, "draft_model_config", None) is vc.model_config
        and getattr(hf, "model_type", None) in ("deepseek_mtp", "deepseek_v32_mtp", "glm_moe_dsa")
        and is_glm53(getattr(spec.target_model_config, "hf_text_config", None))
    )
