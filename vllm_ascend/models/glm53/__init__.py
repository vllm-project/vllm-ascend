# SPDX-License-Identifier: Apache-2.0
"""Select optional GLM-5.3 backends at layer construction, before cache allocation."""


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
