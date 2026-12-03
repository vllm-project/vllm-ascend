# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model and hardware contracts for optional recovery execution.

Keep model admission separate from tensor kernels. A future A3 Next provider
can reuse the cache/graph lifecycle without pretending the 397B ABI supports it.
"""

from vllm_ascend.models.qwen4_exp.recoverssm_config import is_qwen4_exp_gdn_model


def validate_recovery_target(config, platform: str, *, tilelang: bool) -> None:
    """Validate before loading weights or compiling any recovery kernel."""
    if not config.cache_config.use_replayssm:
        raise ValueError("GDN recovery execution requires --use-replayssm")
    hf = config.model_config.hf_text_config
    next_model = is_qwen4_exp_gdn_model(config)
    qwen35_397b = (
        getattr(hf, "model_type", None) == "qwen3_5_moe_text"
        and getattr(hf, "linear_num_key_heads", None) == 16
        and getattr(hf, "linear_num_value_heads", None) == 64
        and getattr(hf, "num_hidden_layers", None) == 60
    )
    if not ((platform == "a5" and next_model) or (platform == "a3" and qwen35_397b)):
        raise ValueError("Optional GDN recovery supports A5 Qwen4Exp and A3 Qwen3.5-397B only; A3 Next is not enabled")
    if not tilelang:
        return
    spec = config.speculative_config
    if spec is None or spec.num_speculative_tokens != 3:
        raise ValueError("TileLang recovery model integration currently requires MTP3")
    if (hf.linear_key_head_dim, hf.linear_value_head_dim) != (128, 128):
        raise ValueError("TileLang recovery requires K=V=128")
    tp = config.parallel_config.tensor_parallel_size
    if tp < 1 or hf.linear_num_key_heads % tp or hf.linear_num_value_heads % tp:
        raise ValueError("TileLang recovery TP must divide both GDN head counts")
    if platform == "a3":
        if tp not in (4, 8):
            raise ValueError("A3 397B TileLang recovery requires TP4 or TP8")
        # Upstream GDN resolves auto to the convolution dtype (BF16), not FP32.
        # Do not silently change precision between the Off and recovery groups.
        if config.cache_config.mamba_ssm_cache_dtype != "float32":
            raise ValueError("A3 397B TileLang recovery requires --mamba-ssm-cache-dtype float32")


def validate_execution_config(config, ascend_config) -> None:
    requested = (
        ascend_config.gdn_recoverssm_backend == "tilelang"
        or ascend_config.gdn_recoverssm_execution_config.capture_commit
    )
    if not requested:
        return  # Preserve main's existing models and default Triton lifecycle.
    spec = config.speculative_config
    if spec is not None and config.model_config is getattr(spec, "draft_model_config", None):
        return  # Draft inherits additional_config; recovery belongs to the target.
    from vllm_ascend.device.device_config import get_ascend_device_type

    platform = get_ascend_device_type().name.lower()
    validate_recovery_target(config, platform, tilelang=ascend_config.gdn_recoverssm_backend == "tilelang")
