# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen GDN RecoverSSM configuration and paged record layout.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

import os
from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.recoverssm_config import is_qwen4_exp_gdn_model

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig


_GDN_MODEL_TYPES = frozenset(
    {
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_next",
    }
)


_GDN_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)


def is_gdn_model(config: "VllmConfig") -> bool:
    """Return whether the model has a supported Qwen GDN descriptor path.

    Keep this capability check local to the GDN path.  KDA's selector and
    validation remain untouched, so adding another GDN model type can not
    change the KDA RecoverSSM path.
    """
    if is_qwen4_exp_gdn_model(config):
        return True
    model = config.model_config
    hf = getattr(model, "hf_text_config", None) if model is not None else None
    if hf is None:
        return False
    architectures = getattr(getattr(model, "hf_config", hf), "architectures", None)
    return getattr(hf, "model_type", None) in _GDN_MODEL_TYPES and (
        not architectures or any(architecture in _GDN_ARCHITECTURES for architecture in architectures)
    )


def _parse_bool_option(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def get_gdn_fused_replayssm_options(vllm_config: "VllmConfig | None") -> dict[str, Any]:
    """Read optional Fused Mode B ReplaySSM settings without worker imports."""
    additional = getattr(vllm_config, "additional_config", None) if vllm_config is not None else None
    replay_cfg = additional.get("replayssm_config", {}) if isinstance(additional, dict) else {}
    if isinstance(replay_cfg, dict):
        raw_max_compact_slots = replay_cfg.get("max_compact_slots", None)
        raw_fused_modeb = replay_cfg.get("fused_modeb", False)
    else:
        raw_max_compact_slots = getattr(replay_cfg, "max_compact_slots", None)
        raw_fused_modeb = getattr(replay_cfg, "fused_modeb", False)
    max_compact_slots = int(raw_max_compact_slots) if raw_max_compact_slots is not None else None
    env_fused = os.environ.get("VLLM_ASCEND_GDN_FUSED_REPLAYSSM", "0").strip().lower() in ("1", "true")
    fused_modeb = _parse_bool_option(raw_fused_modeb) or env_fused
    return {
        "max_compact_slots": max_compact_slots,
        "fused_modeb": fused_modeb,
    }


def _uses_gdn_recoverssm(vllm_config: "VllmConfig") -> bool:
    spec = vllm_config.speculative_config
    num_spec = spec.num_speculative_tokens if spec is not None else 0
    return vllm_config.cache_config.use_replayssm and is_gdn_model(vllm_config) and (num_spec or 0) > 0


def uses_gdn_fused_replayssm(vllm_config: "VllmConfig | None") -> bool:
    """Return whether Qwen GDN speculative decoding should use Fused Mode B ReplaySSM."""
    if vllm_config is None or not _uses_gdn_recoverssm(vllm_config):
        return False
    cache = getattr(vllm_config, "cache_config", None)
    if cache is None or getattr(cache, "enable_prefix_caching", False):
        return False
    return bool(get_gdn_fused_replayssm_options(vllm_config).get("fused_modeb", False))


_GDN_PD_CONNECTORS = frozenset({"MooncakeConnectorV2", "MooncakePullConnector"})
_GDN_POOL_CONNECTORS = frozenset({"AscendStoreConnector"})


def _validate_gdn_multi_connector(transfer: "KVTransferConfig") -> None:
    """Check the composite P/D state-transfer contract; children own their own options."""
    role = getattr(transfer, "kv_role", None)
    if getattr(transfer, "kv_connector_module_path", None) or role not in ("kv_producer", "kv_consumer"):
        raise ValueError("Qwen GDN RecoverSSM MultiConnector requires a built-in connector with a P/D role")

    extra = getattr(transfer, "kv_connector_extra_config", None)
    children = extra.get("connectors") if isinstance(extra, dict) else None
    if not isinstance(children, list) or not children:
        raise ValueError("Qwen GDN RecoverSSM MultiConnector requires a non-empty connectors list")

    seen_pd = False
    seen_pool = False
    for index, child in enumerate(children):
        if not isinstance(child, dict):
            raise ValueError(f"connectors[{index}] must be a dictionary")
        if child.get("kv_role") != role:
            raise ValueError(f"connectors[{index}].kv_role must match the parent role {role!r}")
        if child.get("kv_connector_module_path"):
            raise ValueError(f"connectors[{index}].kv_connector_module_path must be unset for built-in connectors")
        name = child.get("kv_connector")
        if not isinstance(name, str):
            raise ValueError(f"connectors[{index}].kv_connector must be a string")
        if name in _GDN_PD_CONNECTORS and not seen_pd:
            seen_pd = True
        elif name in _GDN_POOL_CONNECTORS and not seen_pool:
            seen_pool = True
        else:
            raise ValueError(f"Unexpected or duplicate Qwen GDN RecoverSSM connector: {name!r}")

    if not seen_pd:
        raise ValueError("Qwen GDN RecoverSSM MultiConnector P/D requires a Mooncake P/D child connector")


def validate_qwen_gdn_recoverssm(config: "VllmConfig") -> None:
    if get_current_hardware_profile().supports(HardwareCapability.GDN_COMPATIBILITY):
        raise ValueError("Qwen GDN RecoverSSM (--use-replayssm) is not supported on Ascend 310P")
    spec = config.speculative_config
    if spec is None or spec.num_speculative_tokens < 1:
        raise ValueError("Qwen GDN RecoverSSM requires speculative decoding with at least one speculative token")
    cache = config.cache_config
    if config.mamba_config.enable_stochastic_rounding:
        raise ValueError("Qwen GDN RecoverSSM does not support stochastic rounding")
    if config.model_config.dtype != torch.bfloat16 or cache.mamba_ssm_cache_dtype not in (
        "auto",
        "float32",
        "bfloat16",
    ):
        raise ValueError("Qwen GDN RecoverSSM requires BF16 activations and BF16 or FP32 SSM state")
    if cache.mamba_cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("Qwen GDN RecoverSSM requires BF16 convolution state")
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("Qwen GDN RecoverSSM requires PP=PCP=DCP=1")
    transfer = config.kv_transfer_config
    if transfer is not None and transfer.kv_connector == "MultiConnector" and is_qwen4_exp_gdn_model(config):
        _validate_gdn_multi_connector(transfer)
    elif transfer is not None and transfer.kv_connector not in _GDN_PD_CONNECTORS:
        raise ValueError("Qwen GDN RecoverSSM KV transfer requires MooncakeConnectorV2 or MooncakePullConnector")
    hf = config.model_config.hf_text_config
    if (
        hf.linear_num_key_heads % parallel.tensor_parallel_size
        or hf.linear_num_value_heads % parallel.tensor_parallel_size
    ):
        raise ValueError("Qwen GDN RecoverSSM TP size must divide key and value heads")
    if hf.linear_num_key_heads < 1 or hf.linear_num_value_heads % hf.linear_num_key_heads:
        raise ValueError("Qwen GDN RecoverSSM requires integral GQA")
    if uses_gdn_fused_replayssm(config):
        if spec.num_speculative_tokens + 1 > 32:
            raise ValueError("Qwen GDN Fused ReplaySSM requires num_speculative_tokens + 1 <= 32")
        if hf.linear_key_head_dim > 512 or hf.linear_value_head_dim > 512:
            raise ValueError("Qwen GDN Fused ReplaySSM requires key/value head dims <= 512")
        if transfer is not None:
            raise ValueError("Qwen GDN Fused ReplaySSM does not support PD KV transfer connectors")


def gdn_mamba_state_dtype_from_config(vllm_config: "VllmConfig") -> tuple[torch.dtype, ...]:
    # Keep platform configuration validation independent of layer imports.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        vllm_config.model_config.dtype,
        vllm_config.cache_config.mamba_cache_dtype,
        vllm_config.cache_config.mamba_ssm_cache_dtype,
    )
    return (
        (*dtypes, torch.float32)
        if (_uses_gdn_recoverssm(vllm_config) and not uses_gdn_fused_replayssm(vllm_config))
        else dtypes
    )


def gdn_mamba_state_shape_from_config(vllm_config: "VllmConfig") -> tuple[tuple[int, ...], ...]:
    # Imported only when descriptors are requested, not during selector validation.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    hf = vllm_config.model_config.hf_text_config
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    spec = vllm_config.speculative_config
    num_spec = (spec.num_speculative_tokens or 0) if spec is not None else 0
    shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_size,
        hf.linear_num_key_heads,
        hf.linear_num_value_heads,
        hf.linear_key_head_dim,
        hf.linear_value_head_dim,
        hf.linear_conv_kernel_dim,
        num_spec,
    )
    if _uses_gdn_recoverssm(vllm_config) and not uses_gdn_fused_replayssm(vllm_config):
        shapes = (
            *shapes,
            (hf.linear_num_value_heads // tp_size, num_spec + 1, hf.linear_value_head_dim + hf.linear_key_head_dim + 1),
        )
    return shapes
