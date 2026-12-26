# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen GDN RecoverSSM configuration and paged record layout.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

from typing import TYPE_CHECKING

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


def replay_length(config: "VllmConfig") -> int:
    return (getattr(config, "additional_config", None) or {}).get("gdn_replay_length", 0)


def validate_replay(config: "VllmConfig") -> None:
    length = replay_length(config)
    backend = config.additional_config.get("gdn_replay_backend", "ascendc")
    if backend not in ("ascendc", "triton"):
        raise ValueError("gdn_replay_backend must be ascendc or triton")
    if type(length) is not int or length not in (4, 8, 16, 32):
        raise ValueError("gdn_replay_length must be 4, 8, 16 or 32")
    if not is_qwen4_exp_gdn_model(config) or config.model_config.dtype != torch.bfloat16:
        raise ValueError("GDN replay requires BF16 Qwen4")
    hf = config.model_config.hf_text_config
    parallel = config.parallel_config
    compact = config.additional_config.get("gdn_replay_compact_k", False)
    if type(compact) is not bool or (
        compact
        and (
            length not in (4, 16)
            or backend != "ascendc"
            or hf.linear_num_value_heads != 8 * parallel.tensor_parallel_size
        )
    ):
        raise ValueError("gdn_replay_compact_k requires Ascend C L4 or L16 with 8 local value heads")
    if (
        hf.linear_key_head_dim != 128
        or hf.linear_value_head_dim != 128
        or hf.linear_num_key_heads % parallel.tensor_parallel_size
        or hf.linear_num_value_heads % hf.linear_num_key_heads
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
    ):
        raise ValueError("GDN replay requires 128-wide heads, integral GQA and TP-only sharding")
    profile = get_current_hardware_profile()
    cache = config.cache_config
    if (
        config.speculative_config is not None
        or cache.use_replayssm
        or cache.mamba_ssm_cache_dtype not in ("auto", "float32", "bfloat16")
        or cache.enable_prefix_caching
        or config.kv_transfer_config is not None
        or config.mamba_config.enable_stochastic_rounding
        or profile.supports(HardwareCapability.GDN_COMPATIBILITY)
    ):
        raise ValueError("GDN replay requires standard local decode without prefix caching on supported devices")
    # CMake builds the replay binding under VLLM_ENABLE_ATB_AND_DIRECT_KERNELS.
    if backend == "ascendc" and not profile.supports(HardwareCapability.ATB_EXTENSIONS):
        raise ValueError("The Ascend C GDN replay kernel is unavailable on this device")


def _uses_gdn_recoverssm(vllm_config: "VllmConfig") -> bool:
    spec = vllm_config.speculative_config
    num_spec = spec.num_speculative_tokens if spec is not None else 0
    return vllm_config.cache_config.use_replayssm and is_gdn_model(vllm_config) and (num_spec or 0) > 0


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


def gdn_mamba_state_dtype_from_config(vllm_config: "VllmConfig") -> tuple[torch.dtype, ...]:
    # Keep platform configuration validation independent of layer imports.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        vllm_config.model_config.dtype,
        vllm_config.cache_config.mamba_cache_dtype,
        vllm_config.cache_config.mamba_ssm_cache_dtype,
    )
    return (*dtypes, torch.float32) if _uses_gdn_recoverssm(vllm_config) or replay_length(vllm_config) else dtypes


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
    if _uses_gdn_recoverssm(vllm_config):
        shapes = (
            *shapes,
            (hf.linear_num_value_heads // tp_size, num_spec + 1, hf.linear_value_head_dim + hf.linear_key_head_dim + 1),
        )
    if length := replay_length(vllm_config):
        return (
            *shapes,
            (
                hf.linear_num_value_heads // tp_size,
                40 + (192 if vllm_config.additional_config.get("gdn_replay_compact_k") else 256) * length,
            ),
        )
    return shapes
