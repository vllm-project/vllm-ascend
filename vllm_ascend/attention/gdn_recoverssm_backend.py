# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind optional A5 TileLang RecoverSSM kernels once at group initialization."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG

if TYPE_CHECKING:
    from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract

DEFAULT_CUBE_BLOCKS = 32
DEFAULT_VECTOR_BLOCKS = 64

_QWEN4_EXP_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }
)
_QWEN4_MOE_ARCHITECTURES = frozenset(
    {
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }
)
_QWEN4_MOE_MODEL_TYPES = frozenset({"qwen4_exp_text", "qwen4_moe_text"})


def _is_registered_qwen4_exp_architecture(architecture: str) -> bool:
    """Return whether ``architecture`` is registered onto Ascend's Qwen4Exp implementation.

    Inspects the lazy ModelRegistry entry without importing model modules so
    platform validation remains lightweight and Qwen4Moe checkpoints only opt
    into 3-state GDN RecoverSSM when their 3-state/PLE-isolated model class
    (e.g. from PR #24922) is actually registered.
    """
    try:
        from vllm.model_executor.models.registry import ModelRegistry

        registered = getattr(ModelRegistry, "models", None)
        if registered is None:
            return False
        entry = registered.get(architecture)
        if entry is None:
            return False
        module_name = getattr(entry, "module_name", None) or getattr(entry, "__module__", "")
        return isinstance(module_name, str) and module_name.startswith("vllm_ascend.models.qwen4_exp")
    except Exception:
        return False


def supports_tilelang_gdn_model(config: Any) -> bool:
    """Return whether ``config`` belongs to a Qwen4 GDN model opted into TileLang recovery."""
    model = getattr(config, "model_config", None)
    hf_text = getattr(model, "hf_text_config", None) if model is not None else None
    model_type = getattr(hf_text, "model_type", None) if hf_text is not None else None
    if model_type not in _QWEN4_MOE_MODEL_TYPES:
        return False
    architecture = getattr(model, "architecture", None)
    architectures: Sequence[str]
    if architecture is not None:
        architectures = (architecture,)
    else:
        architectures = getattr(getattr(model, "hf_config", None), "architectures", None) or ()
    for name in architectures:
        if model_type == "qwen4_exp_text" and name in _QWEN4_EXP_ARCHITECTURES:
            return True
        if name in _QWEN4_MOE_ARCHITECTURES and _is_registered_qwen4_exp_architecture(name):
            return True
    return False


def uses_tilelang_gdn_recovery(config: Any) -> bool:
    """Return whether ``config`` should execute the Ascend A5 TileLang GDN RecoverSSM path."""
    if not get_current_hardware_profile().supports(HardwareCapability.TILELANG_GDN_RECOVERSSM):
        return False
    spec = getattr(config, "speculative_config", None)
    if spec is None or config.model_config is getattr(spec, "draft_model_config", None):
        return False
    num_spec = getattr(spec, "num_speculative_tokens", 0) or 0
    if num_spec < 1 or not getattr(config.cache_config, "use_replayssm", False):
        return False
    return supports_tilelang_gdn_model(config)


def _gdn_checkpoint_dtype(config: Any) -> torch.dtype:
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        config.model_config.dtype,
        config.cache_config.mamba_cache_dtype,
        config.cache_config.mamba_ssm_cache_dtype,
    )[1]


def _resolve_device_core_limits(layers: Sequence[Any] = ()) -> tuple[int, int]:
    """Resolve physical AIC/AIV core limits on initialized NPU workers without probing in offline/CPU mode."""
    device: torch.device | None = None
    for layer in layers:
        param = getattr(layer, "A_log", None)
        if isinstance(param, torch.Tensor):
            device = param.device
            break
    if (device is not None and device.type != "npu") or not torch.npu.is_available() or not torch.npu.is_initialized():
        return DEFAULT_CUBE_BLOCKS, DEFAULT_VECTOR_BLOCKS
    index = device.index if (device is not None and device.index is not None) else torch.npu.current_device()
    props = torch.npu.get_device_properties(index)
    cube = int(getattr(props, "cube_core_num", 0) or 0)
    vector = int(getattr(props, "vector_core_num", 0) or 0)
    if cube <= 0 and vector > 0:
        cube = max(1, vector // 2)
    if vector <= 0 and cube > 0:
        vector = cube * 2
    return (
        cube if cube > 0 else DEFAULT_CUBE_BLOCKS,
        vector if vector > 0 else DEFAULT_VECTOR_BLOCKS,
    )


def resolve_recovery_contract(
    config,
    *,
    max_cube_blocks: int = DEFAULT_CUBE_BLOCKS,
    max_vector_blocks: int = DEFAULT_VECTOR_BLOCKS,
) -> "GDNRecoverSSMContract | None":
    """Select hardware outside the tensor-only operator package; A5 is strict."""
    if not uses_tilelang_gdn_recovery(config):
        return None
    from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, validate_geometry

    spec = config.speculative_config
    hf = config.model_config.hf_text_config
    tp = config.parallel_config.tensor_parallel_size
    if tp < 1 or hf.linear_num_key_heads % tp or hf.linear_num_value_heads % tp:
        raise ValueError("A5 recovery TP must divide both GDN head counts")
    dtype = _gdn_checkpoint_dtype(config)
    state_dtype: Literal["bfloat16", "float32"]
    if dtype == torch.bfloat16:
        state_dtype = "bfloat16"
    elif dtype == torch.float32:
        state_dtype = "float32"
    else:
        raise ValueError("A5 recovery requires BF16 or FP32 checkpoints")
    hk, hv, window = hf.linear_num_key_heads // tp, hf.linear_num_value_heads // tp, spec.num_speculative_tokens + 1
    validate_geometry(hk, hv, hf.linear_key_head_dim, hf.linear_value_head_dim, window, state_dtype)
    return GDNRecoverSSMContract(
        hk,
        hv,
        state_dtype,
        window,
        hf.linear_key_head_dim,
        hf.linear_value_head_dim,
        max_cube_blocks=max_cube_blocks,
        max_vector_blocks=max_vector_blocks,
    )


def resolve_tilelang_ops(contract):
    # Package/config imports must remain valid in the platform bootstrap process.
    if not HAS_TILELANG:
        raise ImportError("A5 RecoverSSM requires upstream TileLang with the Ascend backend")
    from vllm_ascend.ops.tilelang.gdn_recoverssm import resolve_tilelang_ops as resolve

    return resolve(contract)


@dataclass(frozen=True)
class GDNRecoverSSMOps:
    verify: Callable[..., torch.Tensor]
    bind_commit: Callable[..., Callable[..., None]] | None = None


def bind_commit(ctx: Any, binder: Callable[..., Callable[..., None]]) -> Callable[..., None]:
    """Bind group-owned cache descriptors to a tensor-only TileLang commit chain (A5)."""
    cache = ctx.layer_caches[0]
    return binder(
        plan=ctx.commit_plan.storage,
        state_table=ctx._state_commit_cache_address_stride_table,
        conv_table=ctx._conv_cache_address_stride_table,
        checkpoint=cache.checkpoint,
        replay=cache.replay,
        conv=cache.conv,
        window=ctx.spec_query_len,
        history=ctx.conv_history_len,
        conv_dim_stride=ctx.conv_shared_dim_stride,
    )


def load_gdn_recoverssm_backend(contract: Any) -> GDNRecoverSSMOps:
    """A selected A5 contract cannot silently fall back to a different backend."""
    if contract is None:
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

        return GDNRecoverSSMOps(gdn_recoverssm_verify)
    kernels = resolve_tilelang_ops(contract)
    return GDNRecoverSSMOps(verify=kernels.verify, bind_commit=partial(bind_commit, binder=kernels.bind_commit))


def initialize_gdn_recoverssm_layers(layers: Sequence[Any], vllm_config: Any = None) -> GDNRecoverSSMOps | None:
    """Resolve RecoverSSM ops once and bind them onto all uninitialized GDN layers."""
    pending = [
        layer
        for layer in layers
        if getattr(layer, "use_gdn_recoverssm", False) and getattr(layer, "_gdn_recoverssm_ops", None) is None
    ]
    if not pending:
        return getattr(layers[0], "_gdn_recoverssm_ops", None) if layers else None

    config = vllm_config if vllm_config is not None else getattr(pending[0], "vllm_config", None)
    cube_blocks, vector_blocks = _resolve_device_core_limits(pending)
    contract_kwargs: dict[str, Any] = {}
    if (cube_blocks, vector_blocks) != (DEFAULT_CUBE_BLOCKS, DEFAULT_VECTOR_BLOCKS):
        contract_kwargs["max_cube_blocks"] = cube_blocks
        contract_kwargs["max_vector_blocks"] = vector_blocks
    contract = resolve_recovery_contract(config, **contract_kwargs)
    ops = load_gdn_recoverssm_backend(contract)
    if contract is not None and ops.bind_commit is not None:
        logger.info_once(
            "GDN RecoverSSM using TileLang backend (state_dtype=%s, hk/hv=%d/%d, cube/vec_blocks=%d/%d)",
            contract.state_dtype,
            contract.local_num_k_heads,
            contract.local_num_v_heads,
            contract.max_cube_blocks,
            contract.max_vector_blocks,
        )
    else:
        logger.info_once("GDN RecoverSSM using Triton backend")
    for layer in pending:
        layer._gdn_recoverssm_ops = ops
        layer._gdn_recoverssm_verify = ops.verify
        layer._gdn_recoverssm_bind_commit = ops.bind_commit
    return ops
