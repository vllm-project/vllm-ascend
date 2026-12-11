# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind optional AscendC (A3) / TileLang (A5) RecoverSSM kernels once at group initialization."""

import os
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


def uses_tilelang_gdn_recovery(config: Any) -> bool:
    """Return whether hardware and speculative ReplaySSM flags select the A5 TileLang backend."""
    if not get_current_hardware_profile().supports(HardwareCapability.TILELANG_GDN_RECOVERSSM):
        return False
    spec = getattr(config, "speculative_config", None)
    if spec is None or getattr(config, "model_config", None) is getattr(spec, "draft_model_config", None):
        return False
    num_spec = getattr(spec, "num_speculative_tokens", 0) or 0
    return num_spec >= 1 and bool(getattr(getattr(config, "cache_config", None), "use_replayssm", False))


def _gdn_checkpoint_dtype(config: Any) -> torch.dtype:
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        config.model_config.dtype,
        config.cache_config.mamba_cache_dtype,
        config.cache_config.mamba_ssm_cache_dtype,
    )[1]


def _resolve_device_core_limits(
    layers: Sequence[Any] = (),
    device: torch.device | None = None,
) -> tuple[int, int]:
    """Resolve physical AIC/AIV core limits on initialized NPU workers without probing in offline/CPU mode."""
    if device is None:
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
    register_warmup: Callable[..., None] | None = None
    supports_fused_norm: bool = False
    needs_exp_a_log: bool = False
    needs_step_meta: bool = False
    prepare_exp_a_log: Callable[[torch.Tensor], torch.Tensor] | None = None
    prepare_step_meta: Callable[..., Any] | None = None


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


def bind_ascendc_commit(ctx: Any, *, compact: Callable[..., None], commit: Callable[..., None]) -> Callable[..., None]:
    return partial(ctx.commit_with_plan, compact=compact, commit=commit)


def _try_load_ascendc_backend(config: Any, *, strict: bool) -> GDNRecoverSSMOps | None:
    """Select the Atlas A3 BF16 implementation for a supported GDN geometry."""
    if not get_current_hardware_profile().supports(HardwareCapability.ASCENDC_GDN_RECOVERSSM):
        if strict:
            raise ValueError("AscendC GDN RecoverSSM requires Atlas A3 hardware")
        return None

    spec = getattr(config, "speculative_config", None)
    model = getattr(config, "model_config", None)
    cache = getattr(config, "cache_config", None)
    parallel = getattr(config, "parallel_config", None)
    if spec is not None and model is getattr(spec, "draft_model_config", None):
        return None
    num_spec = getattr(spec, "num_speculative_tokens", 0) or 0
    if not getattr(cache, "use_replayssm", False) or num_spec < 1:
        if strict:
            raise ValueError("AscendC GDN RecoverSSM requires --use-replayssm with speculative decoding")
        return None

    hf = getattr(model, "hf_text_config", None)
    tp = getattr(parallel, "tensor_parallel_size", 0)
    if hf is None or tp < 1 or hf.linear_num_key_heads % tp or hf.linear_num_value_heads % tp:
        if strict:
            raise ValueError("AscendC GDN RecoverSSM TP must divide both GDN head counts")
        return None

    hk = hf.linear_num_key_heads // tp
    hv = hf.linear_num_value_heads // tp
    gqa = hv // hk if hk > 0 and hv % hk == 0 else 0
    window = num_spec + 1
    state_dtype = _gdn_checkpoint_dtype(config)
    supported = (
        state_dtype == torch.bfloat16
        and gqa in (2, 3)
        and 1 <= hv <= 32
        and hf.linear_key_head_dim == 128
        and hf.linear_value_head_dim == 128
        and window == 4
    )
    if not supported:
        if strict:
            raise ValueError(
                f"AscendC GDN RecoverSSM unsupported geometry: state_dtype={state_dtype}, "
                f"hk={hk}, hv={hv}, dim={hf.linear_key_head_dim}/{hf.linear_value_head_dim}, window={window}"
            )
        return None

    try:
        from vllm_ascend.ops.gdn_recoverssm_ascendc import (
            gdn_recoverssm_commit_bf16,
            gdn_recoverssm_compact,
            gdn_recoverssm_verify_bf16,
            has_ascendc_recoverssm_ops,
            prepare_verify_exp_a_log,
            prepare_verify_step_meta,
        )
    except ImportError:
        if strict:
            raise
        return None

    if not has_ascendc_recoverssm_ops():
        if strict:
            raise RuntimeError("Compiled _C_ascend GDN RecoverSSM AscendC ops are not available")
        return None

    return GDNRecoverSSMOps(
        verify=gdn_recoverssm_verify_bf16,
        bind_commit=partial(
            bind_ascendc_commit,
            compact=gdn_recoverssm_compact,
            commit=gdn_recoverssm_commit_bf16,
        ),
        supports_fused_norm=True,
        needs_exp_a_log=True,
        needs_step_meta=True,
        prepare_exp_a_log=prepare_verify_exp_a_log,
        prepare_step_meta=prepare_verify_step_meta,
    )


def load_gdn_recoverssm_backend(contract: Any) -> GDNRecoverSSMOps:
    """A selected A5 contract cannot silently fall back to a different backend."""
    if contract is None:
        from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

        return GDNRecoverSSMOps(gdn_recoverssm_verify)
    kernels = resolve_tilelang_ops(contract)
    return GDNRecoverSSMOps(
        verify=kernels.verify,
        bind_commit=partial(bind_commit, binder=kernels.bind_commit),
        register_warmup=getattr(kernels, "register_warmup", None),
    )


def initialize_gdn_recoverssm_layers(
    layers: Sequence[Any],
    vllm_config: Any = None,
    *,
    device: torch.device | None = None,
) -> GDNRecoverSSMOps | None:
    """Resolve RecoverSSM ops once and bind them onto all uninitialized GDN layers."""
    pending = [
        layer
        for layer in layers
        if getattr(layer, "use_gdn_recoverssm", False) and getattr(layer, "_gdn_recoverssm_ops", None) is None
    ]
    if not pending:
        return getattr(layers[0], "_gdn_recoverssm_ops", None) if layers else None

    config = vllm_config if vllm_config is not None else getattr(pending[0], "vllm_config", None)
    mode = os.getenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", "auto").strip().lower()
    ops: GDNRecoverSSMOps | None = None
    if mode in ("auto", "ascendc"):
        ops = _try_load_ascendc_backend(config, strict=(mode == "ascendc"))
        if ops is not None:
            hf = config.model_config.hf_text_config
            tp = config.parallel_config.tensor_parallel_size
            logger.info_once(
                "GDN RecoverSSM using AscendC backend (family=A3, state_dtype=bfloat16, hk/hv=%d/%d, order=backward)",
                hf.linear_num_key_heads // tp,
                hf.linear_num_value_heads // tp,
            )

    if ops is None:
        cube_blocks, vector_blocks = _resolve_device_core_limits(pending, device=device)
        contract_kwargs: dict[str, Any] = {}
        if (cube_blocks, vector_blocks) != (DEFAULT_CUBE_BLOCKS, DEFAULT_VECTOR_BLOCKS):
            contract_kwargs["max_cube_blocks"] = cube_blocks
            contract_kwargs["max_vector_blocks"] = vector_blocks
        contract = None if mode == "triton" else resolve_recovery_contract(config, **contract_kwargs)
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
        if ops.needs_exp_a_log:
            from vllm_ascend.attention.gdn import _refresh_recurrent_gate_bias

            _refresh_recurrent_gate_bias(layer)
    return ops


def register_gdn_recoverssm_warmup(
    vllm_config: Any,
    kv_cache_config: Any,
    block_tables: Any,
) -> None:
    """Register reachable TileLang GDN RecoverSSM compile keys with JitWarmupRegistry.

    Called from the model state's ``initialize_kv_cache`` hook while the
    runner's ``jit_warmup_registry`` window is active and packed Mamba pools have
    their final strides.
    """
    del block_tables
    if not uses_tilelang_gdn_recovery(vllm_config):
        return
    from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMLayerCache
    from vllm_ascend.utils import get_mamba_cache_mode

    forward_ctx = vllm_config.compilation_config.static_forward_context
    capacity = int(vllm_config.scheduler_config.max_num_seqs)
    align = get_mamba_cache_mode(vllm_config.cache_config) == "align"
    spec_query_len = int(vllm_config.speculative_config.num_speculative_tokens) + 1

    for group in kv_cache_config.kv_cache_groups:
        gdn_layers = [
            forward_ctx[name]
            for name in group.layer_names
            if name in forward_ctx and getattr(forward_ctx[name], "use_gdn_recoverssm", False)
        ]
        if not gdn_layers:
            continue
        first_layer = gdn_layers[0]
        if not getattr(first_layer, "kv_cache", None):
            continue
        ops = getattr(first_layer, "_gdn_recoverssm_ops", None)
        register_ops = getattr(ops, "register_warmup", None)
        if not callable(register_ops):
            continue
        caches = [GDNRecoverSSMLayerCache.from_layer(layer) for layer in gdn_layers]
        first_cache = caches[0]
        conv_dim_strides = {cache.conv.stride(1) for cache in caches}
        conv_shared_dim_stride = next(iter(conv_dim_strides)) if len(conv_dim_strides) == 1 else None
        conv_history_len = first_cache.conv.shape[2] - (spec_query_len - 1)
        block_size = int(getattr(group.kv_cache_spec, "block_size", 1)) if align else 1
        a_log = getattr(first_layer, "A_log", None)
        dt_bias = getattr(first_layer, "dt_bias", None)
        register_ops(
            a_log_dtype=a_log.dtype if isinstance(a_log, torch.Tensor) else torch.float32,
            dt_bias_dtype=dt_bias.dtype if isinstance(dt_bias, torch.Tensor) else torch.bfloat16,
            checkpoint_stride=tuple(first_cache.checkpoint.stride()),
            replay_stride=tuple(first_cache.replay.stride()),
            conv_dtype=first_cache.conv.dtype,
            conv_channels=int(first_cache.conv.shape[1]),
            conv_history_len=int(conv_history_len),
            conv_shared_dim_stride=conv_shared_dim_stride,
            num_layers=len(gdn_layers),
            capacity=capacity,
            align=align,
            block_sizes=(block_size,) if align else (),
        )
