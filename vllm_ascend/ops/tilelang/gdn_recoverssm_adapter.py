# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared GDN RecoverSSM Verify and Commit operators."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.recoverssm_config import is_qwen4_exp_gdn_model
from vllm_ascend.models.qwen_gdn_recoverssm import is_qwen3_5_moe_gdn_target
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import gdn_recoverssm_commit as _triton_commit
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify as _triton_verify
from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state
from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

if TYPE_CHECKING:
    from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext, GDNRecoverSSMLayerCache
    from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import CommitDescriptors


NULL_BLOCK_ID = 0  # vLLM Mamba reserves block zero as the padding/null page.
# A5 pairs one Cube core with two Vector cores. Only infer a missing counter.
_VECTORS_PER_CUBE = 2


# Each window includes the current token and the MTP drafts.
_SHORT_WINDOWS = (2, 3)
_TILELANG_WINDOWS = (*_SHORT_WINDOWS, 4)


def _use_tilelang(window: int) -> bool:
    if not HAS_TILELANG or window not in _TILELANG_WINDOWS:
        return False
    return get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG)


def uses_tilelang_gdn_recovery(config: Any) -> bool:
    """Check the target model's ReplaySSM configuration before registering TileLang warmup."""
    spec = getattr(config, "speculative_config", None)
    cache = getattr(config, "cache_config", None)
    if spec is None or not getattr(cache, "use_replayssm", False):
        return False
    num_spec = getattr(spec, "num_speculative_tokens", 0) or 0
    window = num_spec + 1
    if is_qwen4_exp_gdn_model(config):
        return _use_tilelang(window)
    if not is_qwen3_5_moe_gdn_target(config):
        return False
    # Qwen3.6-35B opts into the BF16 path explicitly; its HF default is FP32.
    if (
        getattr(spec, "method", None) != "mtp"
        or getattr(config, "num_spec_tokens_for_verification", num_spec) != num_spec
        or config.model_config.dtype != torch.bfloat16
        or cache.mamba_ssm_cache_dtype != "bfloat16"
        or cache.mamba_cache_dtype not in ("auto", "bfloat16")
    ):
        return False
    hf = config.model_config.hf_text_config
    hk, hv = hf.linear_num_key_heads, hf.linear_num_value_heads
    tp = config.parallel_config.tensor_parallel_size
    if min(hk, hv, tp) < 1 or hk % tp or hv % tp or hv % hk:
        return False
    if (hf.linear_key_head_dim, hf.linear_value_head_dim) != (128, 128) or hv // hk > 4:
        return False
    return _use_tilelang(window)


def _gdn_checkpoint_dtype(config: Any) -> torch.dtype:
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        config.model_config.dtype,
        config.cache_config.mamba_cache_dtype,
        config.cache_config.mamba_ssm_cache_dtype,
    )[1]


def _resolve_device_core_limits(device: torch.device) -> tuple[int, int] | None:
    """Read core limits only for an initialized worker device."""
    if device.type != "npu":
        return None
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available() or not npu.is_initialized():
        return None
    index = device.index if device.index is not None else npu.current_device()
    props = npu.get_device_properties(index)
    cube = int(getattr(props, "cube_core_num", 0) or 0)
    vector = int(getattr(props, "vector_core_num", 0) or 0)
    if cube <= 0 and vector <= 0:
        return None
    if cube <= 0:
        cube = max(1, vector // _VECTORS_PER_CUBE)
    if vector <= 0:
        vector = cube * _VECTORS_PER_CUBE
    return cube, vector


def resolve_tilelang_ops(options: dict[str, Any], *, device_index: int = 0):
    if not HAS_TILELANG:
        raise ImportError("The TileLang GDN backend requires TileLang with Ascend support")
    tilelang = import_module("vllm_ascend.ops.tilelang.gdn_recoverssm")
    return tilelang.resolve_tilelang_ops(tilelang.GDNRecoverSSMContract(**options), device_index=device_index)


@lru_cache
def _tilelang_ops(device: torch.device, hk: int, hv: int, state_dtype: torch.dtype, window: int):
    """Bind one model geometry to the operator's device-local JIT cache. Never retain tensors."""
    if state_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("A5 recovery requires BF16 or FP32 checkpoints")
    options: dict[str, Any] = dict(
        local_num_k_heads=hk,
        local_num_v_heads=hv,
        state_dtype="bfloat16" if state_dtype == torch.bfloat16 else "float32",
        spec_query_len=window,
    )
    limits = _resolve_device_core_limits(device)
    if limits is not None:
        options.update(max_cube_blocks=limits[0], max_vector_blocks=limits[1])
    return resolve_tilelang_ops(options, device_index=device.index if device.index is not None else 0)


def _resolve_ops(checkpoint: torch.Tensor, hk: int, window: int):
    """Called only for active GDN recovery. The hardware policy is shared by warmup, Verify and Commit."""
    # Only BF16 short windows have been validated for TileLang Commit.
    if window in _SHORT_WINDOWS and checkpoint.dtype != torch.bfloat16:
        return None
    if not _use_tilelang(window):
        return None
    return _tilelang_ops(checkpoint.device, hk, checkpoint.shape[1], checkpoint.dtype, window)


def register_gdn_warmup(
    vllm_config: Any,
    block_size: int,
    gdn_layers: list[Any],
    caches: tuple[GDNRecoverSSMLayerCache, ...],
    spec_query_len: int,
    conv_history_len: int,
    conv_stride: int | None,
) -> None:
    """Register the actual gate types, convolution strides and page layouts for one group."""
    from vllm_ascend.utils import get_mamba_cache_mode

    hf = vllm_config.model_config.hf_text_config
    tp = vllm_config.parallel_config.tensor_parallel_size
    if tp < 1 or hf.linear_num_key_heads % tp or hf.linear_num_value_heads % tp:
        raise ValueError("A5 recovery TP must divide both GDN head counts")
    expected_heads = (hf.linear_num_key_heads // tp, hf.linear_num_value_heads // tp)
    expected_dtype = _gdn_checkpoint_dtype(vllm_config)
    capacity = int(vllm_config.scheduler_config.max_num_seqs)
    align = get_mamba_cache_mode(vllm_config.cache_config) == "align"
    first_cache = caches[0]
    checkpoint = first_cache.checkpoint
    if (first_cache.num_key_heads, checkpoint.shape[1]) != expected_heads or checkpoint.dtype != expected_dtype:
        raise ValueError("GDN recovery checkpoint does not match the configured heads or state dtype")
    if checkpoint.shape[2:] != (hf.linear_value_head_dim, hf.linear_key_head_dim):
        raise ValueError("GDN recovery checkpoint does not match the configured head dimensions")
    kernels = _resolve_ops(checkpoint, first_cache.num_key_heads, spec_query_len)
    if kernels is None:
        return
    qwen35_target = is_qwen3_5_moe_gdn_target(vllm_config)
    if qwen35_target:
        from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import supports_chunked_verify

        # The opt-in BF16 target uses both accelerated operators. Detect an
        # incompatible physical cache before capture rather than silently
        # warming only the Commit path (or the generic State Commit).
        for cache in caches:
            state = cache.checkpoint
            if (
                state.dtype != torch.bfloat16
                or state.data_ptr() % 32
                or not supports_chunked_verify(
                    spec_query_len,
                    "bfloat16",
                    state.shape[1] // cache.num_key_heads,
                    tuple(state.stride()),
                    state.storage_offset(),
                )
            ):
                raise ValueError(
                    f"Qwen3.6 BF16 Checkpoint does not satisfy the TileLang Chunked Verify layout: "
                    f"stride={state.stride()}, offset={state.storage_offset()}"
                )
            if cache.replay.stride(-1) != 1:
                raise ValueError("Qwen3.6 TileLang SIMD Commit requires contiguous FP32 replay records")
    logger.info_once(
        "GDN RecoverSSM preparing TileLang operators (state_dtype=%s, hk/hv=%d/%d)",
        checkpoint.dtype,
        *expected_heads,
    )
    # Only the operator knows which storage offsets allow Chunked Verify.
    # Keep layer-specific gate dtypes and page pitches in the warmup inputs.
    layouts = dict.fromkeys(
        (
            layer.A_log.dtype,
            layer.dt_bias.dtype,
            tuple(cache.checkpoint.stride()),
            cache.checkpoint.storage_offset(),
            tuple(cache.replay.stride()),
        )
        for layer, cache in zip(gdn_layers, caches)
    )
    for a_log_dtype, dt_bias_dtype, checkpoint_stride, offset, replay_stride in layouts:
        kernels.register_warmup(
            a_log_dtype=a_log_dtype,
            dt_bias_dtype=dt_bias_dtype,
            checkpoint_stride=checkpoint_stride,
            checkpoint_offset=offset,
            replay_stride=replay_stride,
            conv_dtype=first_cache.conv.dtype,
            conv_channels=int(first_cache.conv.shape[1]),
            conv_history_len=int(conv_history_len),
            conv_shared_dim_stride=conv_stride,
            num_layers=len(gdn_layers),
            capacity=capacity,
            align=align,
            block_sizes=(block_size,) if align else (),
            zero_output_padding=qwen35_target,
        )

    # Keep the regular fallback registrations above. The optional fast path
    # needs one extra packed (64, 1) gate layout and two Triton kernels.
    if qwen35_target and spec_query_len == 4 and tp == 1:
        for layer, cache in zip(gdn_layers, caches):
            if getattr(layer, "use_mega_gdn_v4", False):
                from vllm_ascend.ops.triton.gdn.mega_gdn_v4 import warmup

                warmup(
                    cache.source_conv, cache.checkpoint, cache.replay, layer.A_log, layer.dt_bias, layer.norm, kernels
                )


def _triton_recurrent_verify(A_log, a, b, dt_bias, q, k, v, **kwargs):
    # Packed token rows already have dense heads. Only materialize unusual
    # views that the Triton kernel cannot read directly.
    def dense_heads(tensor):
        if tensor.stride()[-2:] == (tensor.shape[-1], 1):
            return tensor
        return tensor.clone(memory_format=torch.contiguous_format)

    return _triton_verify(
        A_log.contiguous(),
        a if a.stride(-1) == 1 else a.contiguous(),
        b if b.stride(-1) == 1 else b.contiguous(),
        dt_bias.contiguous(),
        dense_heads(q),
        dense_heads(k),
        dense_heads(v),
        **kwargs,
    )


def gdn_recoverssm_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    use_tilelang: bool,
    out: torch.Tensor | None = None,
    zero_output_padding: bool = False,
) -> torch.Tensor:
    """Verify strided Q/K/V, reusing a compatible optional output buffer."""
    kernels = _resolve_ops(checkpoint_state, q.shape[2], spec_query_len) if use_tilelang else None
    if out is not None and (out.shape != v.shape or out.dtype != v.dtype or not out.is_contiguous()):
        out = None
    verify_options: dict[str, Any] = {}
    if kernels is not None and kernels.can_use_chunked_verify(q, k, checkpoint_state, spec_query_len):
        verify = kernels.verify
        if zero_output_padding and out is None:
            verify_options["zero_output_padding"] = True
    else:
        verify = _triton_recurrent_verify
        if out is None and kernels is not None:
            # Match the zero padding of a newly allocated Chunked output.
            out = torch.zeros_like(v, memory_format=torch.contiguous_format)
    return verify(
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        checkpoint_state=checkpoint_state,
        replay_cache=replay_cache,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        spec_query_len=spec_query_len,
        scale=scale,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        out=out,
        **verify_options,
    )


def prepare_gdn_commit(context: GDNRecoverSSMCommitContext, config: Any) -> CommitDescriptors | None:
    """Prepare layout data once without binding a kernel to the group."""
    cache = context.layer_caches[0]
    kernels = (
        _resolve_ops(cache.checkpoint, cache.num_key_heads, context.spec_query_len)
        if uses_tilelang_gdn_recovery(config)
        else None
    )
    if kernels is None:
        if cache.checkpoint.device.type == "npu":
            init_device_properties_triton()
        return None
    return kernels.prepare_commit(
        plan=context.commit_plan.storage,
        state_table=context._state_commit_cache_address_stride_table,
        conv_table=context._conv_cache_address_stride_table,
        checkpoint=cache.checkpoint,
        replay=cache.replay,
        conv=cache.conv,
        window=context.spec_query_len,
        history=context.conv_history_len,
        conv_dim_stride=context.conv_shared_dim_stride,
    )


def gdn_recoverssm_commit(
    context: GDNRecoverSSMCommitContext,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    request_indices: torch.Tensor | None,
    block_table: torch.Tensor | None,
    num_computed_tokens: torch.Tensor | None,
    mamba_block_size: int | None,
    commit_conv: bool,
) -> None:
    """Commit one scheduled group using the same sampler and alignment metadata."""
    reference = context.layer_caches[0]
    if context.commit_layout is not None:
        kernels = _resolve_ops(reference.checkpoint, reference.num_key_heads, context.spec_query_len)
        if kernels is None:
            raise RuntimeError("GDN backend changed after cache preparation")
        kernels.commit(
            context.commit_layout,
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            mapping=request_indices,
            table=block_table,
            computed=num_computed_tokens,
            block_size=mamba_block_size,
            commit_conv=commit_conv,
        )
        return
    plan = context.commit_plan
    align_mode = block_table is not None
    # 1. Resolve accepted lengths and both destinations once per request.
    prepare_commit_plan(
        num_accepted_tokens,
        state_indices,
        query_start_loc,
        plan.commit_lens,
        plan.state_commit_lens,
        plan.boundary_commit_lens,
        plan.final_state_indices,
        plan.boundary_state_indices,
        plan.boundary_recovery_lens,
        spec_query_len=context.spec_query_len,
        null_block_id=NULL_BLOCK_ID,
        request_indices=request_indices,
        block_table=block_table,
        num_computed_tokens=num_computed_tokens,
        mamba_block_size=mamba_block_size,
    )
    # 2. Copy final and optional boundary convolution histories.
    if commit_conv:
        compact_conv_state(
            reference.conv,
            context._conv_cache_address_stride_table[0],
            context._conv_cache_address_stride_table[1],
            context._conv_cache_address_stride_table[2],
            context._conv_cache_address_stride_table[3],
            state_indices,
            plan.commit_lens,
            plan.final_state_indices,
            plan.boundary_state_indices,
            plan.boundary_recovery_lens,
            conv_history_len=context.conv_history_len,
            align_mode=align_mode,
            dim_stride=context.conv_shared_dim_stride,
            null_block_id=NULL_BLOCK_ID,
        )
    # 3. Compose accepted records backwards, then merge the checkpoint.
    _triton_commit(
        reference.checkpoint,
        reference.replay,
        context._state_commit_cache_address_stride_table,
        state_indices,
        plan.commit_lens,
        plan.final_state_indices,
        plan.boundary_state_indices,
        plan.boundary_recovery_lens,
        spec_query_len=context.spec_query_len,
        align_mode=align_mode,
    )
