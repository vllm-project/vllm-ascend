# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""48-AIV persistent Triton kernel fusing MoE w13 LoRA, SwiGLU, and dynamic INT8 quant."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_PERSISTENT_AIV_CORES = 48
_SUPPORTED_W13_RANKS = (1, 2, 4, 8, 16)
_FUSED_W13_MAX_INTER_SIZE = 2048
_FUSED_W13_MAX_INTER_RANK_ELEMS = 16384
_FUSED_W13_MAX_LOCAL_EXPERTS = 512


def _next_pow2(value: int) -> int:
    return 1 << (max(value, 1) - 1).bit_length()


def _select_w13_block_h(rank: int, shared_a: bool) -> int:
    return 256 if (not shared_a and rank > 8) else 512


def _check_w13_triton_device() -> None:
    if not HAS_TRITON:
        raise RuntimeError("moe_lora_w13_fused_swiglu_quant requires triton-ascend.")
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        raise RuntimeError("moe_lora_w13_fused_swiglu_quant is only supported on Atlas A2/A3.")


if HAS_TRITON:
    from vllm.model_executor.warmup.jit_warmup import kernel_launcher
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        LaunchSpec,
        TritonWarmupTensor,
    )

    from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

    @triton.jit(
        do_not_specialize=[
            "num_rows",
            "hidden_size",
            "inter_size",
            "num_a_slots",
            "num_b_slots",
            "a_slot_stride",
            "b0_slot_stride",
            "b1_slot_stride",
            "swiglu_limit",
        ]
    )
    def _moe_lora_w13_fused_swiglu_quant_kernel(
        x_ptr,
        gate_up_ptr,
        a0_ptr,
        a1_ptr,
        b0_ptr,
        b1_ptr,
        shrink_idx_ptr,
        expand_idx_ptr,
        group_list_ptr,
        act_out_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        hidden_size,
        inter_size,
        num_a_slots,
        num_b_slots,
        a_slot_stride,
        b0_slot_stride,
        b1_slot_stride,
        swiglu_limit,
        RANK: tl.constexpr,
        SHARED_A: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-launch persistent 48-AIV w13 LoRA shrink + expand + SwiGLU + dynamic INT8 quant.

        Computes:
          1. s0 = x @ A0^T (and s1 = x @ A1^T when not SHARED_A; else s1 = s0) in FP32.
          2. gate = cast(gate_base + s0 @ B0^T, gate_up_dtype),
             up   = cast(up_base   + s1 @ B1^T, gate_up_dtype) without writing gate_up to HBM.
          3. act  = cast(SwiGLU(gate, up), act_dtype) -> stored to act_out for W2 LoRA.
          4. Per-row symmetric dynamic INT8 quantization in UB -> stored to q_out & scale_out.
        """
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))

        hidden_i64 = tl.cast(hidden_size, tl.int64)
        inter_i64 = tl.cast(inter_size, tl.int64)
        full_width = inter_i64 * 2
        num_a_slots_i64 = tl.cast(num_a_slots, tl.int64)
        num_b_slots_i64 = tl.cast(num_b_slots, tl.int64)
        a_stride_i64 = tl.cast(a_slot_stride, tl.int64)
        b0_stride_i64 = tl.cast(b0_slot_stride, tl.int64)
        b1_stride_i64 = tl.cast(b1_slot_stride, tl.int64)
        col_i64 = tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = col_i64 < inter_i64
        r_offs = tl.arange(0, RANK).to(tl.int64)
        h_lane_i64 = tl.arange(0, BLOCK_H).to(tl.int64)

        row_i64 = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while row_i64 < active_rows_i64:
            slot_a = tl.load(shrink_idx_ptr + row_i64).to(tl.int64)
            slot_b = tl.load(expand_idx_ptr + row_i64).to(tl.int64)
            has_lora = (slot_a >= 0) & (slot_a < num_a_slots_i64) & (slot_b >= 0) & (slot_b < num_b_slots_i64)
            s0 = tl.zeros((RANK,), dtype=tl.float32)
            s1 = tl.zeros((RANK,), dtype=tl.float32)
            if has_lora:
                acc0 = tl.zeros((RANK, BLOCK_H), dtype=tl.float32)
                if not SHARED_A:
                    acc1 = tl.zeros((RANK, BLOCK_H), dtype=tl.float32)
                a_base = slot_a * a_stride_i64
                h_start = tl.cast(0, tl.int64)
                while h_start < hidden_i64:
                    h_offs = h_start + h_lane_i64
                    h_mask = h_offs < hidden_i64
                    xv = tl.load(x_ptr + row_i64 * hidden_i64 + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    wa0 = tl.load(
                        a0_ptr + a_base + r_offs[:, None] * hidden_i64 + h_offs[None, :],
                        mask=h_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc0 += wa0 * xv[None, :]
                    if not SHARED_A:
                        wa1 = tl.load(
                            a1_ptr + a_base + r_offs[:, None] * hidden_i64 + h_offs[None, :],
                            mask=h_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc1 += wa1 * xv[None, :]
                    h_start += BLOCK_H
                s0 = tl.sum(acc0, axis=1)
                if SHARED_A:
                    s1 = s0
                else:
                    s1 = tl.sum(acc1, axis=1)

            # Load gate & up after shrink finishes so peak live UB stays well within 192 KiB.
            gate = tl.load(gate_up_ptr + row_i64 * full_width + col_i64, mask=col_mask, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_i64 * full_width + inter_i64 + col_i64, mask=col_mask, other=0.0).to(
                tl.float32
            )
            if has_lora:
                b_col_offs = col_i64[:, None] * RANK + r_offs[None, :]
                wb0 = tl.load(b0_ptr + slot_b * b0_stride_i64 + b_col_offs, mask=col_mask[:, None], other=0.0).to(
                    tl.float32
                )
                gate = (gate + tl.sum(wb0 * s0[None, :], axis=1)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
                wb1 = tl.load(b1_ptr + slot_b * b1_stride_i64 + b_col_offs, mask=col_mask[:, None], other=0.0).to(
                    tl.float32
                )
                up = (up + tl.sum(wb1 * s1[None, :], axis=1)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)

            if HAS_LIMIT:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
            act_cast = (gate * tl.sigmoid(gate) * up).to(act_out_ptr.dtype.element_ty)
            tl.store(act_out_ptr + row_i64 * inter_i64 + col_i64, act_cast, mask=col_mask)

            act_vals = tl.where(col_mask, act_cast.to(tl.float32), 0.0)
            row_max = tl.max(tl.abs(act_vals), axis=0)
            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_i64, scale)

            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(act_vals, divisor))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_i64 * inter_i64 + col_i64, q, mask=col_mask)
            row_i64 += step

    class MoeLoraW13FusedKernel(AscendTritonJitKernel["MoeLoraW13FusedKernel.CompileKey"]):
        """Ascend JIT warmup owner for ``_moe_lora_w13_fused_swiglu_quant_kernel``."""

        kernel = _moe_lora_w13_fused_swiglu_quant_kernel
        bind_launch_inputs = False

        @dataclass(frozen=True)
        class CompileKey:
            dtype: torch.dtype
            group_list_dtype: torch.dtype
            rank: int
            shared_a: bool
            has_limit: bool
            num_local_experts: int
            group_list_pad: int
            group_list_is_cumsum: bool
            block_h: int
            block_d: int

        def dispatch(
            self,
            *,
            dtype: torch.dtype,
            group_list_dtype: torch.dtype,
            rank: int,
            shared_a: bool,
            has_limit: bool,
            num_local_experts: int,
            group_list_type: int,
            inter_size: int,
        ) -> CompileKey:
            return self.CompileKey(
                dtype=dtype,
                group_list_dtype=group_list_dtype,
                rank=rank,
                shared_a=shared_a,
                has_limit=has_limit,
                num_local_experts=num_local_experts,
                group_list_pad=_next_pow2(num_local_experts),
                group_list_is_cumsum=group_list_type == 0,
                block_h=_select_w13_block_h(rank, shared_a),
                block_d=max(64, _next_pow2(inter_size)),
            )

        def get_warmup_keys(
            self,
            *,
            dtype: torch.dtype,
            inter_size: int,
            num_local_experts: int,
            ranks: tuple[int, ...],
            shared_a_variants: tuple[bool, ...] = (True, False),
            has_limit_variants: tuple[bool, ...] = (False, True),
            group_list_types: tuple[int, ...] = (0, 1),
            group_list_dtypes: tuple[torch.dtype, ...] = (torch.int32, torch.int64),
        ) -> list[CompileKey]:
            block_d = max(64, _next_pow2(inter_size))
            valid_ranks = tuple(
                r for r in ranks if r in _SUPPORTED_W13_RANKS and block_d * r <= _FUSED_W13_MAX_INTER_RANK_ELEMS
            )
            if not valid_ranks:
                return []
            return self._trace_dispatch(self.dispatch)(
                dtype=dtype,
                group_list_dtype=group_list_dtypes,
                rank=valid_ranks,
                shared_a=shared_a_variants,
                has_limit=has_limit_variants,
                num_local_experts=num_local_experts,
                group_list_type=group_list_types,
                inter_size=inter_size,
            )

        def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
            act_t = TritonWarmupTensor(compile_key.dtype)
            idx_t = TritonWarmupTensor(torch.int64)
            gl_t = TritonWarmupTensor(compile_key.group_list_dtype)
            q_t = TritonWarmupTensor(torch.int8)
            scale_t = TritonWarmupTensor(torch.float32)
            return dict(
                hidden_states=act_t,
                gate_up_out=act_t,
                w13_a0=act_t,
                w13_a1=act_t,
                w13_b0=act_t,
                w13_b1=act_t,
                shrink_idx=idx_t,
                expand_idx=idx_t,
                group_list=gl_t,
                act_out=act_t,
                q_out=q_t,
                scale_out=scale_t,
                num_rows=1,
                hidden_size=compile_key.block_h,
                inter_size=compile_key.block_d,
                num_a_slots=compile_key.num_local_experts,
                num_b_slots=compile_key.num_local_experts,
                a_slot_stride=compile_key.rank * compile_key.block_h,
                b0_slot_stride=compile_key.block_d * compile_key.rank,
                b1_slot_stride=compile_key.block_d * compile_key.rank,
                swiglu_limit=7.0 if compile_key.has_limit else 0.0,
                rank=compile_key.rank,
                shared_a=compile_key.shared_a,
                has_limit=compile_key.has_limit,
                num_local_experts=compile_key.num_local_experts,
                group_list_pad=compile_key.group_list_pad,
                group_list_is_cumsum=compile_key.group_list_is_cumsum,
                block_h=compile_key.block_h,
                block_d=compile_key.block_d,
            )

        @kernel_launcher
        def __call__(
            self,
            hidden_states,
            gate_up_out,
            w13_a0,
            w13_a1,
            w13_b0,
            w13_b1,
            shrink_idx,
            expand_idx,
            group_list,
            act_out,
            q_out,
            scale_out,
            num_rows: int,
            hidden_size: int,
            inter_size: int,
            num_a_slots: int,
            num_b_slots: int,
            a_slot_stride: int,
            b0_slot_stride: int,
            b1_slot_stride: int,
            swiglu_limit: float,
            rank: int,
            shared_a: bool,
            has_limit: bool,
            num_local_experts: int,
            group_list_pad: int,
            group_list_is_cumsum: bool,
            block_h: int,
            block_d: int,
        ) -> LaunchSpec:
            return (min(num_rows, _PERSISTENT_AIV_CORES),), dict(
                x_ptr=hidden_states,
                gate_up_ptr=gate_up_out,
                a0_ptr=w13_a0,
                a1_ptr=w13_a1,
                b0_ptr=w13_b0,
                b1_ptr=w13_b1,
                shrink_idx_ptr=shrink_idx,
                expand_idx_ptr=expand_idx,
                group_list_ptr=group_list,
                act_out_ptr=act_out,
                q_out_ptr=q_out,
                scale_out_ptr=scale_out,
                num_rows=num_rows,
                hidden_size=hidden_size,
                inter_size=inter_size,
                num_a_slots=num_a_slots,
                num_b_slots=num_b_slots,
                a_slot_stride=a_slot_stride,
                b0_slot_stride=b0_slot_stride,
                b1_slot_stride=b1_slot_stride,
                swiglu_limit=swiglu_limit,
                RANK=rank,
                SHARED_A=shared_a,
                HAS_LIMIT=has_limit,
                NUM_LOCAL_EXPERTS=num_local_experts,
                GROUP_LIST_PAD=group_list_pad,
                GROUP_LIST_IS_CUMSUM=group_list_is_cumsum,
                BLOCK_H=block_h,
                BLOCK_D=block_d,
            )

    _MOE_LORA_W13_KERNEL: MoeLoraW13FusedKernel | None = MoeLoraW13FusedKernel()
else:
    _MOE_LORA_W13_KERNEL = None


def register_moe_lora_w13_warmup(
    *,
    dtype: torch.dtype,
    inter_size: int,
    num_local_experts: int,
    ranks: Iterable[int],
    shared_a_variants: tuple[bool, ...] = (True, False),
    has_limit_variants: tuple[bool, ...] = (False, True),
    group_list_types: tuple[int, ...] = (0, 1),
    group_list_dtypes: tuple[torch.dtype, ...] = (torch.int32, torch.int64),
) -> int:
    """Register ``MoeLoraW13FusedKernel`` warmup keys into the active ``JitWarmupRegistry``."""
    if _MOE_LORA_W13_KERNEL is None:
        return 0
    if dtype not in (torch.bfloat16, torch.float16):
        return 0
    if not (0 < inter_size <= _FUSED_W13_MAX_INTER_SIZE):
        return 0
    if not (0 < num_local_experts <= _FUSED_W13_MAX_LOCAL_EXPERTS):
        return 0
    block_d = max(64, _next_pow2(inter_size))
    valid_ranks = tuple(
        sorted(
            {
                int(r)
                for r in ranks
                if int(r) in _SUPPORTED_W13_RANKS and block_d * int(r) <= _FUSED_W13_MAX_INTER_RANK_ELEMS
            }
        )
    )
    if not valid_ranks:
        return 0
    _MOE_LORA_W13_KERNEL.register_warmup(
        dtype=dtype,
        inter_size=inter_size,
        num_local_experts=num_local_experts,
        ranks=valid_ranks,
        shared_a_variants=shared_a_variants,
        has_limit_variants=has_limit_variants,
        group_list_types=group_list_types,
        group_list_dtypes=group_list_dtypes,
    )
    return 1


def register_moe_lora_w13_warmup_from_runner(runner: Any) -> int:
    """Discover wrapped quantized MoE LoRA layers on ``runner`` and register W13 warmup keys."""
    if _MOE_LORA_W13_KERNEL is None:
        return 0
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        return 0
    vllm_config = getattr(runner, "vllm_config", None)
    lora_config = getattr(vllm_config, "lora_config", None)
    if lora_config is None:
        return 0
    model = getattr(runner, "model", None)
    if model is None or not callable(getattr(model, "modules", None)):
        return 0

    max_rank = int(getattr(lora_config, "max_lora_rank", 0) or 0)
    ranks = tuple(r for r in _SUPPORTED_W13_RANKS if r <= max_rank)
    if not ranks:
        return 0
    default_dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", torch.bfloat16)

    seen: set[tuple[torch.dtype, int, int, bool]] = set()
    registered = 0
    for module in model.modules():
        lora_ctx = getattr(module, "_ascend_moe_lora_context", None)
        if lora_ctx is None:
            continue
        w13_a = getattr(lora_ctx, "w13_lora_a_stacked", None)
        w13_b = getattr(lora_ctx, "w13_lora_b_stacked", None)
        if not (
            isinstance(w13_a, tuple) and isinstance(w13_b, tuple) and len(w13_a) in (1, 2) and len(w13_b) == len(w13_a)
        ):
            continue
        num_local_experts = int(getattr(module, "local_num_experts", 0) or w13_b[0].shape[1])
        inter_size = int(w13_b[0].shape[-2] // 2) if len(w13_b) == 1 else int(w13_b[0].shape[-2])
        dtype = w13_a[0].dtype if isinstance(w13_a[0], torch.Tensor) else default_dtype
        moe_config = getattr(module, "moe_config", None)
        swiglu_limit = getattr(moe_config, "swiglu_limit", None)
        if swiglu_limit is None:
            swiglu_limit = getattr(module, "swiglu_limit", 0.0)
        has_limit = float(swiglu_limit or 0.0) > 0.0
        key = (dtype, inter_size, num_local_experts, has_limit)
        if key in seen:
            continue
        seen.add(key)
        registered += register_moe_lora_w13_warmup(
            dtype=dtype,
            inter_size=inter_size,
            num_local_experts=num_local_experts,
            ranks=ranks,
            has_limit_variants=(False, True) if has_limit else (False,),
        )
    return registered


def moe_lora_w13_fused_swiglu_quant(
    hidden_states: torch.Tensor,
    gate_up_out: torch.Tensor,
    w13_a0: torch.Tensor,
    w13_a1: torch.Tensor,
    w13_b0: torch.Tensor,
    w13_b1: torch.Tensor,
    shrink_idx: torch.Tensor,
    expand_idx: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    swiglu_limit: float,
    shared_a: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 1-launch 48-AIV w13 LoRA shrink+expand + SwiGLU + dynamic INT8 quant."""
    _check_w13_triton_device()
    if hidden_states.ndim != 2 or gate_up_out.ndim != 2:
        raise ValueError("hidden_states and gate_up_out must be 2D tensors.")
    if not (hidden_states.is_contiguous() and gate_up_out.is_contiguous()):
        raise ValueError("hidden_states and gate_up_out must be contiguous.")
    if hidden_states.device.type != "npu":
        raise ValueError(f"hidden_states must be on NPU, got {hidden_states.device}.")
    if hidden_states.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"hidden_states must be bfloat16 or float16, got {hidden_states.dtype}.")
    if gate_up_out.dtype != hidden_states.dtype:
        raise ValueError(f"gate_up_out dtype {gate_up_out.dtype} must match hidden_states dtype {hidden_states.dtype}.")
    num_rows, hidden_size = hidden_states.shape
    full_width = gate_up_out.shape[1]
    if gate_up_out.shape[0] != num_rows or (full_width & 1) != 0:
        raise ValueError(f"Invalid gate_up_out shape {tuple(gate_up_out.shape)} for num_rows={num_rows}.")
    inter_size = full_width // 2
    if inter_size <= 0 or inter_size > _FUSED_W13_MAX_INTER_SIZE:
        raise ValueError(f"inter_size must be in [1, {_FUSED_W13_MAX_INTER_SIZE}], got {inter_size}.")
    if group_list.ndim != 1 or not group_list.is_contiguous() or group_list.dtype not in (torch.int32, torch.int64):
        raise ValueError("group_list must be a contiguous 1D int32/int64 tensor.")
    if shrink_idx.ndim != 1 or expand_idx.ndim != 1 or shrink_idx.numel() != num_rows or expand_idx.numel() != num_rows:
        raise ValueError("shrink_idx and expand_idx must be 1D tensors matching num_rows.")
    if not (shrink_idx.is_contiguous() and expand_idx.is_contiguous()):
        raise ValueError("shrink_idx and expand_idx must be contiguous.")
    if shrink_idx.dtype != torch.int64 or expand_idx.dtype != torch.int64:
        raise ValueError("shrink_idx and expand_idx must have dtype int64.")
    for name, tensor in (
        ("gate_up_out", gate_up_out),
        ("w13_a0", w13_a0),
        ("w13_a1", w13_a1),
        ("w13_b0", w13_b0),
        ("w13_b1", w13_b1),
        ("shrink_idx", shrink_idx),
        ("expand_idx", expand_idx),
        ("group_list", group_list),
    ):
        if tensor.device != hidden_states.device:
            raise ValueError(f"{name} must be on {hidden_states.device}, got {tensor.device}.")
    num_local_experts = int(group_list.numel())
    if num_local_experts <= 0 or num_local_experts > _FUSED_W13_MAX_LOCAL_EXPERTS:
        raise ValueError(f"group_list numel must be in [1, {_FUSED_W13_MAX_LOCAL_EXPERTS}], got {num_local_experts}.")
    if group_list_type not in (0, 1):
        raise ValueError(f"group_list_type must be 0 or 1, got {group_list_type}.")

    if w13_a0.ndim != 3 or w13_a1.ndim != 3 or w13_b0.ndim != 3 or w13_b1.ndim != 3:
        raise ValueError("w13 LoRA weight stacks must be 3D tensors.")
    if w13_a0.dtype != hidden_states.dtype or w13_a1.dtype != hidden_states.dtype:
        raise ValueError("w13_a0 and w13_a1 dtypes must match hidden_states.")
    if w13_b0.dtype != gate_up_out.dtype or w13_b1.dtype != gate_up_out.dtype:
        raise ValueError("w13_b0 and w13_b1 dtypes must match gate_up_out.")
    rank = int(w13_a0.shape[-2])
    if rank not in _SUPPORTED_W13_RANKS:
        raise ValueError(f"Unsupported w13 LoRA rank {rank}; expected one of {_SUPPORTED_W13_RANKS}.")
    if w13_a0.shape[-1] != hidden_size or w13_a1.shape[-1] != hidden_size or w13_a1.shape[-2] != rank:
        raise ValueError("w13_a0/w13_a1 shapes must match (slots, rank, hidden_size).")
    if w13_b0.shape[-2:] != (inter_size, rank) or w13_b1.shape[-2:] != (inter_size, rank):
        raise ValueError("w13_b0/w13_b1 shapes must match (slots, inter_size, rank).")
    block_d = max(64, _next_pow2(inter_size))
    if block_d * rank > _FUSED_W13_MAX_INTER_RANK_ELEMS:
        raise ValueError(f"BLOCK_D * rank ({block_d} * {rank}) exceeds UB budget {_FUSED_W13_MAX_INTER_RANK_ELEMS}.")

    act_out = torch.empty((num_rows, inter_size), dtype=gate_up_out.dtype, device=gate_up_out.device)
    q_out = torch.empty((num_rows, inter_size), dtype=torch.int8, device=gate_up_out.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=gate_up_out.device)
    if num_rows == 0:
        return act_out, q_out, scale_out

    assert _MOE_LORA_W13_KERNEL is not None
    _MOE_LORA_W13_KERNEL(
        hidden_states=hidden_states,
        gate_up_out=gate_up_out,
        w13_a0=w13_a0,
        w13_a1=w13_a1,
        w13_b0=w13_b0,
        w13_b1=w13_b1,
        shrink_idx=shrink_idx,
        expand_idx=expand_idx,
        group_list=group_list,
        act_out=act_out,
        q_out=q_out,
        scale_out=scale_out,
        num_rows=num_rows,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_a_slots=int(w13_a0.shape[0]),
        num_b_slots=int(w13_b0.shape[0]),
        a_slot_stride=int(w13_a0.stride(0)),
        b0_slot_stride=int(w13_b0.stride(0)),
        b1_slot_stride=int(w13_b1.stride(0)),
        swiglu_limit=float(swiglu_limit),
        rank=rank,
        shared_a=shared_a,
        has_limit=swiglu_limit > 0.0,
        num_local_experts=num_local_experts,
        group_list_pad=_next_pow2(num_local_experts),
        group_list_is_cumsum=group_list_type == 0,
        block_h=_select_w13_block_h(rank, shared_a),
        block_d=block_d,
    )
    return act_out, q_out, scale_out


def _moe_lora_w13_fused_swiglu_quant_fake(
    hidden_states: torch.Tensor,
    gate_up_out: torch.Tensor,
    w13_a0: torch.Tensor,
    w13_a1: torch.Tensor,
    w13_b0: torch.Tensor,
    w13_b1: torch.Tensor,
    shrink_idx: torch.Tensor,
    expand_idx: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    swiglu_limit: float,
    shared_a: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w13_a0, w13_a1, w13_b0, w13_b1, shrink_idx, expand_idx, group_list, group_list_type, swiglu_limit, shared_a
    num_rows = hidden_states.shape[0]
    inter_size = gate_up_out.shape[1] // 2
    act_out = torch.empty((num_rows, inter_size), dtype=gate_up_out.dtype, device=gate_up_out.device)
    q_out = torch.empty((num_rows, inter_size), dtype=torch.int8, device=gate_up_out.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=gate_up_out.device)
    return act_out, q_out, scale_out


direct_register_custom_op(
    op_name="moe_lora_w13_fused_swiglu_quant",
    op_func=moe_lora_w13_fused_swiglu_quant,
    fake_impl=_moe_lora_w13_fused_swiglu_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
