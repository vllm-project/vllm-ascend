# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card NPU E2E test for 48-AIV fused MoE w13 LoRA + SwiGLU + dynamic INT8 quant."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.triton_utils import HAS_TRITON, triton

from vllm_ascend.ops.triton import moe_lora_w13
from vllm_ascend.ops.triton.moe_lora_w13 import register_moe_lora_w13_warmup
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_NPU: Any = getattr(torch, "npu", None)

pytestmark = pytest.mark.skipif(
    not HAS_TRITON
    or _NPU is None
    or not _NPU.is_available()
    or get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Atlas A2/A3 NPU with triton-ascend",
)


def _clear_triton_jit_cache(jit_fn: Any) -> None:
    """Clear in-process Triton JIT caches so warmup truly exercises cold compilation."""
    for attr in ("device_caches", "cache"):
        cache_obj = getattr(jit_fn, attr, None)
        if isinstance(cache_obj, dict):
            cache_obj.clear()


def _golden_w13_swiglu_quant(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    shrink_idx: torch.Tensor,
    expand_idx: torch.Tensor,
    active_rows: int,
    swiglu_limit: float,
    shared_a: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_rows, full_width = gate_up.shape
    inter_size = full_width // 2
    act_ref = torch.zeros((num_rows, inter_size), dtype=gate_up.dtype, device=gate_up.device)
    q_ref = torch.zeros((num_rows, inter_size), dtype=torch.int8, device=gate_up.device)
    s_ref = torch.zeros((num_rows,), dtype=torch.float32, device=gate_up.device)
    for row in range(active_rows):
        sa = int(shrink_idx[row].item())
        sb = int(expand_idx[row].item())
        gate = gate_up[row, :inter_size].float()
        up = gate_up[row, inter_size:].float()
        if sa >= 0 and sb >= 0:
            xv = x[row].float()
            s0 = a0[sa].float() @ xv
            s1 = s0 if shared_a else (a1[sa].float() @ xv)
            gate = (gate + b0[sb].float() @ s0).to(gate_up.dtype).float()
            up = (up + b1[sb].float() @ s1).to(gate_up.dtype).float()
        if swiglu_limit > 0.0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        act = (gate * torch.sigmoid(gate) * up).to(gate_up.dtype)
        act_ref[row] = act
        af = act.float()
        scale = af.abs().max() / 127.0
        s_ref[row] = scale
        div = scale if scale > 0 else torch.tensor(1.0, device=x.device)
        q_ref[row] = torch.round(af / div).clamp(-127, 127).to(torch.int8)
    return act_ref, q_ref, s_ref


def test_moe_lora_w13_triton_warmup_accuracy_and_npugraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cold-cache JitWarmupRegistry pre-compilation (0 runtime compiles), golden parity, and NPUGraph replay."""
    # DeepSeek-V4.1 routed-expert geometry: H=7168, I=2048, r=8, 48 local experts/rank, 2 adapters.
    hidden_size, inter_size, rank, num_experts, num_adapters = 7168, 2048, 8, 48, 2
    num_slots = num_adapters * num_experts
    num_rows, active_rows = 64, 48

    _clear_triton_jit_cache(getattr(moe_lora_w13, "_moe_lora_w13_fused_swiglu_quant_kernel", None))

    registry = JitWarmupRegistry(None)
    with registry.activate():
        registered = register_moe_lora_w13_warmup(
            dtype=torch.bfloat16,
            inter_size=inter_size,
            num_local_experts=num_experts,
            ranks=(rank,),
            shared_a_variants=(True, False),
            has_limit_variants=(False, True),
            group_list_types=(0, 1),
            group_list_dtypes=(torch.int32,),
        )
    assert registered == 1
    registry.warmup()

    compile_count = 0
    orig_compile = triton.compile

    def _counting_compile(*args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(triton, "compile", _counting_compile)

    torch.manual_seed(42)
    # Capture NPUGraph replay for both SHARED_A=True (1-slice 3D) & False, gl_type=0 & 1, limit=0.0 & 7.0.
    graph_cases: list[tuple[bool, int, float, tuple[torch.Tensor, ...]]] = []
    for shared_a in (True, False):
        for gl_type in (0, 1):
            for swiglu_limit in (0.0, 7.0):
                x = (torch.randn(num_rows, hidden_size, dtype=torch.bfloat16) * 0.5).to("npu").contiguous()
                gate_up = (torch.randn(num_rows, 2 * inter_size, dtype=torch.bfloat16) * 0.5).to("npu").contiguous()
                a0 = (torch.randn(num_slots, rank, hidden_size, dtype=torch.bfloat16) * 0.02).to("npu").contiguous()
                a1 = (
                    a0
                    if shared_a
                    else (torch.randn(num_slots, rank, hidden_size, dtype=torch.bfloat16) * 0.02).to("npu").contiguous()
                )
                if shared_a:
                    b_full = (
                        (torch.randn(num_slots, 2 * inter_size, rank, dtype=torch.bfloat16) * 0.02)
                        .to("npu")
                        .contiguous()
                    )
                    b0, b1 = b_full[:, :inter_size, :], b_full[:, inter_size:, :]
                else:
                    b0 = (torch.randn(num_slots, inter_size, rank, dtype=torch.bfloat16) * 0.02).to("npu").contiguous()
                    b1 = (torch.randn(num_slots, inter_size, rank, dtype=torch.bfloat16) * 0.02).to("npu").contiguous()

                # Combine multi-adapter slots (adapter 0 & adapter 1) + expert offsets + inactive (-1) rows.
                expert_ids = torch.arange(num_rows, dtype=torch.int64) % num_experts
                adapter_ids = (torch.arange(num_rows, dtype=torch.int64) // 16) % num_adapters
                idx = (adapter_ids * num_experts + expert_ids).to("npu")
                idx[32:40] = -1
                counts = torch.zeros(num_experts, dtype=torch.int32, device="npu")
                counts[:active_rows] = 1
                gl = counts.cumsum(0).to(torch.int32) if gl_type == 0 else counts

                act, q, sc = torch.ops.vllm.moe_lora_w13_fused_swiglu_quant(
                    x, gate_up, a0, a1, b0, b1, idx, idx, gl, gl_type, swiglu_limit, shared_a
                )
                _NPU.synchronize()
                act_ref, q_ref, sc_ref = _golden_w13_swiglu_quant(
                    x, gate_up, a0, a1, b0, b1, idx, idx, active_rows, swiglu_limit, shared_a
                )
                act_cos = F.cosine_similarity(
                    act[:active_rows].float().flatten(), act_ref[:active_rows].float().flatten(), dim=0
                ).item()
                dq_got = q[:active_rows].float() * sc[:active_rows, None]
                dq_ref = q_ref[:active_rows].float() * sc_ref[:active_rows, None]
                dq_cos = F.cosine_similarity(dq_got.flatten(), dq_ref.flatten(), dim=0).item()
                assert act_cos >= 0.9999
                assert dq_cos >= 0.9999
                assert not torch.isnan(act[:active_rows]).any()
                assert not torch.isnan(sc[:active_rows]).any()

                if (shared_a and gl_type == 0) or (not shared_a and gl_type == 1):
                    graph_cases.append((shared_a, gl_type, swiglu_limit, (x, gate_up, a0, a1, b0, b1, idx, gl)))

    # Verify NPUGraph capture + 3x bit-exact replay across SHARED_A=True/False, gl_type=0/1, limit=0.0/7.0.
    for shared_a, gl_type, lim, (x, gate_up, a0, a1, b0, b1, idx, gl) in graph_cases:
        g = _NPU.NPUGraph()
        cap_stream = _NPU.Stream()
        cap_stream.wait_stream(_NPU.current_stream())
        with _NPU.stream(cap_stream), _NPU.graph(g, stream=cap_stream):
            g_act, g_q, g_sc = torch.ops.vllm.moe_lora_w13_fused_swiglu_quant(
                x, gate_up, a0, a1, b0, b1, idx, idx, gl, gl_type, lim, shared_a
            )
        _NPU.current_stream().wait_stream(cap_stream)
        _NPU.synchronize()
        g.replay()
        _NPU.synchronize()
        ref_act = g_act[:active_rows].clone()
        ref_q = g_q[:active_rows].clone()
        ref_sc = g_sc[:active_rows].clone()
        for _ in range(3):
            g.replay()
            _NPU.synchronize()
            assert torch.equal(g_act[:active_rows], ref_act)
            assert torch.equal(g_q[:active_rows], ref_q)
            assert torch.equal(g_sc[:active_rows], ref_sc)

    assert compile_count == 0, f"Expected 0 runtime Triton compiles after warmup, got {compile_count}"
