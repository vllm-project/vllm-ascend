# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU parity, NPUGraph, and zero-recompilation tests for small-M MoE routing."""

from __future__ import annotations

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton import moe_small_m_routing as routing_mod
from vllm_ascend.ops.triton.moe_small_m_routing import (
    small_m_moe_init_routing,
    small_m_moe_token_unpermute,
)


def _kernel_cache_count(kernel) -> int:
    # Ascend's Triton 3.2 runtime uses cache[device]; Triton 3.6.0.post2 stores
    # a 5-field tuple per device in device_caches where entry[0] holds compiled variants.
    if hasattr(kernel, "device_caches"):
        return sum(len(entry[0]) for entry in kernel.device_caches.values())
    return sum(len(cache) for cache in getattr(kernel, "cache", {}).values())


def _aclnn_init_routing(hidden, topk_ids, active_num: int, num_experts: int, *, quant_mode: int):
    return torch_npu.npu_moe_init_routing_v2(
        hidden,
        topk_ids,
        active_num=active_num,
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=quant_mode,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A5),
    reason="Requires Atlas A2 or Atlas A5",
)
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("pattern", ["random", "single_expert", "skewed"])
def test_small_m_moe_routing_matches_aclnn_bit_exact(num_tokens: int, pattern: str) -> None:
    dev = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(100 + num_tokens)
    num_experts, top_k, hidden_size = 256, 8, 2048

    hidden = torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16).to(dev)
    if pattern == "random":
        topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32).to(dev)
    elif pattern == "single_expert":
        topk_ids = torch.full((num_tokens, top_k), 137, dtype=torch.int32, device=dev)
    else:
        topk_ids = torch.randint(0, 4, (num_tokens, top_k), generator=gen, dtype=torch.int32).to(dev)

    probs = torch.softmax(torch.randn((num_tokens, top_k), generator=gen, dtype=torch.float32), dim=-1).to(
        device=dev, dtype=torch.bfloat16
    )

    ref_x, ref_idx, ref_cnt, _ = _aclnn_init_routing(hidden, topk_ids, num_tokens * top_k, num_experts, quant_mode=-1)
    ref_cnt = ref_cnt.to(torch.int64)
    got_x, got_idx, got_cnt, got_scale = small_m_moe_init_routing(
        hidden, topk_ids, num_experts=num_experts, quant_mode=-1
    )
    torch.npu.synchronize()

    assert got_scale is None
    assert torch.equal(got_cnt, ref_cnt)
    assert torch.equal(got_idx, ref_idx)
    assert torch.equal(got_x, ref_x)

    if num_tokens <= 8:
        perm = torch.randn((num_tokens * top_k, hidden_size), generator=gen, dtype=torch.bfloat16).to(dev)
        ref_out = torch_npu.npu_moe_token_unpermute(perm, ref_idx, probs)
        got_out = small_m_moe_token_unpermute(perm, got_idx, probs)
        torch.npu.synchronize()
        assert torch.equal(got_out, ref_out)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A5),
    reason="Requires Atlas A2 or Atlas A5",
)
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8])
def test_small_m_moe_init_routing_quant_mode1_parity(num_tokens: int) -> None:
    dev = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(200 + num_tokens)
    num_experts, top_k, hidden_size = 256, 8, 2048

    hidden = torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16).to(dev)
    if num_tokens >= 4:
        hidden[2].zero_()
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32).to(dev)

    ref_x, ref_idx, ref_cnt, ref_scale = _aclnn_init_routing(
        hidden, topk_ids, num_tokens * top_k, num_experts, quant_mode=1
    )
    got_x, got_idx, got_cnt, got_scale = small_m_moe_init_routing(
        hidden, topk_ids, num_experts=num_experts, quant_mode=1
    )
    torch.npu.synchronize()

    assert got_scale is not None
    assert torch.equal(got_cnt, ref_cnt.to(torch.int64))
    assert torch.equal(got_idx, ref_idx)
    torch.testing.assert_close(got_scale, ref_scale, atol=1e-7, rtol=1e-6)
    max_int_diff = int((got_x.int() - ref_x.int()).abs().max().item())
    exact_ratio = float((got_x == ref_x).float().mean().item())
    assert max_int_diff <= 1
    assert exact_ratio >= 0.995


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A5),
    reason="Requires Atlas A2 or Atlas A5",
)
def test_small_m_moe_routing_npugraph_and_zero_serving_recompiles() -> None:
    dev = torch.device("npu:0")
    num_experts, top_k, hidden_size = 256, 8, 2048

    # Warmup both quant_mode=-1 and quant_mode=1
    xw = torch.randn((4, hidden_size), dtype=torch.bfloat16, device=dev)
    idsw = torch.randint(0, num_experts, (4, top_k), dtype=torch.int32, device=dev)
    pw = torch.full((4, top_k), 0.125, dtype=torch.bfloat16, device=dev)
    perm_w, idx_w, _, _ = small_m_moe_init_routing(xw, idsw, num_experts=num_experts, quant_mode=-1)
    small_m_moe_init_routing(xw, idsw, num_experts=num_experts, quant_mode=1)
    small_m_moe_token_unpermute(perm_w, idx_w, pw)
    torch.npu.synchronize()

    before = (
        _kernel_cache_count(routing_mod._small_m_moe_init_routing_kernel),
        _kernel_cache_count(routing_mod._small_m_moe_token_unpermute_kernel),
    )
    assert all(c > 0 for c in before)

    for m in (1, 2, 3, 7, 8, 12, 16):
        x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=dev)
        ids = torch.randint(0, num_experts, (m, top_k), dtype=torch.int32, device=dev)
        p = torch.full((m, top_k), 0.125, dtype=torch.bfloat16, device=dev)
        perm, idx, _, _ = small_m_moe_init_routing(x, ids, num_experts=num_experts, quant_mode=-1)
        small_m_moe_init_routing(x, ids, num_experts=num_experts, quant_mode=1)
        if m <= 8:
            small_m_moe_token_unpermute(perm, idx, p)
    torch.npu.synchronize()

    after = (
        _kernel_cache_count(routing_mod._small_m_moe_init_routing_kernel),
        _kernel_cache_count(routing_mod._small_m_moe_token_unpermute_kernel),
    )
    assert after == before

    # NPUGraph capture and replay (quant_mode=1 & quant_mode=-1)
    xg = torch.randn((4, hidden_size), dtype=torch.bfloat16, device=dev)
    idsg = torch.randint(0, num_experts, (4, top_k), dtype=torch.int32, device=dev)
    pg = torch.full((4, top_k), 0.125, dtype=torch.bfloat16, device=dev)
    ref_perm, ref_idx, ref_cnt, _ = small_m_moe_init_routing(xg, idsg, num_experts=num_experts, quant_mode=-1)
    ref_q, ref_qi, ref_qc, ref_qs = small_m_moe_init_routing(xg, idsg, num_experts=num_experts, quant_mode=1)
    ref_out = small_m_moe_token_unpermute(ref_perm, ref_idx, pg)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_perm, g_idx, g_cnt, _ = small_m_moe_init_routing(xg, idsg, num_experts=num_experts, quant_mode=-1)
        g_q, g_qi, g_qc, g_qs = small_m_moe_init_routing(xg, idsg, num_experts=num_experts, quant_mode=1)
        g_out = small_m_moe_token_unpermute(g_perm, g_idx, pg)
    g.replay()
    torch.npu.synchronize()

    assert torch.equal(g_cnt, ref_cnt)
    assert torch.equal(g_idx, ref_idx)
    assert torch.equal(g_perm, ref_perm)
    assert torch.equal(g_q, ref_q)
    assert torch.equal(g_qi, ref_qi)
    assert torch.equal(g_qc, ref_qc)
    assert g_qs is not None and ref_qs is not None and torch.equal(g_qs, ref_qs)
    assert torch.equal(g_out, ref_out)
