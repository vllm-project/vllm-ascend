# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import gc

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.moe_init_routing_triton import (
    fast_moe_init_routing_mxfp8,
    fast_moe_unpermute,
)

# Real DeepSeek-V4.1 pure-TP MoE decode shapes:
#   Target layers:  H=5120, E=384, K=6 (M in {1, 6, 8, 48})
#   Drafter layers: H=5120, E=128, K=3 (M in {1, 6, 48})
INIT_ROUTING_CASES = [
    (1, 5120, 384, 6),
    (6, 5120, 384, 6),
    (8, 5120, 384, 6),
    (48, 5120, 384, 6),
    (6, 5120, 128, 3),
    (48, 5120, 128, 3),
]

UNPERMUTE_CASES = [
    (1, 5120, 6),
    (6, 5120, 6),
    (8, 5120, 6),
    (48, 5120, 6),
    (6, 5120, 3),
    (48, 5120, 3),
]


def _unpermute_torch_ref(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    m_tokens, top_k = probs.shape
    gathered = permuted_tokens.index_select(0, sorted_indices.to(torch.int64)).view(m_tokens, top_k, -1)
    acc = (gathered.to(torch.float32) * probs.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    return acc.to(torch.bfloat16)


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5 (950PR/950DT)",
)
@pytest.mark.parametrize("m_tokens, hidden_dim, num_experts, top_k", INIT_ROUTING_CASES)
@pytest.mark.parametrize("quant_mode", [3, -1])
def test_fast_moe_init_routing_mxfp8(m_tokens, hidden_dim, num_experts, top_k, quant_mode):
    torch.manual_seed(0)
    device = "npu"
    n_pairs = m_tokens * top_k

    x_bf16 = torch.randn((m_tokens, hidden_dim), dtype=torch.bfloat16, device=device)
    topk_ids = torch.randint(0, num_experts, (m_tokens, top_k), dtype=torch.int32, device=device)

    if quant_mode == 3:
        x_in = x_bf16
        scale_in = None
        ref_x, ref_idx, ref_cnt, ref_sf = torch_npu.npu_moe_init_routing_v2(
            x_bf16,
            topk_ids,
            scale=None,
            active_num=n_pairs,
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=3,
        )
    else:
        x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
            x_bf16,
            dst_type=torch.float8_e4m3fn,
            scale_alg=1,
        )
        x_in = x_fp8
        scale_in = x_sf
        ref_x, ref_idx, ref_cnt, ref_sf = torch_npu.npu_moe_init_routing_v2(
            x_fp8,
            topk_ids,
            scale=x_sf,
            active_num=n_pairs,
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
        )

    out_x, out_idx, out_cnt, out_sf = fast_moe_init_routing_mxfp8(
        x_in,
        topk_ids,
        scale=scale_in,
        expert_num=num_experts,
        quant_mode=quant_mode,
    )

    torch.testing.assert_close(out_idx, ref_idx, rtol=0, atol=0)
    torch.testing.assert_close(out_cnt, ref_cnt, rtol=0, atol=0)
    torch.testing.assert_close(out_x.view(torch.uint8), ref_x.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(
        out_sf.view(torch.uint8).reshape(n_pairs, -1),
        ref_sf.view(torch.uint8).reshape(n_pairs, -1),
        rtol=0,
        atol=0,
    )

    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5 (950PR/950DT)",
)
def test_fast_moe_init_routing_mxfp8_single_expert_collision():
    torch.manual_seed(42)
    device = "npu"
    m_tokens, hidden_dim, num_experts, top_k = 8, 5120, 384, 6
    n_pairs = m_tokens * top_k

    x_bf16 = torch.randn((m_tokens, hidden_dim), dtype=torch.bfloat16, device=device)
    topk_ids = torch.full((m_tokens, top_k), num_experts - 1, dtype=torch.int32, device=device)

    ref_x, ref_idx, ref_cnt, ref_sf = torch_npu.npu_moe_init_routing_v2(
        x_bf16,
        topk_ids,
        scale=None,
        active_num=n_pairs,
        expert_num=num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=3,
    )
    out_x, out_idx, out_cnt, out_sf = fast_moe_init_routing_mxfp8(
        x_bf16,
        topk_ids,
        scale=None,
        expert_num=num_experts,
        quant_mode=3,
    )

    torch.testing.assert_close(out_idx, ref_idx, rtol=0, atol=0)
    torch.testing.assert_close(out_cnt, ref_cnt, rtol=0, atol=0)
    torch.testing.assert_close(out_x.view(torch.uint8), ref_x.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(
        out_sf.view(torch.uint8).reshape(n_pairs, -1),
        ref_sf.view(torch.uint8).reshape(n_pairs, -1),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend A5 (950PR/950DT)",
)
@pytest.mark.parametrize("m_tokens, hidden_dim, top_k", UNPERMUTE_CASES)
def test_fast_moe_unpermute(m_tokens, hidden_dim, top_k):
    torch.manual_seed(0)
    device = "npu"
    n_pairs = m_tokens * top_k

    permuted_tokens = torch.randn((n_pairs, hidden_dim), dtype=torch.bfloat16, device=device)
    sorted_indices = torch.randperm(n_pairs, dtype=torch.int32, device=device)
    probs = torch.softmax(torch.randn((m_tokens, top_k), dtype=torch.float32, device=device), dim=-1).to(
        torch.bfloat16
    )

    out = fast_moe_unpermute(permuted_tokens, sorted_indices, probs)
    ref_npu = torch_npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs)
    ref_torch = _unpermute_torch_ref(permuted_tokens, sorted_indices, probs)

    torch.testing.assert_close(out, ref_npu, rtol=0, atol=0)
    torch.testing.assert_close(out, ref_torch, rtol=0, atol=0)

    gc.collect()
    torch.npu.empty_cache()
