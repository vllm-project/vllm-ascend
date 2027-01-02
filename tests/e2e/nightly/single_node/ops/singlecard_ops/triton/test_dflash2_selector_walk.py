# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen3_dflash2 import _score_edges
from vllm_ascend.ops.triton.spec_decode.dflash2_selector_walk import dflash2_fused_score_walk
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import _selector_walk_kernel_ascend


@pytest.fixture(autouse=True)
def _init_triton_props():
    init_device_properties_triton()


def _run_pytorch_greedy_reference(
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    projected_hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    req_state_idx: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
) -> None:
    """Independent pure-PyTorch FP32 reference for greedy DFlash2 score + walk."""
    num_reqs, num_steps, _ = candidate_ids.shape
    pred_f = pred_table.float()
    succ_f = succ_table.float()
    unary_f = unary_logits.float()
    hidden_f = projected_hidden.float()
    for req in range(num_reqs):
        if int(req_state_idx[req * num_steps].item()) < 0:
            continue
        prev_token = int(anchor_token_ids[req].item())
        for step in range(num_steps):
            pred_hidden = pred_f[prev_token] * hidden_f[req, step]
            step_succ = succ_f[candidate_ids[req, step]]
            scores = unary_f[req, step] + (step_succ * pred_hidden.unsqueeze(0)).sum(dim=-1)
            realized_scores[req, step].copy_(scores)
            best_idx = int(torch.argmax(scores).item())
            chosen = int(candidate_ids[req, step, best_idx].item())
            draft_tokens[req, step] = chosen
            prev_token = chosen


def _run_triton_walk_reference(
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    projected_hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    req_state_idx: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    *,
    sample_probabilistic: bool,
) -> None:
    num_reqs, num_steps, top_k = candidate_ids.shape
    scores_fp32 = _score_edges(
        pred_table.float(),
        succ_table.float(),
        candidate_ids,
        unary_logits.float(),
        projected_hidden.float(),
        anchor_token_ids,
        top_k,
    )
    block_k = 1 << (top_k - 1).bit_length()
    _selector_walk_kernel_ascend[(num_reqs,)](
        scores_fp32.contiguous(),
        candidate_ids.contiguous(),
        sample_pos.contiguous(),
        req_state_idx.contiguous(),
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
        num_steps=num_steps,
        top_k=top_k,
        BLOCK_K=block_k,
        SAMPLE_PROBABILISTIC=sample_probabilistic,
        USE_FP64=False,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("num_reqs", "rank", "top_k", "sample_probabilistic"),
    [
        # Production GLM-5.3-Flash / Qwen3 DFlash2 dimensions (rank=128, top_k=16, L=7)
        (1, 128, 16, False),
        (8, 128, 16, False),
        (8, 128, 16, True),
        # Multi-tile rank (rank=256 > BLOCK_R=128): probabilistic Gumbel parity & non-power-of-two top_k=12 greedy
        (4, 256, 16, True),
        (4, 256, 12, False),
    ],
)
@torch.inference_mode()
def test_dflash2_fused_score_walk_matches_reference(
    num_reqs: int,
    rank: int,
    top_k: int,
    sample_probabilistic: bool,
):
    device = torch.device("npu:0")
    torch.manual_seed(2026)
    vocab_size = 154880 if rank == 128 else 8192
    num_steps = 7
    num_query_per_req = num_steps + 1
    max_num_reqs = 16

    pred_table = (torch.randn((vocab_size, rank), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    succ_table = (torch.randn((vocab_size, rank), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    full_candidates = torch.randint(0, vocab_size, (num_reqs, num_steps * 2, top_k), dtype=torch.int64, device=device)
    candidate_ids = full_candidates[:, ::2, :]
    assert candidate_ids.stride(-1) == 1 and not candidate_ids.is_contiguous()
    unary_logits = torch.randn((num_reqs, num_steps, top_k), dtype=torch.float32, device=device) * 2.0
    projected_hidden = torch.randn((num_reqs, num_steps, rank), dtype=torch.bfloat16, device=device)

    # Exercise strided anchor slice directly from input_ids buffer (stride = num_query_per_req).
    full_input_ids = torch.randint(0, vocab_size, (num_reqs * num_query_per_req,), dtype=torch.int64, device=device)
    anchor_slice = full_input_ids[: num_reqs * num_query_per_req : num_query_per_req]

    sample_pos = torch.arange(100, 100 + num_reqs * num_steps, dtype=torch.int64, device=device)
    req_mapping_per_req = torch.arange(num_reqs, dtype=torch.int32, device=device)
    if num_reqs >= 4:
        # Mark the last slot as ACLGraph padding (req_state < 0); outputs there must remain untouched.
        req_mapping_per_req[-1] = -1
    req_state_idx = req_mapping_per_req.repeat_interleave(num_steps)

    temperature = torch.full((max_num_reqs,), 0.8, dtype=torch.float32, device=device)
    if num_reqs >= 2:
        temperature[0] = 0.0  # mixed greedy + random batch when probabilistic
    seeds = torch.arange(1000, 1000 + max_num_reqs, dtype=torch.int64, device=device)

    tokens_ref = torch.full((max_num_reqs, num_steps), -77, dtype=torch.int64, device=device)
    scores_ref = torch.full((max_num_reqs, num_steps, top_k), -99.0, dtype=torch.float32, device=device)
    tokens_fused = tokens_ref.clone()
    scores_fused = scores_ref.clone()

    if sample_probabilistic:
        _run_triton_walk_reference(
            pred_table,
            succ_table,
            candidate_ids,
            unary_logits,
            projected_hidden,
            anchor_slice.contiguous(),
            sample_pos,
            req_state_idx,
            temperature,
            seeds,
            tokens_ref,
            scores_ref,
            sample_probabilistic=True,
        )
    else:
        _run_pytorch_greedy_reference(
            pred_table,
            succ_table,
            candidate_ids,
            unary_logits,
            projected_hidden,
            anchor_slice,
            req_state_idx,
            tokens_ref,
            scores_ref,
        )

    cand_contig = dflash2_fused_score_walk(
        predecessor_codebook=pred_table,
        successor_codebook=succ_table,
        candidate_ids=candidate_ids,
        unary_logits=unary_logits,
        projected_hidden=projected_hidden,
        anchor_token_ids=anchor_slice,
        sample_pos=sample_pos,
        req_state_idx=req_state_idx,
        temperature=temperature,
        seeds=seeds,
        draft_tokens=tokens_fused,
        realized_scores=scores_fused,
        sample_probabilistic=sample_probabilistic,
    )
    torch.npu.synchronize()

    assert cand_contig.is_contiguous()
    assert torch.equal(cand_contig, candidate_ids)
    assert torch.equal(tokens_fused, tokens_ref)
    if num_reqs >= 4:
        assert torch.all(tokens_fused[num_reqs - 1] == -77)
        assert torch.all(scores_fused[num_reqs - 1] == -99.0)
    valid_reqs = num_reqs - 1 if num_reqs >= 4 else num_reqs
    torch.testing.assert_close(scores_fused[:valid_reqs], scores_ref[:valid_reqs], rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("sample_probabilistic", [False, True])
@torch.inference_mode()
def test_dflash2_fused_score_walk_all_neginf_and_nan_clamps_within_topk(sample_probabilistic: bool):
    """All-(-inf) and all-NaN rows with non-power-of-two top_k=12 (< BLOCK_K=16) stay in bounds."""
    device = torch.device("npu:0")
    num_reqs, num_steps, top_k, rank, vocab_size = 2, 3, 12, 64, 256
    pred_table = torch.zeros((vocab_size, rank), dtype=torch.bfloat16, device=device)
    succ_table = torch.zeros((vocab_size, rank), dtype=torch.bfloat16, device=device)
    # Place distinct sentinel IDs in each step so any index >= top_k reading the next step is caught.
    candidate_ids = torch.arange(num_reqs * num_steps * top_k, dtype=torch.int64, device=device).reshape(
        num_reqs, num_steps, top_k
    )
    unary_logits = torch.full((num_reqs, num_steps, top_k), -float("inf"), dtype=torch.float32, device=device)
    unary_logits[1].fill_(float("nan"))
    projected_hidden = torch.zeros((num_reqs, num_steps, rank), dtype=torch.bfloat16, device=device)
    anchor_ids = torch.tensor([3, 7], dtype=torch.int64, device=device)
    sample_pos = torch.arange(num_reqs * num_steps, dtype=torch.int64, device=device)
    req_state_idx = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(num_steps)
    temperature = torch.full((num_reqs,), 0.7, dtype=torch.float32, device=device)
    seeds = torch.tensor([11, 29], dtype=torch.int64, device=device)
    draft_tokens = torch.full((num_reqs, num_steps), -1, dtype=torch.int64, device=device)
    realized_scores = torch.zeros((num_reqs, num_steps, top_k), dtype=torch.float32, device=device)

    dflash2_fused_score_walk(
        predecessor_codebook=pred_table,
        successor_codebook=succ_table,
        candidate_ids=candidate_ids,
        unary_logits=unary_logits,
        projected_hidden=projected_hidden,
        anchor_token_ids=anchor_ids,
        sample_pos=sample_pos,
        req_state_idx=req_state_idx,
        temperature=temperature,
        seeds=seeds,
        draft_tokens=draft_tokens,
        realized_scores=realized_scores,
        sample_probabilistic=sample_probabilistic,
    )
    torch.npu.synchronize()

    assert torch.equal(draft_tokens, candidate_ids[:, :, 0])
