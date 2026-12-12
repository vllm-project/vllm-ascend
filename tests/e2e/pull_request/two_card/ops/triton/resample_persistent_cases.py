# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared persistent-worker resampling test bodies reused by PR and nightly suites."""

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.resample import _RESAMPLE_BLOCK_SIZE, resample

DEVICE = "npu"


def _cu_num_logits(lengths: list[int], device: str = DEVICE) -> torch.Tensor:
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return torch.tensor(cu, dtype=torch.int32, device=device)


def _expanded_mapping(lengths: list[int], device: str = DEVICE) -> torch.Tensor:
    mapping = torch.empty(sum(lengths), dtype=torch.int32)
    offset = 0
    for row, length in enumerate(lengths):
        mapping[offset : offset + length] = row
        offset += length
    return mapping.to(device)


def _request_state_tensors(
    req_state_rows: list[int], temperatures: list[float], device: str = DEVICE
) -> tuple[torch.Tensor, torch.Tensor]:
    max_num_reqs = max(req_state_rows) + 1
    temperature = torch.zeros(max_num_reqs, dtype=torch.float32, device=device)
    seed = torch.arange(max_num_reqs, dtype=torch.int64, device=device) * 104729 + 17
    for row, value in zip(req_state_rows, temperatures):
        temperature[row] = value
    return temperature, seed


def _position_tensor(num_logits: int, device: str = DEVICE) -> torch.Tensor:
    # Keep positions well inside int32 because the NPU RNG path casts them to int32.
    return torch.arange(num_logits, dtype=torch.int64, device=device) * 7 + 11


def run_mixed_multiblock_persistent_workers(has_draft_logits: bool, device: str = DEVICE) -> None:
    """Multi-block mixed batch forces persistent workers across greedy and random tasks."""
    vocab_size = 17 * _RESAMPLE_BLOCK_SIZE + 1  # 18 blocks (< PADDED_NUM_BLOCKS=32); 8 * 18 = 144 > vectorcore_num
    lengths = [2] * 8
    # Include non-unit temperatures (0.5, 1.5) to cover draft_logits / temperature scaling in mixed batches.
    temps = [0.0, 0.0, 1.0, 0.5, 0.0, 1.5, 0.0, 1.0]
    rejected_steps = [0, 1, 1, 0, 1, 0, 0, 1]
    expected_tokens = [
        77,
        17 * _RESAMPLE_BLOCK_SIZE,
        15 * _RESAMPLE_BLOCK_SIZE + 3,
        12 * _RESAMPLE_BLOCK_SIZE + 7,
        9 * _RESAMPLE_BLOCK_SIZE + 5,
        6 * _RESAMPLE_BLOCK_SIZE + 11,
        88,
        3 * _RESAMPLE_BLOCK_SIZE + 9,
    ]

    target_logits = torch.full((16, vocab_size), float("-inf"), dtype=torch.bfloat16, device=device)
    draft_sampled = torch.zeros(16, dtype=torch.int32, device=device)
    draft_logits = (
        torch.full((8, 1, vocab_size), float("-inf"), dtype=torch.bfloat16, device=device) if has_draft_logits else None
    )
    target_lse = torch.zeros(8, dtype=torch.float32, device=device)
    draft_lse = torch.zeros(8, dtype=torch.float32, device=device)

    for req_idx, (step, tok) in enumerate(zip(rejected_steps, expected_tokens)):
        row = req_idx * 2 + step
        if temps[req_idx] == 0.0 and step == 0:
            # Greedy non-bonus must keep the verification token untouched.
            target_logits[row, 0] = 5.0
        elif temps[req_idx] > 0.0 and step == 0:
            rejected_tok = tok - 1
            draft_sampled[row + 1] = rejected_tok
            target_logits[row, rejected_tok] = 0.0
            target_logits[row, tok] = 0.0
            target_lse[req_idx] = torch.log(torch.tensor(2.0, device=device))
            if draft_logits is not None:
                raw_draft_logit = 1.5 * temps[req_idx]
                draft_logits[req_idx, 0, rejected_tok] = raw_draft_logit
                draft_lse[req_idx] = raw_draft_logit / temps[req_idx]
        else:
            target_logits[row, tok] = 4.0

    sampled = torch.full((8, 2), -1, dtype=torch.int64, device=device)
    sampled[0, 0] = expected_tokens[0]
    sampled[6, 0] = expected_tokens[6]
    num_sampled = torch.tensor(rejected_steps, dtype=torch.int32, device=device)
    temperature, seed = _request_state_tensors(list(range(8)), temps, device=device)

    resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=target_lse,
        draft_logits=draft_logits,
        draft_rejected_logsumexp=draft_lse,
        cu_num_logits=_cu_num_logits(lengths, device=device),
        expanded_idx_mapping=_expanded_mapping(lengths, device=device),
        draft_sampled=draft_sampled,
        temperature=temperature,
        seed=seed,
        pos=_position_tensor(16, device=device),
        has_draft_logits=has_draft_logits,
    )
    torch.npu.synchronize()

    assert num_sampled.cpu().tolist() == [s + 1 for s in rejected_steps]
    for req_idx, (step, tok) in enumerate(zip(rejected_steps, expected_tokens)):
        assert int(sampled[req_idx, step].item()) == tok
        if step == 0:
            assert int(sampled[req_idx, 1].item()) == -1


def run_invalid_draft_token_greedy_and_random_non_bonus(has_draft_logits: bool, device: str = DEVICE) -> None:
    """Negative draft_sampled placeholder preserves greedy result and uses target softmax for random."""
    vocab_size = 2 * _RESAMPLE_BLOCK_SIZE + 1
    lengths = [2, 2]
    target_logits = torch.full((4, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    target_logits[0, 5] = 10.0  # greedy row must keep pre-existing sampled[0, 0]
    target_logits[2, 1500] = 3.0  # random row with draft_sampled=-1 falls back to target softmax
    draft_logits = (
        torch.full((2, 1, vocab_size), float("-inf"), dtype=torch.float32, device=device) if has_draft_logits else None
    )

    draft_sampled = torch.full((4,), -1, dtype=torch.int32, device=device)
    sampled = torch.full((2, 2), -1, dtype=torch.int64, device=device)
    sampled[0, 0] = 42
    num_sampled = torch.zeros(2, dtype=torch.int32, device=device)
    temperature, seed = _request_state_tensors([0, 1], [0.0, 1.0], device=device)

    resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.zeros(2, dtype=torch.float32, device=device),
        draft_logits=draft_logits,
        draft_rejected_logsumexp=torch.zeros(2, dtype=torch.float32, device=device),
        cu_num_logits=_cu_num_logits(lengths, device=device),
        expanded_idx_mapping=_expanded_mapping(lengths, device=device),
        draft_sampled=draft_sampled,
        temperature=temperature,
        seed=seed,
        pos=_position_tensor(4, device=device),
        has_draft_logits=has_draft_logits,
    )
    torch.npu.synchronize()

    assert num_sampled.cpu().tolist() == [1, 1]
    assert int(sampled[0, 0].item()) == 42
    assert int(sampled[0, 1].item()) == -1
    assert int(sampled[1, 0].item()) == 1500
    assert int(sampled[1, 1].item()) == -1


def run_greedy_bonus_multiblock_all_neginf_nan_and_ties(dtype: torch.dtype, device: str = DEVICE) -> None:
    """Multi-block greedy bonus handles all--inf, all-NaN, partial-NaN, and cross-block max ties safely."""
    vocab_size = 2 * _RESAMPLE_BLOCK_SIZE + 1  # 3 blocks (< PADDED_NUM_BLOCKS=4)
    lengths = [1, 1, 1, 1]
    target_logits = torch.full((4, vocab_size), float("-inf"), dtype=dtype, device=device)
    # Row 0: all -inf (must select in-bounds token without OOB read on local_argmax)
    # Row 1: full NaN block 0 (guarantees local_max[1, 0] == NaN), finite maximum in block 2 (tail block)
    target_logits[1, :_RESAMPLE_BLOCK_SIZE] = float("nan")
    target_logits[1, vocab_size - 1] = 2.5
    # Row 2: equal max in block 0 and block 1 (tl.argmax tie-breaks to lowest block)
    target_logits[2, 33] = 4.0
    target_logits[2, _RESAMPLE_BLOCK_SIZE + 5] = 4.0
    # Row 3: all NaN across every block (exercises NaN->-inf sanitization and num_blocks - 1 clamp)
    target_logits[3, :] = float("nan")

    sampled = torch.full((4, 1), -1, dtype=torch.int64, device=device)
    num_sampled = torch.zeros(4, dtype=torch.int32, device=device)
    temperature, seed = _request_state_tensors([0, 1, 2, 3], [0.0, 0.0, 0.0, 0.0], device=device)

    resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.zeros(4, dtype=torch.float32, device=device),
        draft_logits=None,
        draft_rejected_logsumexp=torch.zeros(4, dtype=torch.float32, device=device),
        cu_num_logits=_cu_num_logits(lengths, device=device),
        expanded_idx_mapping=_expanded_mapping(lengths, device=device),
        draft_sampled=torch.zeros(4, dtype=torch.int32, device=device),
        temperature=temperature,
        seed=seed,
        pos=_position_tensor(4, device=device),
        has_draft_logits=False,
    )
    torch.npu.synchronize()

    assert num_sampled.cpu().tolist() == [1, 1, 1, 1]
    assert 0 <= int(sampled[0, 0].item()) < vocab_size
    assert int(sampled[1, 0].item()) == vocab_size - 1
    assert int(sampled[2, 0].item()) == 33
    assert 0 <= int(sampled[3, 0].item()) < vocab_size


def run_greedy_bonus_business_vocab_matches_pytorch_argmax(dtype: torch.dtype, device: str = DEVICE) -> None:
    """Dense business-shape greedy bonus matches PyTorch argmax bit-exactly."""
    torch.manual_seed(0)
    num_reqs = 8
    vocab_size = 151936
    lengths = [1] * num_reqs
    target_logits = torch.randn((num_reqs, vocab_size), dtype=dtype, device=device)
    expected = target_logits.float().argmax(dim=-1)

    sampled = torch.full((num_reqs, 1), -1, dtype=torch.int64, device=device)
    num_sampled = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    temperature, seed = _request_state_tensors(list(range(num_reqs)), [0.0] * num_reqs, device=device)

    resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.zeros(num_reqs, dtype=torch.float32, device=device),
        draft_logits=None,
        draft_rejected_logsumexp=torch.zeros(num_reqs, dtype=torch.float32, device=device),
        cu_num_logits=_cu_num_logits(lengths, device=device),
        expanded_idx_mapping=_expanded_mapping(lengths, device=device),
        draft_sampled=torch.zeros(num_reqs, dtype=torch.int32, device=device),
        temperature=temperature,
        seed=seed,
        pos=_position_tensor(num_reqs, device=device),
        has_draft_logits=False,
    )
    torch.npu.synchronize()

    assert num_sampled.cpu().tolist() == [1] * num_reqs
    assert torch.equal(sampled[:, 0], expected)


def run_mixed_greedy_and_stochastic_high_u_and_draft_temp(device: str = DEVICE) -> None:
    """Mixed greedy/stochastic batch preserves draft_temperature scaling and high-u finalization."""
    vocab_size = 5 * _RESAMPLE_BLOCK_SIZE  # 5 blocks (< PADDED_NUM_BLOCKS=8)
    lengths = [2, 2, 2, 2]
    target_logits = torch.full((8, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    # Req 0: greedy bonus (row 1) with full-NaN block 0 and argmax in block 4.
    target_logits[1, :_RESAMPLE_BLOCK_SIZE] = float("nan")
    target_logits[1, 4 * _RESAMPLE_BLOCK_SIZE + 99] = 18.0
    # Req 1: greedy non-bonus rejection (row 2) preserves pre-filled verification token.
    target_logits[2, 123] = 10.0
    # Req 2: stochastic full-draft residual (row 4) with draft_temperature != temperature and high u.
    # Suppressing both block 0 (776) and block 3 (3 * _RESAMPLE_BLOCK_SIZE + 42) under draft_temperature=0.5
    # leaves only token 777 with positive residual mass; ignoring draft_temperature in either kernel
    # deterministically changes the sampled token away from 777.
    target_logits[4, 776] = 0.1
    target_logits[4, 777] = 0.0
    target_logits[4, 3 * _RESAMPLE_BLOCK_SIZE + 42] = 0.0
    # Req 3: stochastic bonus (row 7) with high u=1-2^-24 and draft_temperature=0.0.
    # Putting 2^-22 mass in block 4 makes u * total_mass > 1.0 = block_prefix[0], deterministically
    # crossing into block 4 (whereas lower u selects token 19 in block 0).
    target_logits[7, 19] = 0.0
    target_logits[7, 4 * _RESAMPLE_BLOCK_SIZE + 42] = float(torch.log(torch.tensor(2**-22)).item())

    draft_logits = torch.full((4, 1, vocab_size), -15.0, dtype=torch.bfloat16, device=device)
    draft_logits[2, 0, 776] = 10.0
    draft_logits[2, 0, 3 * _RESAMPLE_BLOCK_SIZE + 42] = 10.0

    sampled = torch.full((4, 2), -1, dtype=torch.int64, device=device)
    sampled[1, 0] = 777
    num_sampled = torch.tensor([1, 0, 0, 1], dtype=torch.int32, device=device)
    temperature = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32, device=device)
    draft_temperature = torch.tensor([0.0, 0.0, 0.5, 0.0], dtype=torch.float32, device=device)
    target_lse = torch.tensor(
        [0.0, 0.0, torch.logsumexp(target_logits[4:5], dim=-1).item(), 0.0],
        dtype=torch.float32,
        device=device,
    )
    draft_lse = torch.tensor(
        [0.0, 0.0, torch.logsumexp(draft_logits[2, 0:1].float() / 0.5, dim=-1).item(), 0.0],
        dtype=torch.float32,
        device=device,
    )
    seed = torch.full((4,), 42, dtype=torch.int64, device=device)
    pos = torch.tensor([1, 2, 3, 4, 3811159, 3811160, 5, 13740194], dtype=torch.int32, device=device)
    draft_sampled = torch.tensor([-1, 10, -1, 11, -1, 0, -1, 12], dtype=torch.int64, device=device)

    resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=target_lse,
        draft_logits=draft_logits,
        draft_rejected_logsumexp=draft_lse,
        cu_num_logits=_cu_num_logits(lengths, device=device),
        expanded_idx_mapping=_expanded_mapping(lengths, device=device),
        draft_sampled=draft_sampled,
        temperature=temperature,
        seed=seed,
        pos=pos,
        has_draft_logits=True,
        draft_temperature=draft_temperature,
    )
    torch.npu.synchronize()

    assert num_sampled.cpu().tolist() == [2, 1, 1, 2]
    assert int(sampled[0, 0].item()) == -1
    assert int(sampled[0, 1].item()) == 4 * _RESAMPLE_BLOCK_SIZE + 99
    assert int(sampled[1, 0].item()) == 777
    assert int(sampled[1, 1].item()) == -1
    assert int(sampled[2, 0].item()) == 777
    assert int(sampled[2, 1].item()) == -1
    assert int(sampled[3, 0].item()) == -1
    assert int(sampled[3, 1].item()) == 4 * _RESAMPLE_BLOCK_SIZE + 42
