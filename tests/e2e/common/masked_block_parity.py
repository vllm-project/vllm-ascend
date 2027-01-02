# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shared masked-block parity assertions for the PR and nightly suites."""

from collections.abc import Callable
from contextlib import ExitStack
from unittest.mock import patch

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.spec_decode.resample import _RESAMPLE_KERNEL, resample
from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import rejection_sample


def assert_resample_parity(
    has_draft_logits: bool,
    use_block_verification: bool,
    *,
    device: str,
    make_cu_num_logits: Callable[[list[int]], torch.Tensor],
    expanded_mapping: Callable[[list[int]], torch.Tensor],
    position_tensor: Callable[[int], torch.Tensor],
    warmup: bool = False,
) -> None:
    """Skipping fully masked -inf blocks must match the full scan across mixed branches and non-aligned vocab."""
    vocab_size = 4 * 1024 + 37
    lengths = [2, 1, 1, 2, 3, 2, 2]
    num_reqs = len(lengths)
    total_logits = sum(lengths)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)

    torch.manual_seed(2026)
    target_logits = torch.full((total_logits, vocab_size), float("-inf"), dtype=torch.bfloat16, device=device)

    # req 0: greedy non-bonus (must preserve pre-written verification token).
    target_logits[cu[0]] = torch.randn(vocab_size, dtype=torch.bfloat16, device=device)
    # req 1: greedy bonus with fully masked blocks 0..2 and partial block 3 + non-aligned tail block 4.
    target_logits[cu[1], 3 * 1024 + 5] = 2.0
    target_logits[cu[1], vocab_size - 1] = 5.0
    # req 2: random bonus with fully masked blocks 1..2 and sparse support in blocks 0, 3, and tail block 4.
    target_logits[cu[2], [7, 3 * 1024 + 19, vocab_size - 2]] = torch.tensor(
        [0.5, 1.5, 1.0], dtype=torch.bfloat16, device=device
    )
    # req 3: random invalid placeholder draft (-1 -> takes bonus branch) with fully masked blocks 0, 2, 4.
    target_logits[cu[3], [1024 + 13, 3 * 1024 + 7]] = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, device=device)
    # req 4: random residual at step 1 with fully masked blocks 1..2 and partial block 0 + tail block 4.
    target_logits[cu[4] + 1, [3, 19, 3 * 1024 + 11, vocab_size - 1]] = torch.tensor(
        [1.5, 0.8, 1.2, 2.0], dtype=torch.bfloat16, device=device
    )
    # req 5: all -inf residual row (zero-mass fallback -> token 0).
    # req 6: fully unmasked residual row mixed into the same masked batch.
    target_logits[cu[6]] = torch.randn(vocab_size, dtype=torch.bfloat16, device=device)

    rejected_steps = torch.tensor([0, 0, 0, 0, 1, 0, 0], dtype=torch.int32, device=device)
    draft_sampled = torch.zeros(total_logits, dtype=torch.int32, device=device)
    draft_sampled[cu[3] + 1] = -1
    draft_sampled[cu[4] + 2] = 3
    draft_sampled[cu[6] + 1] = 17

    draft_logits = (
        torch.randn(num_reqs, 2, vocab_size, dtype=torch.bfloat16, device=device) if has_draft_logits else None
    )
    resample_rows = torch.tensor([cu[i] + int(rejected_steps[i]) for i in range(num_reqs)], device=device)
    target_lse = torch.logsumexp(target_logits[resample_rows].float(), dim=-1)
    draft_lse = (
        torch.logsumexp(
            torch.stack([draft_logits[i, min(int(rejected_steps[i]), 1)].float() for i in range(num_reqs)]),
            dim=-1,
        )
        if has_draft_logits
        else torch.zeros(num_reqs, dtype=torch.float32, device=device)
    )
    temperature = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)
    seed = torch.arange(num_reqs, dtype=torch.int64, device=device) * 104729 + 31
    pos = position_tensor(total_logits)
    cumulative_log_p = (
        torch.full((total_logits,), -0.25, dtype=torch.float32, device=device) if use_block_verification else None
    )
    mapping = expanded_mapping(lengths)

    def run_once(skip: bool):
        sampled = torch.full((num_reqs, 3), -777, dtype=torch.int64, device=device)
        sampled[0, 0] = 42
        num_sampled = rejected_steps.clone()
        resample(
            sampled,
            num_sampled,
            target_logits,
            target_lse,
            draft_logits,
            draft_lse,
            make_cu_num_logits(lengths),
            mapping,
            draft_sampled,
            temperature,
            seed,
            pos,
            has_draft_logits=has_draft_logits,
            cumulative_log_p=cumulative_log_p,
            use_block_verification=use_block_verification,
            skip_masked_vocab_blocks=skip,
        )
        torch.npu.synchronize()
        return sampled, num_sampled

    cache_misses = []

    def record_cache_miss(**kwargs):
        if kwargs["fn"].name == "_resample_kernel":
            cache_misses.append(kwargs["repr"])
        return False

    with ExitStack() as stack:
        if warmup:
            draft_metadata = (
                TritonWarmupTensor(
                    draft_logits.dtype, shape=tuple(draft_logits.shape), strides=tuple(draft_logits.stride())
                )
                if draft_logits is not None
                else None
            )
            registry = JitWarmupRegistry(None)
            with registry.activate():
                _RESAMPLE_KERNEL.register_warmup(
                    vocab_size=vocab_size,
                    logits_dtype=target_logits.dtype,
                    draft_logits=draft_metadata,
                    token_dtype=draft_sampled.dtype,
                    mapping_dtype=mapping.dtype,
                    use_block_verification=use_block_verification,
                )
            registry.warmup()
            stack.enter_context(patch.object(triton.knobs.runtime, "jit_cache_hook", record_cache_miss))
        ref_sampled, ref_num_sampled = run_once(False)
        skip_sampled, skip_num_sampled = run_once(True)

    if warmup:
        assert not cache_misses, cache_misses

    assert torch.equal(skip_num_sampled, ref_num_sampled)
    assert torch.equal(skip_sampled, ref_sampled)
    # Greedy non-bonus preserved, greedy bonus picks tail argmax, all -inf falls back to 0.
    assert skip_sampled[0, 0].item() == 42
    assert skip_sampled[1, 0].item() == vocab_size - 1
    assert skip_sampled[5, 0].item() == 0
    # Masked tokens are never sampled on sparse rows.
    assert skip_sampled[2, 0].item() in {7, 3 * 1024 + 19, vocab_size - 2}
    assert skip_sampled[3, 0].item() in {1024 + 13, 3 * 1024 + 7}
    assert skip_sampled[4, 1].item() in {3, 19, 3 * 1024 + 11, vocab_size - 1}


def assert_rejection_sample_parity(
    has_draft_logits: bool,
    *,
    vocab_block_size: int,
    device: str,
    make_cu_num_logits: Callable[[list[int]], torch.Tensor],
    expanded_mapping: Callable[[list[int]], torch.Tensor],
    position_tensor: Callable[[int], torch.Tensor],
) -> None:
    """End-to-end rejection_sample must produce identical outputs with skip_masked_vocab_blocks on or off."""
    torch.manual_seed(0)
    num_reqs = 32
    num_spec_steps = 3
    num_logits_per_req = num_spec_steps + 1
    vocab_size = 2 * vocab_block_size + 37
    total_logits = num_reqs * num_logits_per_req

    target_row = torch.randn(vocab_size, dtype=torch.bfloat16, device=device)
    target_row[1024 : 5 * 1024] = float("-inf")
    target_row[vocab_block_size + 100 : 2 * vocab_block_size] = float("-inf")
    target_row[2 * vocab_block_size + 10 :] = float("-inf")
    target_logits = target_row.unsqueeze(0).expand(total_logits, -1).contiguous()

    draft_logits = None
    if has_draft_logits:
        draft_row = torch.randn(vocab_size, dtype=torch.bfloat16, device=device)
        draft_logits = draft_row.view(1, 1, -1).expand(num_reqs, num_spec_steps, -1).contiguous()

    draft_sampled = torch.randint(0, 1024, (total_logits,), dtype=torch.int32, device=device)
    cu_num_logits = make_cu_num_logits([num_logits_per_req] * num_reqs)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
    expanded_idx_mapping = expanded_mapping([num_logits_per_req] * num_reqs)
    expanded_local_pos = torch.arange(num_logits_per_req, dtype=torch.int32, device=device).repeat(num_reqs)
    temperature = torch.ones(num_reqs, dtype=torch.float32, device=device)
    seed = torch.arange(num_reqs, dtype=torch.int64, device=device) * 104729 + 17
    pos = position_tensor(total_logits)

    def run_once(skip: bool):
        sampled, num_sampled = rejection_sample(
            target_logits,
            draft_logits,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            seed,
            num_spec_steps,
            skip_masked_vocab_blocks=skip,
            use_entropy_verify=False,
        )
        torch.npu.synchronize()
        return sampled, num_sampled

    ref_sampled, ref_num_sampled = run_once(False)
    skip_sampled, skip_num_sampled = run_once(True)

    assert torch.equal(skip_num_sampled, ref_num_sampled)
    valid = torch.arange(num_logits_per_req, device=device) < ref_num_sampled.unsqueeze(1)
    assert torch.equal(skip_sampled[valid], ref_sampled[valid])
