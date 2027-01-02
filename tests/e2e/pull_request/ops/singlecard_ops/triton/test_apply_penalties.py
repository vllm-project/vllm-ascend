# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import inspect

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.worker.v2.sample.penalties import (
    _select_vocab_block_size,
    apply_penalties,
)


def _reference_apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> torch.Tensor:
    """Exact CPU FP32 reference matching vLLM GPU/MRV2 semantics."""
    out = logits.cpu().float().clone()
    num_tokens, vocab_size = out.shape
    if num_tokens == 0 or vocab_size == 0:
        return out.to(logits.dtype)

    idx_map = expanded_idx_mapping.cpu().tolist()
    tok_ids = token_ids.cpu().tolist()
    local_pos = expanded_local_pos.cpu().tolist()
    rep = repetition_penalty.cpu().float().tolist()
    freq = frequency_penalty.cpu().float().tolist()
    presence = presence_penalty.cpu().float().tolist()
    pmask_cpu = prompt_bin_mask.cpu()
    ocounts_cpu = output_bin_counts.cpu().to(torch.int32)

    bit_positions = torch.arange(32, dtype=torch.int32)
    for t in range(num_tokens):
        r = idx_map[t]
        rp, fp, pp = rep[r], freq[r], presence[r]
        if rp == 1.0 and fp == 0.0 and pp == 0.0:
            continue

        counts = ocounts_cpu[r].clone()
        pos = local_pos[t]
        start_idx = t - pos
        for prev_pos in range(pos):
            prev_tok = tok_ids[start_idx + prev_pos + 1]
            if 0 <= prev_tok < vocab_size:
                counts[prev_tok] += 1

        out_mask = counts != 0
        row = out[t]
        if rp != 1.0:
            words = pmask_cpu[r]
            bits = ((words[:, None] & (1 << bit_positions)[None, :]) != 0).reshape(-1)[:vocab_size]
            apply_rep = bits | out_mask
            pos_logits = row > 0.0
            row = torch.where(
                apply_rep,
                torch.where(pos_logits, row / rp, row * rp),
                row,
            )
        if fp != 0.0:
            row = row - fp * counts.float()
        if pp != 0.0:
            row = row - torch.where(out_mask, pp, 0.0)
        out[t] = row

    return out.to(logits.dtype)


def _make_batch(
    num_tokens: int,
    vocab_size: int,
    dtype: torch.dtype,
    rep_vals: list[float],
    freq_vals: list[float],
    pres_vals: list[float],
    local_pos_vals: list[int] | None = None,
    idx_map_vals: list[int] | None = None,
    seed: int = 0,
    non_contiguous: bool = False,
):
    g = torch.Generator().manual_seed(seed)
    num_reqs = len(rep_vals)
    if non_contiguous and vocab_size > 0:
        padded_vs = vocab_size + 37
        full_logits = (torch.randn((num_tokens, padded_vs), generator=g, dtype=torch.float32) * 5.0).to(dtype)
        logits = full_logits[:, :vocab_size]
    else:
        logits = (torch.randn((num_tokens, vocab_size), generator=g, dtype=torch.float32) * 5.0).to(dtype)

    if idx_map_vals is None:
        idx_map_vals = [i % num_reqs for i in range(num_tokens)]
    if local_pos_vals is None:
        local_pos_vals = [0] * num_tokens

    expanded_idx_mapping = torch.tensor(idx_map_vals, dtype=torch.int32)
    expanded_local_pos = torch.tensor(local_pos_vals, dtype=torch.int32)
    token_ids = (
        torch.randint(0, max(1, vocab_size), (max(1, num_tokens + 8),), generator=g, dtype=torch.int32)
        if num_tokens > 0
        else torch.empty((0,), dtype=torch.int32)
    )

    rep_t = torch.tensor(rep_vals, dtype=torch.float32)
    freq_t = torch.tensor(freq_vals, dtype=torch.float32)
    pres_t = torch.tensor(pres_vals, dtype=torch.float32)

    num_words = max(1, (vocab_size + 31) // 32)
    prompt_bin_mask = torch.zeros((num_reqs, num_words), dtype=torch.int32)
    output_bin_counts = torch.zeros((num_reqs, vocab_size), dtype=torch.int32)

    if vocab_size > 0:
        for r in range(num_reqs):
            n_prompt = max(1, min(vocab_size, vocab_size // 50 + 3))
            ptoks = torch.randint(0, vocab_size, (n_prompt,), generator=g).tolist()
            if vocab_size > 31:
                ptoks.append(31)
            if vocab_size > 63:
                ptoks.append(63)
            ptoks.append(vocab_size - 1)
            for tok in ptoks:
                w = tok // 32
                b = tok % 32
                val = int(prompt_bin_mask[r, w].item())
                val |= 1 << b
                if val >= (1 << 31):
                    val -= 1 << 32
                prompt_bin_mask[r, w] = val

            n_out = max(1, min(vocab_size, vocab_size // 100 + 2))
            otoks = torch.randint(0, vocab_size, (n_out,), generator=g)
            for tok in otoks.tolist():
                output_bin_counts[r, tok] += 1

    return (
        logits,
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        rep_t,
        freq_t,
        pres_t,
        prompt_bin_mask,
        output_bin_counts,
    )


def _assert_close(actual_npu: torch.Tensor, ref_cpu: torch.Tensor, dtype: torch.dtype):
    actual = actual_npu.cpu()
    if dtype == torch.float32:
        torch.testing.assert_close(actual, ref_cpu, rtol=1e-5, atol=1e-5)
    elif dtype == torch.float16:
        torch.testing.assert_close(actual, ref_cpu, rtol=2e-3, atol=2e-3)
    else:
        torch.testing.assert_close(actual, ref_cpu, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "rep,freq,presence",
    [
        (1.0, 0.0, 0.0),
        (1.25, 0.0, 0.0),
        (0.8, 0.0, 0.0),
        (1.0, 0.35, 0.0),
        (1.0, 0.0, 0.45),
        (1.25, 0.35, 0.0),
        (1.25, 0.0, 0.45),
        (1.0, 0.35, 0.45),
        (1.25, 0.35, 0.45),
    ],
)
@pytest.mark.parametrize("vocab_size", [17, 32, 513, 4096, 4097, 152064])
def test_penalty_combinations_and_vocabs(rep, freq, presence, vocab_size):
    num_tokens = 4
    inputs_cpu = _make_batch(
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        dtype=torch.float32,
        rep_vals=[rep] * num_tokens,
        freq_vals=[freq] * num_tokens,
        pres_vals=[presence] * num_tokens,
        seed=vocab_size + int(rep * 100),
    )
    ref = _reference_apply_penalties(*inputs_cpu)
    inputs_npu = tuple(t.to("npu") for t in inputs_cpu)
    apply_penalties(*inputs_npu)
    torch.npu.synchronize()
    _assert_close(inputs_npu[0], ref, torch.float32)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [513, 32000, 154880])
def test_mixed_requests_and_dtypes(dtype, vocab_size):
    rep_vals = [1.0, 1.3, 1.0, 1.0, 1.2, 1.15, 1.0, 0.85]
    freq_vals = [0.0, 0.0, 0.4, 0.0, 0.25, 0.0, 0.3, -0.2]
    pres_vals = [0.0, 0.0, 0.0, 0.5, 0.0, 0.6, 0.4, 0.35]
    inputs_cpu = _make_batch(
        num_tokens=8,
        vocab_size=vocab_size,
        dtype=dtype,
        rep_vals=rep_vals,
        freq_vals=freq_vals,
        pres_vals=pres_vals,
        seed=42,
    )
    ref = _reference_apply_penalties(*inputs_cpu)
    inputs_npu = tuple(t.to("npu") for t in inputs_cpu)
    apply_penalties(*inputs_npu)
    torch.npu.synchronize()
    _assert_close(inputs_npu[0], ref, dtype)


@pytest.mark.parametrize("spec_len", [2, 4, 8])
@pytest.mark.parametrize("vocab_size", [513, 4097, 154880])
def test_speculative_decoding_draft_counts(spec_len, vocab_size):
    num_reqs = 4
    num_tokens = num_reqs * spec_len
    idx_map = [r for r in range(num_reqs) for _ in range(spec_len)]
    local_pos = [p for _ in range(num_reqs) for p in range(spec_len)]
    inputs_cpu = _make_batch(
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        dtype=torch.float32,
        rep_vals=[1.2, 1.0, 1.3, 1.0],
        freq_vals=[0.3, 0.4, 0.0, 0.0],
        pres_vals=[0.4, 0.0, 0.5, 0.0],
        local_pos_vals=local_pos,
        idx_map_vals=idx_map,
        seed=77 + spec_len,
    )
    ref = _reference_apply_penalties(*inputs_cpu)
    inputs_npu = tuple(t.to("npu") for t in inputs_cpu)
    apply_penalties(*inputs_npu)
    torch.npu.synchronize()
    _assert_close(inputs_npu[0], ref, torch.float32)


def test_empty_batch_is_noop():
    inputs_cpu = _make_batch(0, 152064, torch.float32, [1.2], [0.3], [0.4], seed=1)
    inputs_npu = tuple(t.to("npu") for t in inputs_cpu)
    apply_penalties(*inputs_npu)
    torch.npu.synchronize()
    assert inputs_npu[0].shape == (0, 152064)


@pytest.mark.parametrize("num_tokens", [1, 3, 32, 64])
def test_non_contiguous_logits_stride(num_tokens):
    inputs_cpu = _make_batch(
        num_tokens=num_tokens,
        vocab_size=4097,
        dtype=torch.float32,
        rep_vals=[1.25] * num_tokens,
        freq_vals=[0.2] * num_tokens,
        pres_vals=[0.3] * num_tokens,
        seed=99,
        non_contiguous=True,
    )
    ref = _reference_apply_penalties(*inputs_cpu)
    inputs_npu = tuple(t.to("npu") for t in inputs_cpu)
    apply_penalties(*inputs_npu)
    torch.npu.synchronize()
    _assert_close(inputs_npu[0], ref, torch.float32)


def test_signed_int32_bit31_prompt_mask():
    vocab_size = 128
    logits = torch.full((1, vocab_size), 2.0, dtype=torch.float32)
    idx_map = torch.tensor([0], dtype=torch.int32)
    token_ids = torch.zeros((2,), dtype=torch.int32)
    local_pos = torch.tensor([0], dtype=torch.int32)
    rep = torch.tensor([2.0], dtype=torch.float32)
    freq = torch.tensor([0.0], dtype=torch.float32)
    presence = torch.tensor([0.0], dtype=torch.float32)
    pmask = torch.tensor([[-2147483648, 0, 0, -2147483648]], dtype=torch.int32)
    ocounts = torch.zeros((1, vocab_size), dtype=torch.int32)

    inputs_cpu = (logits, idx_map, token_ids, local_pos, rep, freq, presence, pmask, ocounts)
    ref = _reference_apply_penalties(*inputs_cpu)
    inputs_npu = tuple(t.to("npu") for t in inputs_cpu)
    apply_penalties(*inputs_npu)
    torch.npu.synchronize()
    _assert_close(inputs_npu[0], ref, torch.float32)
    assert float(inputs_npu[0][0, 31].cpu().item()) == pytest.approx(1.0)
    assert float(inputs_npu[0][0, 127].cpu().item()) == pytest.approx(1.0)
    assert float(inputs_npu[0][0, 30].cpu().item()) == pytest.approx(2.0)


def test_adaptive_block_size_policy():
    assert _select_vocab_block_size(1, 152064, 48) == 4096
    assert _select_vocab_block_size(1, 32000, 48) == 1024
    assert _select_vocab_block_size(8, 154880, 48) == 4096
    assert _select_vocab_block_size(128, 152064, 48) == 4096
    assert _select_vocab_block_size(4, 17, 48) == 32
    assert _select_vocab_block_size(4, 513, 48) == 1024


def test_aclgraph_safety_no_host_sync():
    src = inspect.getsource(apply_penalties)
    for forbidden in (".item()", ".cpu()", ".numpy()", ".tolist()", ".any()", ".all()", "synchronize"):
        assert forbidden not in src, f"Forbidden host sync {forbidden!r} in apply_penalties"


def test_fallback_disable_opt_parity(monkeypatch):
    inputs_cpu = _make_batch(
        num_tokens=4,
        vocab_size=4097,
        dtype=torch.float32,
        rep_vals=[1.25, 1.0, 0.85, 1.3],
        freq_vals=[0.3, 0.4, 0.0, 0.2],
        pres_vals=[0.4, 0.0, 0.5, 0.0],
        seed=2026,
    )
    opt_npu = tuple(t.to("npu") for t in inputs_cpu)
    leg_npu = tuple(t.to("npu") for t in inputs_cpu)

    monkeypatch.setenv("VLLM_ASCEND_DISABLE_PENALTIES_OPT", "0")
    apply_penalties(*opt_npu)
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_PENALTIES_OPT", "1")
    apply_penalties(*leg_npu)
    torch.npu.synchronize()
    torch.testing.assert_close(opt_npu[0].cpu(), leg_npu[0].cpu(), rtol=1e-5, atol=1e-5)
