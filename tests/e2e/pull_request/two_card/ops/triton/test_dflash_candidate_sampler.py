# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _log1p_neg_stable
from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as dflash2_speculator

import vllm_ascend.patch.worker.patch_dflash_speculator  # noqa: F401


@triton.jit
def _stable_gumbel_kernel(uniform_ptr, output_ptr, size: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    uniform = tl.load(uniform_ptr + offsets, offsets < size, other=0.5)
    noise = -tl.log(-_log1p_neg_stable(uniform))
    tl.store(output_ptr + offsets, noise, offsets < size)


def test_stable_gumbel_matches_fp64_reference():
    """Compile the shared transform on NPU and check both tails and its branch."""
    uniform = torch.tensor(
        [2.0**-31, 2.0**-24, 1e-4, 0.24999999, 0.25, 0.25000003, 0.5, 1.0 - 2.0**-24],
        dtype=torch.float32,
    )
    reference = -torch.log(-torch.log1p(-uniform.double()))
    device_uniform = uniform.to("npu")
    output = torch.empty_like(device_uniform)
    _stable_gumbel_kernel[(1,)](device_uniform, output, uniform.numel(), BLOCK=16)
    actual = output.cpu().double()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, atol=4e-6, rtol=2e-6)


def _make_draft_logits(num_reqs, steps, vocab, device):
    fill = -float("inf")
    cache_cls = getattr(dflash2_speculator, "DraftLogitsCache", None)
    if cache_cls is None:
        logits = torch.full((num_reqs, steps, vocab), fill, device=device)
        return logits, logits

    cache = cache_cls(num_reqs, steps, vocab, dtype=torch.get_default_dtype(), fill=fill, device=device)
    return cache, cache.values


@pytest.mark.parametrize("topk,probabilistic", [(32, False), (3, True)])
def test_candidate_walk_nan_rows(topk, probabilistic):
    device = torch.device("npu")
    num_reqs, steps = 2, 3
    vocab = num_reqs * steps * topk
    candidates = torch.arange(vocab).reshape(num_reqs, steps, topk)
    scores = torch.full((num_reqs, steps, topk, topk), -torch.inf)
    scores[..., 0] = 0
    scores[:, 0, 0] = torch.nan
    # Greedy: the first NaN beats +inf, then its successor row has a finite tie.
    scores[0, 1, 0, :3] = torch.tensor([torch.inf, torch.nan, torch.nan])
    scores[0, 2, 1, 1:3] = 1

    sampler = dflash2_speculator.CandidateSampler(num_reqs, steps, topk, device)
    tokens = torch.empty(num_reqs * steps, dtype=torch.int64, device=device)
    draft_logits = _make_draft_logits(num_reqs, steps, vocab, device)[0] if probabilistic else None
    sampler.sample(
        candidates.to(device),
        scores.to(device),
        num_reqs,
        torch.arange(steps, device=device).repeat(num_reqs),
        torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(steps),
        torch.tensor([0.0, 1.0], device=device),
        torch.arange(num_reqs, dtype=torch.int64, device=device),
        tokens,
        draft_logits,
        use_fp64=False,
    )
    selected = tokens.cpu().reshape(num_reqs, steps) - candidates[..., 0]
    assert selected.tolist() == [[0, 1, 1], [0, 0, 0]]
