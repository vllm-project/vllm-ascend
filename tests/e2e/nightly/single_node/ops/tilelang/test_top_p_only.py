# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang import top_p_only_sampler as sampler
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p

pytestmark = pytest.mark.skipif(
    not (HAS_TILELANG and is_950()),
    reason="requires TileLang on Ascend 950",
)


@pytest.fixture(autouse=True)
def _isolated_kernel(monkeypatch):
    monkeypatch.setattr(sampler, "_sampling_enabled", lambda: True)
    monkeypatch.setattr(sampler.TopPOnlyKernel, "_by_device", {})


def _apply_tilelang(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    with patch.object(
        torch_npu,
        "npu_top_k_top_p",
        side_effect=AssertionError("pure top-p fell back to CANN"),
    ):
        result = apply_top_k_top_p(logits, None, p)
    kernel = sampler.TopPOnlyKernel._by_device.get((logits.device, logits.shape[1]))
    assert kernel is not None and kernel._executor is not None, "pure top-p did not execute the TileLang executor"
    return result


def _assert_matches_cann(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    actual = _apply_tilelang(logits, p)
    assert actual is not None
    actual = actual.cpu()
    logits_cpu = logits.cpu()
    assert not actual.isnan().any()

    # vLLM defines p >= 1 as a no-op; CANN can still drop zero-weight tail tokens.
    keep_all = p.cpu() >= 1.0
    if keep_all.any():
        assert torch.equal(actual[keep_all].view(torch.int32), logits_cpu[keep_all].view(torch.int32))
    active = ~keep_all
    if not active.any():
        return actual

    active_device = active.to(logits.device)
    expected = torch_npu.npu_top_k_top_p(logits[active_device], p=p[active_device]).cpu()
    expected_kept = expected != float("-inf")
    actual_kept = actual[active] != float("-inf")
    counts = expected_kept.sum(dim=-1)
    actual_counts = actual_kept.sum(dim=-1)
    changed = (expected_kept ^ actual_kept).sum(dim=-1)
    assert torch.equal(changed, (counts - actual_counts).abs()), "top-p swapped retained token IDs"
    assert torch.equal(counts == 0, actual_counts == 0), "top-p changed an empty retain set"
    assert ((changed <= 3) | (changed * 200 < counts)).all(), "top-p mask mismatch"
    assert torch.equal(actual[active][actual_kept].view(torch.int32), logits_cpu[active][actual_kept].view(torch.int32))
    return actual


@pytest.mark.parametrize("vocab_size", [64, 320, 1024])
def test_top_p_only_accuracy(vocab_size):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    rows = 12
    generator = torch.Generator().manual_seed(20261225)
    p = torch.tensor(
        [1e-9, 1e-8, 1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 1.0 - 1e-7, 1.0],
        device=device,
    )
    for scale in (1e-3, 1.0, 20.0):
        logits = (torch.randn(rows, vocab_size, generator=generator) * scale).to(device)
        _assert_matches_cann(logits, p)

    tail = torch.empty(rows, vocab_size).exponential_(1.0 / 0.4, generator=generator)
    _assert_matches_cann((50.0 - tail).to(device), p)

    edge_cpu = torch.full((4, vocab_size), float("-inf"), dtype=torch.float32)
    ordered = torch.arange(vocab_size, dtype=torch.float32) * 0.5 - 100.0
    edge_cpu[0] = ordered
    edge_cpu[1] = ordered.flip(0)
    edge_cpu[2, :8] = torch.tensor([1000, -1000, 100, -100, 6, 5, 4, 3], dtype=torch.float32)
    edge_cpu[3] = torch.randn(vocab_size, generator=generator) * 1e-3
    edge_cpu[3, vocab_size // 2 :] = float("-inf")
    edge = edge_cpu.to(device)
    edge_p = torch.tensor([0.9, 0.5, 0.5, 1e-4], device=device)
    _assert_matches_cann(edge, edge_p)


@pytest.mark.parametrize("vocab_size", [64, 8256])
def test_top_p_only_extreme_small_and_nonpositive_p(vocab_size):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    logits = torch.full((5, vocab_size), float("-inf"), dtype=torch.float32)
    logits[0].zero_()
    logits[1].fill_(1.0)
    logits[2] = torch.arange(vocab_size, 0, -1, dtype=torch.float32)
    logits[3].zero_()
    logits[3, 0] = 20.0
    logits[3, -1] = 20.0
    logits[4].zero_()
    logits[4, 1] = 20.0
    logits[4, -2] = 20.0
    p = torch.tensor([1e-9, 1e-8, 1e-9, 0.0, -1.0], dtype=torch.float32)

    actual = _apply_tilelang(logits.to(device), p.to(device)).cpu()
    expected_indices = [vocab_size - 1, vocab_size - 1, 0, vocab_size - 1, vocab_size - 2]
    expected_values = [0.0, 1.0, float(vocab_size), 20.0, 20.0]
    for row, (index, value) in enumerate(zip(expected_indices, expected_values, strict=True)):
        kept = torch.isfinite(actual[row])
        assert kept.sum().item() == 1
        assert kept[index]
        assert actual[row, index].item() == value


@pytest.mark.parametrize("vocab_size", [129280, 151936, 248320, 262208])
def test_top_p_only_large_vocab_and_multichunk_ties(vocab_size):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    rows = 4
    generator = torch.Generator().manual_seed(20261226)
    logits = torch.randn(rows, vocab_size, generator=generator) * 20.0
    logits[1].zero_()
    tail = torch.empty(vocab_size).exponential_(1.0 / 0.4, generator=generator)
    logits[2] = 50.0 - tail
    logits[3].fill_(float("-inf"))
    logits[3, ::8] = torch.randn((vocab_size + 7) // 8, generator=generator)
    p = torch.tensor([0.9, 0.5, 0.9999, 1.0], device=device)

    actual = _assert_matches_cann(logits.to(device), p)
    tie_kept = torch.isfinite(actual[1])
    first_kept = vocab_size - vocab_size // 2
    assert tie_kept.sum().item() == vocab_size // 2
    assert not tie_kept[:first_kept].any()
    assert tie_kept[first_kept:].all()


def test_top_p_only_keeps_high_token_ids_on_ties():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    logits = torch.zeros((1, 1024), dtype=torch.float32, device=device)
    p = torch.tensor([0.5], device=device)
    actual = _apply_tilelang(logits, p)
    assert actual is not None
    expected = torch_npu.npu_top_k_top_p(logits, p=p)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    kept = (actual.cpu()[0] != float("-inf")).nonzero().flatten()
    assert kept.tolist() == list(range(512, 1024))


def test_top_p_only_orders_raw_logits_before_breaking_ties():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    logits = torch.full((3, 64), float("-inf"), dtype=torch.float32, device=device)
    high = 1.0 + torch.finfo(torch.float32).eps
    logits[:, :3] = torch.tensor([[10.0, high, 1.0], [10.0, 1.0, high], [10.0, 1.0, 1.0]])
    logits = logits.to(device)
    p = torch.full((3,), 0.9998, dtype=torch.float32, device=device)
    actual = _apply_tilelang(logits, p)
    assert actual is not None
    expected = torch_npu.npu_top_k_top_p(logits, p=p)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_top_p_only_multiple_vocab_sizes_same_device():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    for vocab_size in (64, 320):
        logits = torch.randn((4, vocab_size), generator=torch.Generator().manual_seed(vocab_size)).to(device)
        p = torch.full((4,), 0.95, dtype=torch.float32, device=device)
        actual = _apply_tilelang(logits, p)
        assert actual is not None
        assert actual.shape == logits.shape
        kernel = sampler.TopPOnlyKernel._by_device.get((device, vocab_size))
        assert kernel is not None and kernel._executor is not None


def test_top_p_only_treats_nan_logits_as_neg_inf():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    generator = torch.Generator().manual_seed(20261228)
    logits = (torch.randn((3, 128), generator=generator) * 3).to(device)
    logits[0, 17] = float("nan")
    logits[1, :] = float("nan")
    p = torch.full((3,), 0.95, dtype=torch.float32, device=device)
    sanitized = torch.where(torch.isnan(logits), torch.full_like(logits, float("-inf")), logits)
    expected = _apply_tilelang(sanitized, p).cpu()
    actual = _apply_tilelang(logits, p).cpu()
    assert not actual.isnan().any()
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual[2]).any()
