# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.top_k_top_p_sampler import TopKTopPKernel, configure_top_k_top_p, try_apply_top_k_top_p

pytestmark = pytest.mark.skipif(not is_950() or not HAS_TILELANG, reason="TileLang requires Ascend 950")


def _cann_baseline(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> torch.Tensor:
    # aclnnApplyTopKTopP requires ``p`` to share ``logits``' dtype. Both the
    # sampler and this kernel run in FP32, so no cast is needed here.
    if k is None and p is None:
        return logits
    return torch_npu.npu_top_k_top_p(logits, k=k, p=p)


def _assert_matches_cann(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> None:
    """Compare the TileLang kernel with the CANN ``npu_top_k_top_p`` operator.

    For top-k only, we expect exact match.
    For top-p (with or without top-k), we allow small differences due to
    floating-point precision in probability sum calculations.
    """
    expected = _cann_baseline(logits, k, p).cpu()
    actual = try_apply_top_k_top_p(logits, k, p)
    assert actual is not None, "the TileLang path must not fall back for these inputs"
    actual = actual.cpu()
    assert not actual.isnan().any(), "NaN found in the TileLang result"

    expected_kept = expected != float("-inf")
    actual_kept = actual != float("-inf")

    if p is None:
        assert torch.equal(expected_kept, actual_kept), "Top-k retained different token IDs"
    else:
        # Rounding may move the cut, but it must not swap IDs across the cut.
        counts = expected_kept.sum(dim=-1)
        actual_counts = actual_kept.sum(dim=-1)
        changed = (expected_kept ^ actual_kept).sum(dim=-1)
        assert torch.equal(changed, (counts - actual_counts).abs()), "Top-p swapped retained token IDs"
        assert torch.equal(counts == 0, actual_counts == 0), "Top-p changed an empty retain set"
        # Apply the tolerance per row so a large nucleus cannot hide another row's errors.
        assert ((changed <= 3) | (changed * 200 < counts)).all(), (
            f"Top-p mask mismatch: {changed.tolist()} different IDs, CANN kept {counts.tolist()}"
        )

    # Check every retained logit, including positions only TileLang kept.
    source = logits.cpu()
    assert torch.equal(actual[actual_kept].view(torch.int32), source[actual_kept].view(torch.int32))


def test_top_k_top_p_rejects_cold_capture(monkeypatch):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 64, None)
    logits = torch.arange(64, dtype=torch.float32, device=device).unsqueeze(0)
    k = torch.tensor([4], dtype=torch.int32, device=device)
    with monkeypatch.context() as capture:
        capture.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="not warmed"):
            try_apply_top_k_top_p(logits, k, None)
    _assert_matches_cann(logits, k, None)


def test_top_k_top_p_rejects_non_fp32_logits():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 64, None)
    logits = torch.arange(64, dtype=torch.bfloat16, device=device).unsqueeze(0)
    k = torch.tensor([4], dtype=torch.int32, device=device)
    # The sampler always hands over FP32 logits, so anything else falls back
    # to the aclnn path instead of compiling an unwarmed specialization.
    assert try_apply_top_k_top_p(logits, k, None) is None


def test_top_k_top_p_warmup_reuses_executors(monkeypatch):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    registry = JitWarmupRegistry(None)
    configure_top_k_top_p(device, 64, registry)
    registry.warmup()

    def unexpected_compile(self, compile_key):
        pytest.fail(f"Unwarmed runtime specialization: {compile_key}")

    monkeypatch.setattr(TopKTopPKernel, "compile", unexpected_compile)
    for rows in (1, 3):
        logits = torch.arange(64, dtype=torch.float32).repeat(rows, 1).to(device)
        k = torch.full((rows,), 4, dtype=torch.int32, device=device)
        p = torch.full((rows,), 0.9, dtype=torch.float32, device=device)
        _assert_matches_cann(logits, k, None)
        _assert_matches_cann(logits, None, p)
        _assert_matches_cann(logits, k, p)


def test_profile_and_warmup_share_top_k_top_p_executors(monkeypatch):
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    registry = JitWarmupRegistry(None)
    calls = []
    original = TopKTopPKernel.compile

    def record(self, compile_key):
        calls.append(compile_key)
        original(self, compile_key)

    monkeypatch.setattr(TopKTopPKernel, "compile", record)
    configure_top_k_top_p(device, 64, registry)
    assert not calls
    logits = torch.arange(64, dtype=torch.float32, device=device).unsqueeze(0)
    k = torch.tensor([50], dtype=torch.int32, device=device)
    p = torch.tensor([0.9], device=device)
    assert try_apply_top_k_top_p(logits, k, p) is not None
    assert calls == [(True, True)]
    registry.warmup()
    registry.warmup()
    assert sorted(calls) == [(False, True), (True, False), (True, True)]

    # A different aligned vocabulary must not trigger an unseen specialization.
    other = torch.empty((1, 128), device=device)
    assert try_apply_top_k_top_p(other, k, p) is None
    configure_top_k_top_p(device, 65, registry)
    assert try_apply_top_k_top_p(logits, k, p) is None
    assert len(calls) == 3


@pytest.mark.parametrize("vocab_size", [64, 320])
def test_top_k_top_p_accuracy(vocab_size):
    """Match the aclnn operator this kernel replaces, across the shape sweep."""
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    registry = JitWarmupRegistry(None)
    configure_top_k_top_p(device, vocab_size, registry)
    registry.warmup()

    rows = 8
    generator = torch.Generator().manual_seed(20261214)
    k = torch.tensor(
        [1, 2, 3, 8, vocab_size // 2, vocab_size - 1, vocab_size, vocab_size],
        dtype=torch.int32,
        device=device,
    )
    # ``p`` stays inside (0, 1): production passes ``None`` instead of 1.0 to
    # disable top-p, and the kernel treats ``p >= 1`` as disabled either way.
    p = torch.tensor([1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999], device=device)

    # Cover both small and large logit gaps, including the renormalized
    # top-k -> top-p path, rather than testing only uniform random inputs.
    for scale in (1e-3, 1.0, 20.0):
        logits_cpu = torch.randn(rows, vocab_size, generator=generator) * scale
        logits = logits_cpu.to(device)
        _assert_matches_cann(logits, k, None)
        _assert_matches_cann(logits, None, p)
        _assert_matches_cann(logits, k, p)

    # A non-power-of-two chunk count and extreme values exercise numerical
    # limits while retaining the CANN operator's mask semantics.
    edge_cpu = torch.full((4, vocab_size), float("-inf"), dtype=torch.float32)
    ordered = torch.arange(vocab_size, dtype=torch.float32) * 0.5 - 100.0
    edge_cpu[0] = ordered
    edge_cpu[1] = ordered.flip(0)
    edge_cpu[2, :8] = torch.tensor([1000, -1000, 100, -100, 6, 5, 4, 3])
    edge_cpu[3] = torch.randn(vocab_size, generator=generator) * 1e-3
    edge_cpu[3, vocab_size // 2 :] = float("-inf")
    edge = edge_cpu.to(device)
    edge_k = torch.tensor([vocab_size, 8, 8, 1], dtype=torch.int32, device=device)
    edge_p = torch.tensor([0.9, 0.5, 0.5, 1e-4], device=device)
    _assert_matches_cann(edge, edge_k, None)
    _assert_matches_cann(edge, None, edge_p)
    _assert_matches_cann(edge, edge_k, edge_p)

    # Top-k keeps every value equal to its threshold; the top-p boundary then
    # falls inside a tie block.
    tied_cpu = torch.full((2, vocab_size), -20.0, dtype=torch.float32)
    tied_cpu[0, :8] = torch.tensor([6, 5, 4, 4, 4, 3, 2, 1])
    tied_cpu[1, :8] = torch.tensor([4, 4, 4, 4, 3, 2, 1, 0])
    tied = tied_cpu.to(device)
    _assert_matches_cann(tied[:1], torch.tensor([3], dtype=torch.int32, device=device), None)
    _assert_matches_cann(
        tied[1:],
        torch.tensor([4], dtype=torch.int32, device=device),
        torch.tensor([0.9999], device=device),
    )


def test_top_k_top_p_keeps_high_token_ids_on_top_p_ties():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 1024, None)
    logits = torch.zeros((1, 1024), dtype=torch.float32, device=device)
    p = torch.tensor([0.5], device=device)
    actual = try_apply_top_k_top_p(logits, None, p)
    assert actual is not None
    expected = torch_npu.npu_top_k_top_p(logits, k=None, p=p)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    kept = (actual.cpu()[0] != float("-inf")).nonzero().flatten()
    assert kept.tolist() == list(range(512, 1024))


def test_top_k_nonpositive_disables_top_k_filter():
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 64, None)
    logits = torch.randn((2, 64), device=device)
    k = torch.zeros(2, dtype=torch.int32, device=device)
    actual = try_apply_top_k_top_p(logits, k, None)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), logits.cpu(), rtol=0, atol=0)


def test_top_p_orders_raw_logits_before_breaking_ties():
    """Distinct FP32 logits can become equal when the row maximum is subtracted."""
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 64, None)
    logits = torch.full((3, 64), float("-inf"), dtype=torch.float32)
    high = 1.0 + torch.finfo(torch.float32).eps
    logits[:, :3] = torch.tensor([[10.0, high, 1.0], [10.0, 1.0, high], [10.0, 1.0, 1.0]])
    shifted = logits[:, 1:3] - logits[:, :1]
    assert torch.equal(shifted[:, 0], shifted[:, 1])

    # The maximum alone has probability ~0.999753. One more token crosses p.
    logits = logits.to(device)
    p = torch.full((3,), 0.9998, dtype=torch.float32, device=device)
    reference = _cann_baseline(logits, None, p)
    actual = try_apply_top_k_top_p(logits, None, p)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=0, atol=0)
    # Higher token IDs win only when the original logits are identical.
    assert torch.isfinite(actual.cpu()).nonzero().tolist() == [[0, 0], [0, 1], [1, 0], [1, 2], [2, 0], [2, 2]]


def test_top_k_search_keeps_ties_before_top_p():
    """An exact survivor count can stop top-k, but a tied maximum can still need top-p."""
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    configure_top_k_top_p(device, 64, None)
    logits = torch.full((4, 64), float("-inf"), dtype=torch.float32)
    logits[:, :4] = torch.tensor([[-1, -1, -1, -2], [6, 5, 5, 4], [4, 3, 2, 1], [3, 2, -1, -2]], dtype=torch.float32)
    logits = logits.to(device)
    k = torch.tensor([1, 2, 2, 2], dtype=torch.int32, device=device)
    p = torch.tensor([0.5, 0.95, 0.7, 0.95], device=device)
    for prob in (None, p):
        expected = _cann_baseline(logits, k, prob)
        actual = try_apply_top_k_top_p(logits, k, prob)
        assert actual is not None
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_top_k_top_p_candidate_collisions():
    """Two, three and four winners in a lane exercise both cache limits."""
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    vocab_size = 32768
    configure_top_k_top_p(device, vocab_size, None)
    logits = torch.full((6, vocab_size), float("-inf"), dtype=torch.float32)
    logits[:, 1] = 1.0
    logits[0, [0, 64, 8192, 8256]] = 3.0
    logits[1, [0, 64, 128, 8192]] = 3.0
    logits[2, [0, 64, 128, 192]] = 3.0
    # The fourth value ties across the cut. All five winners must enter top-p.
    logits[3, [0, 64, 128, 192, 256]] = 3.0
    # With k=1, top-p can still split tied maxima on either cache path.
    logits[4, [0, 64]] = 3.0
    logits[5, [0, 64, 128]] = 3.0
    logits = logits.to(device)
    k = torch.tensor([4, 4, 4, 4, 1, 1], dtype=torch.int32, device=device)
    p = torch.tensor([0.625, 0.625, 0.625, 0.625, 0.4, 0.4], device=device)
    for prob in (None, p):
        expected = _cann_baseline(logits, k, prob)
        actual = try_apply_top_k_top_p(logits, k, prob)
        assert actual is not None
        assert torch.equal(actual.cpu(), expected.cpu())
