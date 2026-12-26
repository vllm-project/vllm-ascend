# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card NPU Triton tests for Round 2 fused Markov add + TopK/LSE."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree import topk_lse_v2

_VOCAB = 129280
_TOPK = 8
# Covers BS=1 (1,8,13,20,27) plus BS=2 B23/K8 (40) and B31/K8 (54) frontiers.
_M_CASES = [1, 8, 13, 20, 27, 40, 54]


def _probe_fused_bias_api():
    """Locate whichever Round 2 fused (base + markov_bias) entry point exists."""
    sel_fn = topk_lse_v2.select_candidates_topk_lse_v2
    if "bias" in inspect.signature(sel_fn).parameters:
        return "kwarg", sel_fn
    for name in ("topk_lse_add_v2", "select_candidates_with_bias", "select_candidates_topk_lse_bias"):
        fn = getattr(topk_lse_v2, name, None)
        if callable(fn):
            return name, fn
    return None, None


class _KernelSpy:
    """Proxy for Triton JITFunction subscript launches ``kernel[grid](...)``."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.calls = 0

    def __getitem__(self, grid):
        self.calls += 1
        return self._kernel[grid]


def _call_fused_bias(kind: str, fn, base: torch.Tensor, bias: torch.Tensor, k: int):
    if kind == "kwarg":
        return fn(base, k, bias=bias)
    params = inspect.signature(fn).parameters
    if "width" in params:
        return fn(base, bias, width=k)
    if "k" in params:
        return fn(base, bias, k=k)
    return fn(base, bias, k)


def _reference_corrected(base: torch.Tensor, bias: torch.Tensor, k: int):
    """Preserve BF16 rounding after Markov bias add, then call baseline topk_lse_v2."""
    corrected = (base.float() + bias.float()).to(torch.bfloat16)
    return topk_lse_v2.select_candidates_topk_lse_v2(corrected, k)


def _make_base_and_bias(m: int, v: int, seed: int = 2026):
    gen = torch.Generator(device="cpu").manual_seed(seed + m)
    base = (torch.randn((m, v), generator=gen, dtype=torch.float32) * 2.0).to(torch.bfloat16).npu()
    bias = (torch.randn((m, v), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).npu()
    return base, bias


def _assert_topk_close(actual_scores, actual_ids, ref_scores, ref_ids, *, v: int, label: str):
    assert actual_scores.shape == ref_scores.shape
    assert actual_ids.shape == ref_ids.shape
    assert torch.all((actual_ids >= 0) & (actual_ids < v)), f"{label}: token ID out of range [0, {v})"
    torch.testing.assert_close(actual_scores.float(), ref_scores.float(), atol=1e-4, rtol=1e-4)
    # Scores are sorted descending; identical top-K values must select identical lower IDs.
    torch.testing.assert_close(actual_ids.long(), ref_ids.long(), atol=0, rtol=0)


@pytest.mark.parametrize("m", _M_CASES)
@torch.inference_mode()
def test_topk_lse_v2_baseline_geometry_and_correctness(m):
    """Baseline TopK/LSE correctness across R1/R2 M cases including M=40/54."""
    base, bias = _make_base_and_bias(m, _VOCAB)
    corrected = (base.float() + bias.float()).to(torch.bfloat16)
    scores, ids, _ = topk_lse_v2.select_candidates_topk_lse_v2(corrected, _TOPK)

    geom = topk_lse_v2._split_geometry(m, _VOCAB, _TOPK)
    print(f"[topk_lse_v2] M={m} V={_VOCAB} K={_TOPK} split_geometry={geom}")
    if m <= 32:
        assert geom is not None, f"Expected fused split geometry for M={m}"

    log_probs = torch.log_softmax(corrected.float(), dim=-1)
    ref_vals, ref_ids = corrected.topk(_TOPK, dim=-1, largest=True, sorted=True)
    ref_scores = log_probs.gather(-1, ref_ids)
    assert torch.all((ids >= 0) & (ids < _VOCAB))
    torch.testing.assert_close(scores.float(), ref_scores.float(), atol=1e-4, rtol=1e-4)
    # Verify selected IDs match the top-K values (allowing tie reordering only when scores are equal).
    actual_vals = corrected.gather(-1, ids.long())
    torch.testing.assert_close(actual_vals.float(), ref_vals.float(), atol=0, rtol=0)


@pytest.mark.parametrize("m", _M_CASES)
@torch.inference_mode()
def test_topk_lse_r2_fused_bias_matches_separate_add(m):
    """Fused (base + markov_bias) TopK/LSE must match separate BF16 add + topk_lse_v2."""
    kind, fused_fn = _probe_fused_bias_api()
    if fused_fn is None:
        pytest.skip("Round 2 fused bias TopK/LSE API (bias= / topk_lse_add_v2) not available yet")

    base, bias = _make_base_and_bias(m, _VOCAB)
    ref_scores, ref_ids, _ = _reference_corrected(base, bias, _TOPK)

    # Confirm fused execution stays on the split-TopK/LSE kernel even for M=40/54.
    spy = _KernelSpy(topk_lse_v2._split_topk_lse)
    with patch.object(topk_lse_v2, "_split_topk_lse", spy):
        result = _call_fused_bias(kind, fused_fn, base, bias, _TOPK)
    fused_scores, fused_ids = result[0], result[1]

    if m in (40, 54):
        assert topk_lse_v2._split_geometry(m, _VOCAB, _TOPK) is not None, (
            f"Round 2 requires fused geometry without fallback for M={m}"
        )
        assert spy.calls > 0, f"Expected fused _split_topk_lse kernel call for M={m}"

    _assert_topk_close(fused_scores, fused_ids, ref_scores, ref_ids, v=_VOCAB, label=f"fused M={m}")


@pytest.mark.parametrize("m", [1, 13, 20, 40])
@torch.inference_mode()
def test_topk_lse_r2_npu_graph_capture_and_replay(m):
    """Capture fused TopK/LSE on a non-default stream and verify replay stability."""
    kind, fused_fn = _probe_fused_bias_api()
    use_fused = fused_fn is not None and topk_lse_v2._split_geometry(m, _VOCAB, _TOPK) is not None

    base_buf, bias_buf = _make_base_and_bias(m, _VOCAB, seed=3000)
    corrected_buf = (base_buf.float() + bias_buf.float()).to(torch.bfloat16)

    def _run():
        if use_fused:
            out = _call_fused_bias(kind, fused_fn, base_buf, bias_buf, _TOPK)
            return out[0], out[1]
        out = topk_lse_v2.select_candidates_topk_lse_v2(corrected_buf, _TOPK)
        return out[0], out[1]

    capture_stream = torch.npu.Stream()
    capture_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(capture_stream):
        geom = topk_lse_v2._split_geometry(m, _VOCAB, _TOPK)
        if geom is not None:
            topk_lse_v2.reserve_candidates(base_buf.device, m, _TOPK, geom[0])
        _ = _run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture_stream):
            out_scores, out_ids = _run()
    torch.npu.current_stream().wait_stream(capture_stream)

    scores_ptr, ids_ptr = out_scores.data_ptr(), out_ids.data_ptr()
    for replay in range(3):
        nb, nbias = _make_base_and_bias(m, _VOCAB, seed=4000 + replay * 101)
        base_buf.copy_(nb)
        bias_buf.copy_(nbias)
        corrected_buf.copy_((nb.float() + nbias.float()).to(torch.bfloat16))
        graph.replay()
        torch.npu.current_stream().synchronize()

        assert out_scores.data_ptr() == scores_ptr
        assert out_ids.data_ptr() == ids_ptr
        ref_scores, ref_ids, _ = _reference_corrected(base_buf, bias_buf, _TOPK)
        _assert_topk_close(out_scores, out_ids, ref_scores, ref_ids, v=_VOCAB, label=f"graph M={m} r={replay}")


@torch.inference_mode()
def test_topk_lse_r2_all_neginf_nan_and_single_valid_rows():
    """Verify safe IDs and no NaN corruption on degenerate capture/mask rows."""
    kind, fused_fn = _probe_fused_bias_api()
    m = 4
    base = torch.full((m, _VOCAB), float("-inf"), dtype=torch.bfloat16, device="npu")
    bias = torch.zeros((m, _VOCAB), dtype=torch.bfloat16, device="npu")

    # Row 0: completely -inf (masked dummy/capture row).
    # Row 1: mixed NaN, +inf and valid finite candidates.
    base[1, 10] = float("nan")
    base[1, 20] = float("inf")
    base[1, 100 : 100 + _TOPK] = torch.linspace(4.0, 1.0, _TOPK, dtype=torch.bfloat16, device="npu")
    # Row 2: single finite candidate, rest -inf.
    base[2, 777] = torch.tensor(3.5, dtype=torch.bfloat16, device="npu")
    # Row 3: normal finite logits.
    torch.manual_seed(99)
    base[3] = torch.randn((_VOCAB,), dtype=torch.bfloat16, device="npu")

    if fused_fn is not None:
        out = _call_fused_bias(kind, fused_fn, base, bias, _TOPK)
        scores, ids = out[0], out[1]
    else:
        corrected = (base.float() + bias.float()).to(torch.bfloat16)
        scores, ids, _ = topk_lse_v2.select_candidates_topk_lse_v2(corrected, _TOPK)

    assert torch.all((ids >= 0) & (ids < _VOCAB)), "Invalid token ID leaked from degenerate rows"
    assert not torch.isnan(scores).any(), "NaN leaked into normalized top-K scores"
    # Row 0 (all -inf) must remain finite uniform (-log(V)) or explicitly -inf (no NaN/+inf).
    row0 = scores[0].float()
    assert not torch.isnan(row0).any() and not torch.isposinf(row0).any()
    # Row 1 must select the finite candidates [100..107], excluding NaN/+inf.
    assert ids[1].cpu().tolist() == list(range(100, 100 + _TOPK))
    # Row 2 must place the single finite candidate 777 at rank 0 with log-prob 0.0.
    assert int(ids[2, 0].item()) == 777
    torch.testing.assert_close(scores[2, 0].float(), torch.tensor(0.0, device="npu"), atol=1e-4, rtol=1e-4)
