# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU golden, NPUGraph, and zero-recompilation tests for topk_topp_pyramid."""

from __future__ import annotations

import pytest
import torch
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.topk_topp_pyramid import (
    _MAX_CACHED_STREAMS,
    _apply_mask_scatter_kernel,
    _fallback_hist_kernel,
    _fallback_radix_kernel,
    _fallback_reduce_kernel,
    _pyramid_stats_kernel,
    _PyramidWorkspacePool,
    _select_fast_kernel,
    apply_top_k_top_p_triton_ascend,
    can_use_topk_topp_pyramid,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p


def _ref_stable_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Stable-sort reference matching apply_top_k_top_p_pytorch with deterministic highest-ID tie keeping."""
    if k is None and p is None:
        return logits.clone()
    logits_f = logits.clone()
    logits_sort, logits_idx = logits_f.sort(dim=-1, descending=False, stable=True)
    if k is not None:
        top_k_pos = logits_sort.size(1) - k.to(torch.long).clamp(1, logits_sort.size(1))
        top_k_thresh = logits_sort.gather(1, top_k_pos.unsqueeze(dim=1))
        logits_sort.masked_fill_(logits_sort < top_k_thresh, float("-inf"))
    if p is not None:
        probs_sort = logits_sort.float().softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = probs_sum <= (1.0 - p.float().unsqueeze(dim=1))
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, float("-inf"))
    return logits_f.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def _ref_with_mask_value(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    if k is None and p is None:
        return logits.clone()
    if mask_value == float("-inf"):
        return apply_top_k_top_p_pytorch(logits.clone(), k=k, p=p)
    input_neginf = torch.isneginf(logits)
    all_neginf = input_neginf.all(dim=-1, keepdim=True)
    sentinel = torch.finfo(logits.dtype).min
    sanitized = torch.where(input_neginf, sentinel, logits)
    out = apply_top_k_top_p_pytorch(sanitized, k=k, p=p)
    masked = torch.isneginf(out)
    out = torch.where(masked, mask_value, out)
    out = torch.where(input_neginf & ~masked, float("-inf"), out)
    return torch.where(all_neginf, float("-inf"), out)


def _kernel_cache_count(kernel) -> int:
    # Ascend's Triton 3.2 runtime uses cache[device]; Triton 3.6.0.post2 stores
    # a 5-field tuple per device in device_caches where entry[0] holds compiled variants.
    if hasattr(kernel, "device_caches"):
        return sum(len(entry[0]) for entry in kernel.device_caches.values())
    return sum(len(cache) for cache in getattr(kernel, "cache", {}).values())


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("rows", "vocab", "dtype", "scale", "k_val", "p_val", "mask_value"),
    [
        (8, 248320, torch.float32, 1.0, 20, 0.95, float("-inf")),
        (8, 248320, torch.float32, 4.0, None, 0.5, float("-inf")),
        (4, 248320, torch.float32, 1.0, 20, 0.95, -100.0),
        (4, 32000, torch.float32, 1.0, 200, 0.95, float("-inf")),
        (4, 151936, torch.float32, 1.0, 50, None, float("-inf")),
    ],
)
def test_topk_topp_pyramid_matches_reference_bit_exact(
    rows: int,
    vocab: int,
    dtype: torch.dtype,
    scale: float,
    k_val: int | None,
    p_val: float | None,
    mask_value: float,
) -> None:
    init_device_properties_triton()
    dev = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(42)
    logits = (torch.randn((rows, vocab), generator=gen, dtype=dtype) * scale).to(dev)
    k = None if k_val is None else torch.full((rows,), k_val, dtype=torch.int32, device=dev)
    p = None if p_val is None else torch.full((rows,), p_val, dtype=torch.float32, device=dev)

    got = apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=p, mask_value=mask_value)
    ref = _ref_with_mask_value(logits, k=k, p=p, mask_value=mask_value)
    torch.npu.synchronize()
    assert torch.equal(got, ref)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_bf16_ties_and_wide_radix_nucleus() -> None:
    """Verify BF16 equal-value tie positions, tie-free fallback elementwise parity, and wide nucleus."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(42)

    # BF16 at V=248,320 produces identical BF16 logits right on the top-p boundary.
    # Because upstream apply_top_k_top_p_pytorch calls torch.sort(..., stable=False),
    # compare retained token indices elementwise against the stable-sort reference
    # (descending token-ID tie order) and multiset values against apply_top_k_top_p_pytorch.
    logits_bf16 = torch.randn((4, 248320), generator=gen, dtype=torch.bfloat16).to(dev)
    k = torch.full((4,), 20, dtype=torch.int32, device=dev)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    got_bf16 = apply_top_k_top_p_triton_ascend(logits_bf16.clone(), k=k, p=p)
    ref_bf16_stable = _ref_stable_top_k_top_p(logits_bf16, k=k, p=p)
    ref_bf16 = _ref_with_mask_value(logits_bf16, k=k, p=p)
    torch.npu.synchronize()
    assert torch.equal(got_bf16, ref_bf16_stable)
    for r in range(4):
        got_vals = got_bf16[r][torch.isfinite(got_bf16[r])].sort().values
        ref_vals = ref_bf16[r][torch.isfinite(ref_bf16[r])].sort().values
        assert torch.equal(got_vals, ref_vals)

    # Tie-free wide-nucleus fallback (~500 kept distinct tokens > TIER_K=128):
    # validates exact elementwise mask and value parity on the radix fallback path.
    vocab_tf = 32000
    distinct = torch.linspace(-8.0, 2.0, vocab_tf, dtype=torch.float32)
    distinct[-500:] = torch.linspace(4.0, 6.0, 500, dtype=torch.float32)
    perm = torch.randperm(vocab_tf, generator=gen)
    logits_tf = distinct[perm].unsqueeze(0).to(dev)
    p_tf = torch.tensor([0.90], dtype=torch.float32, device=dev)
    got_tf = apply_top_k_top_p_triton_ascend(logits_tf.clone(), k=None, p=p_tf)
    ref_tf = _ref_with_mask_value(logits_tf, k=None, p=p_tf)
    torch.npu.synchronize()
    assert int(torch.isfinite(got_tf).sum().item()) > 128
    assert torch.equal(got_tf, ref_tf)

    # Wide-nucleus top-p-only fallback (B=8, V=248,320, scale=4.0, p=0.95, ~2.1K-3.8K kept):
    # every row must match bit-for-bit except at most one boundary token whose reference
    # inclusive CDF sits within FP32 multi-split reduction rounding (1e-5) of 1 - p
    # (e.g. seed=42 row 6 token 192071 sits ~1.8e-8 / 0.22 FP32 ULP from 1 - 0.95).
    gen_fb = torch.Generator(device="cpu").manual_seed(42)
    logits_fb = (torch.randn((8, 248320), generator=gen_fb, dtype=torch.float32) * 4.0).to(dev)
    p_fb = torch.full((8,), 0.95, dtype=torch.float32, device=dev)
    got_fb = apply_top_k_top_p_triton_ascend(logits_fb.clone(), k=None, p=p_fb)
    ref_fb = _ref_with_mask_value(logits_fb, k=None, p=p_fb)
    torch.npu.synchronize()
    diff_mask = got_fb != ref_fb
    for r in range(8):
        diff_cols = diff_mask[r].nonzero(as_tuple=False).flatten()
        assert diff_cols.numel() <= 1
        if diff_cols.numel() == 1:
            col = int(diff_cols[0].item())
            assert got_fb[r, col].item() in (logits_fb[r, col].item(), float("-inf"))
            vals_s, idx_s = logits_fb[r].sort(descending=False, stable=True)
            cdf_s = vals_s.softmax(dim=-1).cumsum(dim=-1)
            pos = int((idx_s == col).nonzero(as_tuple=False).item())
            assert abs(float(cdf_s[pos].item()) - float((1.0 - p_fb[r]).item())) <= 1e-5

    # Wide flat N(0, 1) top-p-only distribution (~184K kept tokens) triggers radix fallback;
    # kept probability mass matches within tight FP32 accumulation tolerance.
    logits_flat = torch.randn((4, 248320), generator=gen, dtype=torch.float32).to(dev)
    got_flat = apply_top_k_top_p_triton_ascend(logits_flat.clone(), k=None, p=p)
    ref_flat = _ref_with_mask_value(logits_flat, k=None, p=p)
    torch.npu.synchronize()
    probs = torch.softmax(logits_flat, dim=-1)
    got_mass = torch.where(torch.isfinite(got_flat), probs, 0.0).sum(dim=-1)
    ref_mass = torch.where(torch.isfinite(ref_flat), probs, 0.0).sum(dim=-1)
    torch.testing.assert_close(got_mass, ref_mass, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_ties_kept_neginf_and_mixed_rows() -> None:
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 4096
    logits = torch.full((5, vocab), -10.0, dtype=torch.float32, device=dev)
    # Row 0: k covers full row with legitimate -inf kept intact
    logits[0, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    # Row 1: boundary tie at k=3
    logits[1, :5] = torch.tensor([5.0, 4.0, 3.0, 3.0, 1.0], device=dev)
    # Row 2: input -inf masked when k=3
    logits[2, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    # Row 3: all -inf
    logits[3, :] = float("-inf")
    # Row 4: fewer than k finite values (cutoff == -inf keeps all ties)
    logits[4, :] = float("-inf")
    logits[4, 0] = 4.0

    k = torch.tensor([vocab, 3, 3, 2, 2], dtype=torch.int32, device=dev)
    got = apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=None, mask_value=-100.0)
    ref = _ref_with_mask_value(logits, k=k, p=None, mask_value=-100.0)
    torch.npu.synchronize()
    assert torch.equal(got, ref)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_fp32_top_p_tie_boundary_matches_reference() -> None:
    """Equal top logits at the FP32 1-p cutoff must match stable ascending CDF parity."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 248320
    # Non-power-of-two tie boundaries (3-tie around 1/3, 6-tie around 1/6) for both k-active and k=None.
    for n_ties, p_base_scalar, below_ids, at_ids in (
        (3, 1.0 / 3.0, [2], [1, 2]),
        (6, 1.0 / 6.0, [5], [4, 5]),
    ):
        logits = torch.full((1, vocab), -1000.0, dtype=torch.float32, device=dev)
        logits[:, :n_ties] = 0.0
        k_n = torch.tensor([n_ties], dtype=torch.int32, device=dev)
        p_base = torch.tensor([p_base_scalar], dtype=torch.float32)
        for p_cpu, expected_ids in (
            (p_base.nextafter(torch.zeros_like(p_base)), below_ids),
            (p_base, at_ids),
            (p_base.nextafter(torch.ones_like(p_base)), at_ids),
        ):
            p = p_cpu.to(dev)
            for k in (k_n, None):
                got = apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=p)
                ref = _ref_stable_top_k_top_p(logits, k=k, p=p)
                torch.npu.synchronize()
                assert torch.equal(got, ref)
                kept = torch.nonzero(torch.isfinite(got[0]), as_tuple=False).flatten().cpu().tolist()
                assert len(kept) == len(expected_ids) and kept == expected_ids
    # Exact binary tie boundaries (2-tie -> [1], 4-tie -> [2, 3]) at p=0.5 for both k-active and k=None.
    p_half = torch.tensor([0.5], dtype=torch.float32, device=dev)
    for n_ties, expected_ids in ((2, [1]), (4, [2, 3])):
        logits_bin = torch.full((1, vocab), -1000.0, dtype=torch.float32, device=dev)
        logits_bin[:, :n_ties] = 0.0
        k_bin = torch.tensor([n_ties], dtype=torch.int32, device=dev)
        for k in (k_bin, None):
            got_bin = apply_top_k_top_p_triton_ascend(logits_bin.clone(), k=k, p=p_half)
            ref_bin = _ref_stable_top_k_top_p(logits_bin, k=k, p=p_half)
            torch.npu.synchronize()
            assert torch.equal(got_bin, ref_bin)
            kept_bin = torch.nonzero(torch.isfinite(got_bin[0]), as_tuple=False).flatten().cpu().tolist()
            assert len(kept_bin) == len(expected_ids) and kept_bin == expected_ids


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_fallback_tie_quota_and_topk_inclusive_ties() -> None:
    """Verify exact top-p tie quota on radix fallback and inclusive ties for top-k-only rows."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 4096

    # 4,096 equal finite logits with k=None, p=0.5 hits O(1) short-circuit and keeps highest 2,048 IDs.
    equal_logits = torch.full((1, vocab), 1.5, dtype=torch.float32, device=dev)
    p_half = torch.tensor([0.5], dtype=torch.float32, device=dev)
    got_p = apply_top_k_top_p_triton_ascend(equal_logits.clone(), k=None, p=p_half)
    ref_p = _ref_stable_top_k_top_p(equal_logits, k=None, p=p_half)
    torch.npu.synchronize()
    assert int(torch.isfinite(got_p).sum().item()) == int(torch.isfinite(ref_p).sum().item()) == 2048
    assert torch.isneginf(got_p[0, :2048]).all() and torch.isfinite(got_p[0, 2048:]).all()
    assert torch.equal(got_p, ref_p)

    # Top-k-only fallback rows preserve the inclusive tie rule (all 4,096 kept).
    k_200 = torch.tensor([200], dtype=torch.int32, device=dev)
    got_k = apply_top_k_top_p_triton_ascend(equal_logits.clone(), k=k_200, p=None)
    ref_k = _ref_with_mask_value(equal_logits, k=k_200, p=None)
    torch.npu.synchronize()
    assert torch.equal(got_k, ref_k)

    # Mixed batch: p=1.0 top-k-only (4,096 kept), partial tie boundary (1,000 + highest 189 IDs), k=200 + p=0.5.
    mixed = torch.full((3, vocab), 0.0, dtype=torch.float32, device=dev)
    mixed[0, :] = 2.0
    mixed[1, :1000] = 1.0
    mixed[2, :] = 1.0
    k_mixed = torch.tensor([200, vocab, 200], dtype=torch.int32, device=dev)
    p_mixed = torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32, device=dev)
    got_m = apply_top_k_top_p_triton_ascend(mixed.clone(), k=k_mixed, p=p_mixed)
    ref_m = _ref_stable_top_k_top_p(mixed, k=k_mixed, p=p_mixed)
    torch.npu.synchronize()
    assert torch.equal(got_m, ref_m)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_npugraph_and_zero_serving_recompiles() -> None:
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 248320
    # Warmup one batch size
    x = torch.randn((4, vocab), dtype=torch.float32, device=dev)
    k = torch.full((4,), 20, dtype=torch.int32, device=dev)
    p = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p)
    torch.npu.synchronize()

    kernels = (
        _pyramid_stats_kernel,
        _select_fast_kernel,
        _fallback_hist_kernel,
        _fallback_reduce_kernel,
        _fallback_radix_kernel,
        _apply_mask_scatter_kernel,
    )
    before = [_kernel_cache_count(kn) for kn in kernels]
    assert all(c > 0 for c in before)

    for bs in (1, 2, 8, 16, 32, 64):
        xb = torch.randn((bs, vocab), dtype=torch.float32, device=dev)
        kb = torch.full((bs,), 20, dtype=torch.int32, device=dev)
        pb = torch.full((bs,), 0.95, dtype=torch.float32, device=dev)
        apply_top_k_top_p_triton_ascend(xb.clone(), k=kb, p=pb)
    torch.npu.synchronize()

    after = [_kernel_cache_count(kn) for kn in kernels]
    assert after == before

    # Steady-state smaller batch reuses the cached eager slab with zero reallocation.
    stream_key = (dev, int(torch.npu.current_stream(dev).npu_stream))
    slab_before = _PyramidWorkspacePool._slabs[stream_key]
    apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p)
    assert _PyramidWorkspacePool._slabs[stream_key] is slab_before

    # NPUGraph capture uses its own isolated pool; growing the eager slab afterward must not affect replay.
    buf = x.clone()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        apply_top_k_top_p_triton_ascend(buf, k=k, p=p)
    assert _PyramidWorkspacePool._slabs[stream_key] is slab_before

    x_big = torch.randn((64, vocab), dtype=torch.float32, device=dev)
    apply_top_k_top_p_triton_ascend(
        x_big,
        k=torch.full((64,), 20, dtype=torch.int32, device=dev),
        p=torch.full((64,), 0.95, dtype=torch.float32, device=dev),
    )

    buf.copy_(x)
    g.replay()
    torch.npu.synchronize()
    ref = _ref_with_mask_value(x, k=k, p=p)
    assert torch.equal(buf, ref)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_worst_case_distributions_and_large_k() -> None:
    """Verify multi-split & fused 256-bin radix paths on flat, large-k, wide-gap, and strong-tie inputs."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 248320
    gen = torch.Generator(device="cpu").manual_seed(123)

    # 1. Flat U[-1, 1] with top_p=0.95 (~214K kept tokens; multi-split B=4):
    # kept probability mass matches within tight FP32 accumulation tolerance (<= 1e-5).
    u = (torch.rand((4, vocab), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(dev)
    p95 = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    got_u = apply_top_k_top_p_triton_ascend(u.clone(), k=None, p=p95)
    ref_u = _ref_with_mask_value(u, k=None, p=p95)
    torch.npu.synchronize()
    probs_u = torch.softmax(u, dim=-1)
    got_mass_u = torch.where(torch.isfinite(got_u), probs_u, 0.0).sum(dim=-1)
    ref_mass_u = torch.where(torch.isfinite(ref_u), probs_u, 0.0).sum(dim=-1)
    torch.testing.assert_close(got_mass_u, ref_mass_u, atol=1e-5, rtol=1e-5)

    # 2. Large k=256 and k=1024 + top_p=0.95 (multi-split B=4 and single-split B=64)
    n = torch.randn((4, vocab), generator=gen, dtype=torch.float32).to(dev)
    k_large = torch.tensor([256, 1024, 256, 1024], dtype=torch.int32, device=dev)
    got_lk = apply_top_k_top_p_triton_ascend(n.clone(), k=k_large, p=p95)
    ref_lk = _ref_with_mask_value(n, k=k_large, p=p95)
    torch.npu.synchronize()
    assert torch.equal(got_lk, ref_lk)

    n64 = torch.randn((64, 32000), generator=gen, dtype=torch.float32).to(dev)
    k64 = torch.full((64,), 256, dtype=torch.int32, device=dev)
    p64 = torch.full((64,), 0.95, dtype=torch.float32, device=dev)
    got_64 = apply_top_k_top_p_triton_ascend(n64.clone(), k=k64, p=p64)
    ref_64 = _ref_with_mask_value(n64, k=k64, p=p64)
    torch.npu.synchronize()
    assert torch.equal(got_64, ref_64)

    # 3. Mixed batch: fast peaked, adversarial wide-gap bimodal, strong tie at k=256, all-equal
    mixed = torch.full((4, vocab), -100.0, dtype=torch.float32, device=dev)
    mixed[0] = n[0] * 4.0
    mixed[1, 0] = 50.0
    mixed[1, 1:1001] = 0.0
    mixed[2, :1000] = 5.0
    mixed[2, 1000:] = n[2, 1000:] - 2.0
    mixed[3, :] = 0.0
    k_mix = torch.tensor([20, vocab, 256, vocab], dtype=torch.int32, device=dev)
    p_mix = torch.tensor([0.95, 0.95, 0.95, 0.95], dtype=torch.float32, device=dev)
    got_m = apply_top_k_top_p_triton_ascend(mixed.clone(), k=k_mix, p=p_mix)
    ref_m = _ref_with_mask_value(mixed, k=k_mix, p=p_mix)
    torch.npu.synchronize()
    for r in range(4):
        got_vals = got_m[r][torch.isfinite(got_m[r])].sort().values
        ref_vals = ref_m[r][torch.isfinite(ref_m[r])].sort().values
        assert torch.equal(got_vals, ref_vals)

    # 4. Community tie-quota boundary check: V=4160, all-zero logits, k=1, p=0.05 -> highest 208 IDs kept
    z = torch.zeros((1, 4160), dtype=torch.float32, device=dev)
    got_z = apply_top_k_top_p_triton_ascend(
        z.clone(),
        k=torch.tensor([1], dtype=torch.int32, device=dev),
        p=torch.tensor([0.05], dtype=torch.float32, device=dev),
    )
    torch.npu.synchronize()
    assert int(torch.isfinite(got_z).sum().item()) == 208
    assert torch.isneginf(got_z[0, :3952]).all() and torch.isfinite(got_z[0, 3952:]).all()

    # 5. Deterministic no-RNG tie-ID parity regression (straddling K=20 and inside K=20 + 96-row stress)
    det = torch.full((96, vocab), -100.0, dtype=torch.float32, device=dev)
    det[:, :18] = 1.0
    det[:, 20:22] = 0.8
    det[24, 18] = 1.0
    det[24, [71975, 80123]] = 0.9
    det[26, [91603, 98382]] = 0.9
    k20_96 = torch.full((96,), 20, dtype=torch.int32, device=dev)
    p95_96 = torch.full((96,), 0.95, dtype=torch.float32, device=dev)
    got_det = apply_top_k_top_p_triton_ascend(det.clone(), k=k20_96, p=p95_96)
    ref_det = _ref_stable_top_k_top_p(det, k=k20_96, p=p95_96)
    torch.npu.synchronize()
    assert torch.equal(got_det, ref_det)
    assert torch.isfinite(got_det[24, 80123]) and torch.isneginf(got_det[24, 71975])
    assert torch.isfinite(got_det[26, 98382]) and torch.isneginf(got_det[26, 91603])

    stress = torch.full((96, vocab), -100.0, dtype=torch.float32, device=dev)
    stress[:, :18] = 1.0
    for r in range(96):
        stress[r, 100 : 102 + (r % 7)] = 0.9
    got_st = apply_top_k_top_p_triton_ascend(stress.clone(), k=k20_96, p=p95_96)
    ref_st = _ref_stable_top_k_top_p(stress, k=k20_96, p=p95_96)
    torch.npu.synchronize()
    assert torch.equal(got_st, ref_st)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("vocab", [4096, 32000, 248320])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_topk_topp_pyramid_near_cutoff_cumprob_elementwise(vocab: int, dtype: torch.dtype) -> None:
    """Verify elementwise parity for cumulative probabilities adjacent to p, and boundary contract right at p."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    # 200 high-mass tokens (triggers fallback > TIER_K=128) separated from tail by -30.0.
    # In BF16 (ULP=0.015625 > 0.01), linspace(4.0, 2.0, 200) naturally creates ties verified against _ref_stable.
    base = torch.full((4, vocab), -30.0, dtype=dtype, device=dev)
    hi_vals = torch.linspace(4.0, 2.0, 200, dtype=torch.float32).to(dtype=dtype, device=dev)
    base[:, :200] = hi_vals.unsqueeze(0)
    probs_ref = torch.softmax(base[0].float(), dim=-1)
    sorted_p = probs_ref.sort(descending=True).values
    cum_at_150 = float(sorted_p[:150].sum().item())
    # Rows 0..2: strict elementwise parity below (-5e-4), tightly above (+5e-5, 50x above ~1e-6 FP32 reduction
    # rounding and strictly inside token 150's ~2.5e-3 probability), and further above (+5e-4).
    # Row 3: exact 0-ULP knife-edge (cum_at_150), asserting the documented <= 1 boundary-token contract.
    p_vec = torch.tensor(
        [
            max(0.01, cum_at_150 - 5e-4),
            min(0.999, cum_at_150 + 5e-5),
            min(0.999, cum_at_150 + 5e-4),
            min(0.999, cum_at_150),
        ],
        dtype=torch.float32,
        device=dev,
    )
    got = apply_top_k_top_p_triton_ascend(base.clone(), k=None, p=p_vec)
    ref = _ref_stable_top_k_top_p(base, k=None, p=p_vec)
    torch.npu.synchronize()
    assert torch.equal(got[:3], ref[:3])
    got_kept = got[3] != float("-inf")
    ref_kept = ref[3] != float("-inf")
    assert int((got_kept != ref_kept).sum().item()) <= 1
    assert torch.equal(got[3][got_kept & ref_kept], ref[3][got_kept & ref_kept])
    got_mass = float(probs_ref[got_kept].sum().item())
    ref_mass = float(probs_ref[ref_kept].sum().item())
    assert got_mass >= cum_at_150 - 1e-5
    assert abs(got_mass - ref_mass) <= float(sorted_p[149].item()) + 1e-5


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_topk_topp_pyramid_interleaved_streams_and_slab_eviction() -> None:
    """Interleaved NPU streams exceeding _MAX_CACHED_STREAMS plus slab growth never corrupt in-flight kernels."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 32000
    gen = torch.Generator(device="cpu").manual_seed(99)
    n_streams = _MAX_CACHED_STREAMS + 2
    streams = [torch.npu.Stream(device=dev) for _ in range(n_streams)]

    _PyramidWorkspacePool.clear()
    inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for idx in range(n_streams):
        bs = 2 if idx % 2 == 0 else 8
        x = torch.randn((bs, vocab), generator=gen, dtype=torch.float32).to(dev)
        k = torch.full((bs,), 20 if idx % 2 == 0 else 256, dtype=torch.int32, device=dev)
        p = torch.full((bs,), 0.95, dtype=torch.float32, device=dev)
        inputs.append((x, x.clone(), k, p))
    torch.npu.synchronize()

    # Launch back-to-back across all streams without synchronizing in between, forcing FIFO eviction
    # and slab growth while earlier stream kernels remain in flight.
    for idx, st in enumerate(streams):
        _orig, buf, k, p = inputs[idx]
        with torch.npu.stream(st):
            apply_top_k_top_p_triton_ascend(buf, k=k, p=p)
    # Also trigger slab growth on stream 0 before synchronizing.
    with torch.npu.stream(streams[0]):
        big_x = torch.randn((32, vocab), generator=gen, dtype=torch.float32).to(dev)
        apply_top_k_top_p_triton_ascend(
            big_x,
            k=torch.full((32,), 20, dtype=torch.int32, device=dev),
            p=torch.full((32,), 0.95, dtype=torch.float32, device=dev),
        )
    torch.npu.synchronize()

    assert len(_PyramidWorkspacePool._slabs) <= _MAX_CACHED_STREAMS
    for orig, buf, k, p in inputs:
        ref = _ref_stable_top_k_top_p(orig, k=k, p=p)
        assert torch.equal(buf, ref)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_apply_top_k_top_p_public_custom_mask_value_npu() -> None:
    """Public apply_top_k_top_p with custom mask_value routes via pyramid, matches ref, and preserves input."""
    init_device_properties_triton()
    dev = torch.device("npu:0")
    vocab = 4096
    # Top-k call: Row 0 retains input -inf (k == vocab), Row 1 masks input -inf (k == 3), Row 2 all -inf stays -inf.
    logits_k = torch.full((3, vocab), -10.0, dtype=torch.float32, device=dev)
    logits_k[0, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    logits_k[1, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    logits_k[2, :] = float("-inf")
    logits_k_orig = logits_k.clone()
    k = torch.tensor([vocab, 3, 3], dtype=torch.int32, device=dev)
    assert can_use_topk_topp_pyramid(logits_k, k=k, p=None)

    out_k = apply_top_k_top_p(logits_k, k=k, p=None, mask_value=-100.0)
    ref_k = _ref_with_mask_value(logits_k_orig, k=k, p=None, mask_value=-100.0)
    torch.npu.synchronize()
    assert torch.equal(logits_k, logits_k_orig)
    assert torch.equal(out_k, ref_k)
    assert torch.isneginf(out_k[0, 2])
    assert out_k[1, 2].item() == -100.0
    assert torch.isneginf(out_k[2]).all()

    # Top-p call: Row 0 masks input -inf & tail tokens to -100.0, Row 1 all -inf stays -inf.
    logits_p = torch.full((2, vocab), -10.0, dtype=torch.float32, device=dev)
    logits_p[0, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    logits_p[1, :] = float("-inf")
    logits_p_orig = logits_p.clone()
    p = torch.tensor([0.5, 0.95], dtype=torch.float32, device=dev)
    assert can_use_topk_topp_pyramid(logits_p, k=None, p=p)

    out_p = apply_top_k_top_p(logits_p, k=None, p=p, mask_value=-100.0)
    ref_p = _ref_with_mask_value(logits_p_orig, k=None, p=p, mask_value=-100.0)
    torch.npu.synchronize()
    assert torch.equal(logits_p, logits_p_orig)
    assert torch.equal(out_p, ref_p)
    assert out_p[0, 2].item() == -100.0
    assert torch.isneginf(out_p[1]).all()
