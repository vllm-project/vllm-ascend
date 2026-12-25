# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Atlas A5 NPU golden, NPUGraph, and zero-recompilation tests for topk_topp_pyramid."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import vllm_ascend.ops.triton.sample.topk_topp_pyramid as pyramid_mod
import vllm_ascend.worker.v2.sample.apply_top_k_top_p as apply_top_k_top_p_mod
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
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p

if TYPE_CHECKING or not vllm_version_is("0.35.0"):
    from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p_pytorch
else:
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


def _npu_dev() -> torch.device:
    init_device_properties_triton()
    return torch.device("npu:0")


def _ref_fp64_cpu(
    logits_dev: torch.Tensor,
    k_dev: torch.Tensor | None,
    p_dev: torch.Tensor | None,
    *,
    fp64: bool = True,
) -> torch.Tensor:
    """Unified stable-sort reference (exact unnormalized FP64 on CPU by default, or device FP32 softmax)."""
    out = logits_dev.detach().cpu().clone() if fp64 else logits_dev.clone()
    if k_dev is None and p_dev is None:
        return out
    s, idx = out.sort(dim=-1, descending=False, stable=True)
    if k_dev is not None:
        k_ref = k_dev.detach().cpu() if fp64 else k_dev
        pos = s.size(1) - k_ref.to(torch.long).clamp(1, s.size(1))
        s.masked_fill_(s < s.gather(1, pos.unsqueeze(1)), float("-inf"))
    if p_dev is not None:
        if fp64:
            sf = s.to(torch.float64)
            fin = torch.isfinite(sf)
            rmax = torch.where(fin, sf, -float("inf")).max(dim=-1, keepdim=True).values
            exps = torch.where(fin, torch.exp(sf - torch.where(torch.isfinite(rmax), rmax, 0.0)), 0.0)
            p_f64 = p_dev.detach().cpu().to(torch.float64).clamp(0.0, 1.0).unsqueeze(1)
            mask = torch.cumsum(exps, dim=-1) <= (1.0 - p_f64) * exps.sum(dim=-1, keepdim=True)
        else:
            mask = torch.cumsum(s.float().softmax(dim=-1), dim=-1) <= (1.0 - p_dev.float().unsqueeze(1))
        mask[:, -1] = False
        s.masked_fill_(mask, float("-inf"))
    return out.scatter_(dim=-1, index=idx, src=s)


def _ref_with_mask_value(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None, mask_value: float = float("-inf")
) -> torch.Tensor:
    if k is None and p is None:
        return logits.clone()
    if mask_value == float("-inf"):
        return apply_top_k_top_p_pytorch(logits.clone(), k=k, p=p)
    in_neg = torch.isneginf(logits)
    out = apply_top_k_top_p_pytorch(torch.where(in_neg, torch.finfo(logits.dtype).min, logits), k=k, p=p)
    masked = torch.isneginf(out)
    out = torch.where(in_neg & ~masked, float("-inf"), torch.where(masked, mask_value, out))
    return torch.where(in_neg.all(dim=-1, keepdim=True), float("-inf"), out)


def _build_prefix_row(
    vocab: int, fill_val: float, prefix_spec: tuple[tuple[int, int, float], ...], device: torch.device | str = "cpu"
) -> torch.Tensor:
    row = torch.full((1, vocab), fill_val, dtype=torch.float32, device=device)
    for lo, hi, val in prefix_spec:
        row[:, lo:hi] = val
    return row


def _kernel_cache_count(kernel) -> int:
    if hasattr(kernel, "device_caches"):
        return sum(len(entry[0]) for entry in kernel.device_caches.values())
    return sum(len(cache) for cache in getattr(kernel, "cache", {}).values())


@pytest.mark.parametrize(
    ("rows", "vocab", "dtype", "scale", "k_spec", "p_val", "mask_value"),
    [
        (8, 248320, torch.float32, 1.0, 20, 0.95, float("-inf")),
        (8, 248320, torch.float32, 4.0, None, 0.5, float("-inf")),
        (4, 248320, torch.float32, 1.0, 20, 0.95, -100.0),
        (4, 32000, torch.float32, 1.0, 200, 0.95, float("-inf")),
        (4, 151936, torch.float32, 1.0, 50, None, float("-inf")),
        (4, 248320, torch.float32, 1.0, [256, 1024, 256, 1024], 0.95, float("-inf")),
        (64, 32000, torch.float32, 1.0, 256, 0.95, float("-inf")),
    ],
)
def test_topk_topp_pyramid_matches_reference_bit_exact(
    rows: int,
    vocab: int,
    dtype: torch.dtype,
    scale: float,
    k_spec: int | list[int] | None,
    p_val: float | None,
    mask_value: float,
) -> None:
    dev = _npu_dev()
    logits = (torch.randn((rows, vocab), generator=torch.Generator("cpu").manual_seed(42), dtype=dtype) * scale).to(dev)
    k_vals = [k_spec] * rows if isinstance(k_spec, int) else k_spec
    k = None if k_vals is None else torch.tensor(k_vals, dtype=torch.int32, device=dev)
    p = None if p_val is None else torch.full((rows,), p_val, dtype=torch.float32, device=dev)
    got = apply_top_k_top_p_triton_ascend(logits.clone(), k=k, p=p, mask_value=mask_value)
    ref = _ref_with_mask_value(logits, k=k, p=p, mask_value=mask_value)
    torch.npu.synchronize()
    assert torch.equal(got, ref)


def test_topk_topp_pyramid_bf16_ties_and_wide_radix_nucleus() -> None:
    """Verify BF16 tie positions, tie-free fallback parity, and wide flat N(0,1)/U[-1,1] nuclei."""
    dev = _npu_dev()
    gen = torch.Generator(device="cpu").manual_seed(42)
    logits_bf16 = torch.randn((4, 248320), generator=gen, dtype=torch.bfloat16).to(dev)
    k, p = torch.full((4,), 20, dtype=torch.int32, device=dev), torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    got_bf16 = apply_top_k_top_p_triton_ascend(logits_bf16.clone(), k=k, p=p)
    ref_bf16 = _ref_with_mask_value(logits_bf16, k=k, p=p)
    torch.npu.synchronize()
    assert torch.equal(got_bf16, _ref_fp64_cpu(logits_bf16, k, p, fp64=False))
    for r in range(4):
        got_v = got_bf16[r][torch.isfinite(got_bf16[r])].sort().values
        ref_v = ref_bf16[r][torch.isfinite(ref_bf16[r])].sort().values
        assert torch.equal(got_v, ref_v)

    distinct = torch.linspace(-8.0, 2.0, 32000, dtype=torch.float32)
    distinct[-500:] = torch.linspace(4.0, 6.0, 500, dtype=torch.float32)
    logits_tf = distinct[torch.randperm(32000, generator=gen)].unsqueeze(0).to(dev)
    p_tf = torch.tensor([0.90], dtype=torch.float32, device=dev)
    got_tf = apply_top_k_top_p_triton_ascend(logits_tf.clone(), k=None, p=p_tf)
    torch.npu.synchronize()
    assert int(torch.isfinite(got_tf).sum().item()) > 128
    assert torch.equal(got_tf, _ref_with_mask_value(logits_tf, None, p_tf))

    logits_fb = (torch.randn((8, 248320), generator=torch.Generator("cpu").manual_seed(42)) * 4.0).to(dev)
    p_fb = torch.full((8,), 0.95, dtype=torch.float32, device=dev)
    got_fb = apply_top_k_top_p_triton_ascend(logits_fb.clone(), k=None, p=p_fb)
    ref_fb = _ref_with_mask_value(logits_fb, None, p_fb)
    torch.npu.synchronize()
    for r in range(8):
        diff_cols = (got_fb[r] != ref_fb[r]).nonzero(as_tuple=False).flatten()
        assert diff_cols.numel() <= 1
        if diff_cols.numel() == 1:
            col = int(diff_cols[0].item())
            assert got_fb[r, col].item() in (logits_fb[r, col].item(), float("-inf"))
            vals_s, idx_s = logits_fb[r].sort(descending=False, stable=True)
            pos = int((idx_s == col).nonzero(as_tuple=False).item())
            assert abs(float(vals_s.softmax(dim=-1).cumsum(dim=-1)[pos].item()) - 0.05) <= 1e-5

    for flat_logits, tol in (
        (torch.randn((4, 248320), generator=gen, dtype=torch.float32).to(dev), 1e-4),
        ((torch.rand((4, 248320), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(dev), 1e-5),
    ):
        got_flat = apply_top_k_top_p_triton_ascend(flat_logits.clone(), k=None, p=p)
        ref_flat = _ref_with_mask_value(flat_logits, None, p)
        torch.npu.synchronize()
        probs = torch.softmax(flat_logits, dim=-1)
        torch.testing.assert_close(
            torch.where(torch.isfinite(got_flat), probs, 0.0).sum(dim=-1),
            torch.where(torch.isfinite(ref_flat), probs, 0.0).sum(dim=-1),
            atol=tol,
            rtol=tol,
        )


def test_topk_topp_pyramid_ties_neginf_views_and_adversarial_batches() -> None:
    """Verify kept/masked -inf, int64 k, broadcast views, inclusive top-k ties, and 96-row tie stress."""
    dev = _npu_dev()
    logits = torch.full((5, 4096), -10.0, dtype=torch.float32, device=dev)
    logits[0, :4] = logits[2, :4] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev)
    logits[1, :5] = torch.tensor([5.0, 4.0, 3.0, 3.0, 1.0], device=dev)
    logits[3:, :] = float("-inf")
    logits[4, 0] = 4.0
    k5 = torch.tensor([4096, 3, 3, 2, 2], dtype=torch.int32, device=dev)
    got5 = apply_top_k_top_p_triton_ascend(logits.clone(), k=k5, p=None, mask_value=-100.0)

    base = torch.arange(4096, dtype=torch.float32, device=dev).unsqueeze(0)
    k_big64 = torch.tensor([(1 << 32) + 1], dtype=torch.int64, device=dev)
    got_i64 = apply_top_k_top_p_triton_ascend(base.clone(), k=k_big64, p=None)
    k_exp = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    got_exp = apply_top_k_top_p_triton_ascend(base.expand(2, -1), k=k_exp, p=None)

    mixed_4k = torch.zeros((3, 4096), dtype=torch.float32, device=dev)
    mixed_4k[0, :], mixed_4k[1, :1000], mixed_4k[2, :] = 2.0, 1.0, 1.0
    k_m4 = torch.tensor([200, 4096, 200], dtype=torch.int32, device=dev)
    p_m4 = torch.tensor([1.0, 0.5, 0.5], dtype=torch.float32, device=dev)
    got_m4 = apply_top_k_top_p_triton_ascend(mixed_4k.clone(), k=k_m4, p=p_m4)
    torch.npu.synchronize()
    assert torch.equal(got5, _ref_with_mask_value(logits, k5, None, mask_value=-100.0)) and torch.equal(got_i64, base)
    assert torch.equal(got_exp, apply_top_k_top_p_pytorch(base.expand(2, -1).contiguous(), k=k_exp, p=None))
    assert torch.equal(got_m4, _ref_fp64_cpu(mixed_4k, k_m4, p_m4, fp64=False))

    vocab = 248320
    n = torch.randn((4, vocab), generator=torch.Generator("cpu").manual_seed(123), dtype=torch.float32).to(dev)
    mixed = torch.full((4, vocab), -100.0, dtype=torch.float32, device=dev)
    mixed[0], mixed[1, 0], mixed[1, 1:1001] = n[0] * 4.0, 50.0, 0.0
    mixed[2, :1000], mixed[2, 1000:], mixed[3, :] = 5.0, n[2, 1000:] - 2.0, 0.0
    k_mix = torch.tensor([20, vocab, 256, vocab], dtype=torch.int32, device=dev)
    p_mix = torch.full((4,), 0.95, dtype=torch.float32, device=dev)
    got_m = apply_top_k_top_p_triton_ascend(mixed.clone(), k=k_mix, p=p_mix)
    ref_m = _ref_with_mask_value(mixed, k_mix, p_mix)

    det = torch.full((96, vocab), -100.0, dtype=torch.float32, device=dev)
    det[:, :18], det[:, 20:22], det[24, 18] = 1.0, 0.8, 1.0
    det[24, [71975, 80123]] = det[26, [91603, 98382]] = 0.9
    k20_96 = torch.full((96,), 20, dtype=torch.int32, device=dev)
    p95_96 = torch.full((96,), 0.95, dtype=torch.float32, device=dev)
    got_det = apply_top_k_top_p_triton_ascend(det.clone(), k=k20_96, p=p95_96)
    stress = torch.full((96, vocab), -100.0, dtype=torch.float32, device=dev)
    stress[:, :18] = 1.0
    for r in range(96):
        stress[r, 100 : 102 + (r % 7)] = 0.9
    got_st = apply_top_k_top_p_triton_ascend(stress.clone(), k=k20_96, p=p95_96)
    torch.npu.synchronize()
    for r in range(4):
        got_mv = got_m[r][torch.isfinite(got_m[r])].sort().values
        ref_mv = ref_m[r][torch.isfinite(ref_m[r])].sort().values
        assert torch.equal(got_mv, ref_mv)
    assert torch.equal(got_det, _ref_fp64_cpu(det, k20_96, p95_96, fp64=False))
    assert torch.isfinite(got_det[24, 80123]) and torch.isneginf(got_det[24, 71975])
    assert torch.isfinite(got_det[26, 98382]) and torch.isneginf(got_det[26, 91603])
    assert torch.equal(got_st, _ref_fp64_cpu(stress, k20_96, p95_96, fp64=False))


@pytest.mark.parametrize(
    ("case_name", "expected_counts"),
    [("perm_peaks", [106714, 106714]), ("mixed_vs_separated_dr", [51, 51]), ("creeping_maxima", [69159, 69159])],
)
def test_topk_topp_pyramid_single_split_permutation_fp64(case_name: str, expected_counts: list[int]) -> None:
    """Single-split permutation invariance and 4-band double-float accumulation parity against FP64."""
    dev = _npu_dev()
    if case_name == "perm_peaks":
        x = torch.full((2, 128, 4096), -8.5625, dtype=torch.float32, device=dev)
        x[:, :, :1024], x[0, 0, :1024], x[1, -1, :1024] = -float("inf"), 0.0, 0.0
        x, k, p = x.reshape(2, -1), torch.full((2,), 2048, dtype=torch.int32, device=dev), 0.95
    elif case_name == "mixed_vs_separated_dr":
        x = torch.full((2, 148, 4096), -float("inf"), dtype=torch.float32, device=dev)
        x[:, :144, 1], x[0, :4, 0], x[1, 144:, 0] = -17.0, 0.0, 0.0
        x, k, p = x.reshape(2, -1), torch.full((2,), 129, dtype=torch.int32, device=dev), 0.999999
    else:
        x = torch.full((2, 256, 4096), -float("inf"), dtype=torch.float32, device=dev)
        x[0, 0, :1024] = x[1, 191, :1024] = 0.0
        idx = torch.arange(1, 192, dtype=torch.float32, device=dev) * (2.0**-26)
        x[0, 1:192, 0], x[1, :191, 0], x[:, 192:, :] = idx, idx.flip(0), -8.0
        x, k, p = x.reshape(2, -1), None, 0.95

    p_dev = torch.full((2,), p, dtype=torch.float32, device=dev)
    with patch.object(pyramid_mod, "get_vectorcore_num", return_value=1):
        got = apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p_dev)
    ref_cpu = _ref_fp64_cpu(x, k, p_dev)
    torch.npu.synchronize()
    assert torch.isfinite(got).sum(dim=-1).tolist() == expected_counts and torch.equal(got.cpu(), ref_cpu)


_FP64_BOUNDARY_CASES = [
    ("equal_4k_topp", 4096, 1.5, (), 0.5, 0, (None,), 2048),
    ("equal_4k_topk_inclusive", 4096, 1.5, (), None, 0, (200,), 4096),
    ("community_z4160", 4160, 0.0, (), 0.05, 0, (1,), 209),
    ("fp32_tie3_below", 248320, -1000.0, ((0, 3, 0.0),), 1.0 / 3.0, -1, (3, None), 1),
    ("fp32_tie3_at", 248320, -1000.0, ((0, 3, 0.0),), 1.0 / 3.0, 0, (3, None), 2),
    ("fp32_tie3_above", 248320, -1000.0, ((0, 3, 0.0),), 1.0 / 3.0, 1, (3, None), 2),
    ("fp32_tie6_below", 248320, -1000.0, ((0, 6, 0.0),), 1.0 / 6.0, -1, (6, None), 1),
    ("fp32_tie6_at", 248320, -1000.0, ((0, 6, 0.0),), 1.0 / 6.0, 0, (6, None), 2),
    ("fp32_tie6_above", 248320, -1000.0, ((0, 6, 0.0),), 1.0 / 6.0, 1, (6, None), 2),
    ("fp32_tie2_half", 248320, -1000.0, ((0, 2, 0.0),), 0.5, 0, (2, None), 1),
    ("fp32_tie4_half", 248320, -1000.0, ((0, 4, 0.0),), 0.5, 0, (4, None), 2),
    ("sub_ulp_4k", 4096, -24.0, ((0, 1, 0.0),), 1.0 - 2.0**-23, 0, (2, None), 939),
    ("sub_ulp_8k", 8192, -19.0, ((0, 256, 0.0),), 1.0 - 2.0**-23, 0, (None, 257), 2746),
    ("fast_exhaust_neginf", 4096, -float("inf"), ((0, 1, 0.0), (1, 101, -20.0)), 1.0 - 2.0**-23, 0, (None,), 44),
    ("fast_exhaust_neg1000", 4096, -1000.0, ((0, 1, 0.0), (1, 101, -20.0)), 1.0 - 2.0**-23, 0, (None,), 44),
    ("b0_pair", 4096, -24.0, ((0, 1, 0.0), (1, 2, -5.25)), 1.0 - 2.0**-23, 0, (3,), 922),
    ("tie_11", 8192, -float("inf"), ((0, 11, 0.0),), 6.0 / 11.0, 0, (1, 11), 7),
    ("tie_3", 8192, -float("inf"), ((0, 3, 0.0),), 1.0 / 3.0, 0, (129, 3), 2),
    ("tie_10", 8192, -float("inf"), ((0, 10, 0.0),), 0.2, 0, (1, 10), 3),
    ("tie_19", 8192, -float("inf"), ((0, 19, 0.0),), 13.0 / 19.0, 0, (1, 19), 14),
    ("tie_18", 8192, -float("inf"), ((0, 18, 0.0),), 0.5, 0, (1, 18), 9),
    ("full_eq_4103", 4103, 0.0, (), 6.0 / 11.0, 0, (None, 200), None),
    ("full_eq_4098", 4098, 0.0, (), 1.0 / 3.0, 0, (None, 200), None),
    ("tie_20", 4096, -float("inf"), ((0, 20, 0.0),), 0.5, 0, (None, 20), 10),
    ("mix_mag_11", 4096, -float("inf"), ((0, 11, 0.0), (11, 12, -33.0)), 4.0 / 11.0, 0, (None, 12), 5),
    ("knife_2_neg18", 8192, -float("inf"), ((0, 2, 0.0), (2, 3, -18.0)), 0.5, 0, (None, 3, 129), 2),
    ("knife_4_neg18", 8192, -float("inf"), ((0, 4, 0.0), (4, 5, -18.0)), 0.75, 0, (None, 5, 129), 4),
    ("tail_248k", 248320, -1.0, ((0, 1, 0.0),), 0.95, 0, (None,), 235904),
    ("multi_tier_8k", 8192, 0.0, ((0, 3000, -1.0), (3000, 4000, -0.5), (4000, 5000, -0.499)), 0.75, 0, (None,), 4741),
]


@pytest.mark.parametrize(
    ("_case_id", "vocab", "fill_val", "prefix_spec", "p_scalar", "p_step", "k_choices", "expected_cnt"),
    _FP64_BOUNDARY_CASES,
    ids=[c[0] for c in _FP64_BOUNDARY_CASES],
)
def test_topk_topp_pyramid_exact_fp64_boundary_distributions(
    _case_id: str,
    vocab: int,
    fill_val: float,
    prefix_spec: tuple[tuple[int, int, float], ...],
    p_scalar: float | None,
    p_step: int,
    k_choices: tuple[int | None, ...],
    expected_cnt: int | None,
) -> None:
    """Verify tie quotas, 1-ULP tie boundaries, sub-ULP residuals, and multi-tier narrowing vs exact FP64."""
    dev = _npu_dev()
    x = _build_prefix_row(vocab, fill_val, prefix_spec, device=dev)
    if p_scalar is None:
        p = None
    else:
        p_cpu = torch.tensor([p_scalar], dtype=torch.float32)
        if p_step != 0:
            p_cpu = p_cpu.nextafter(torch.ones_like(p_cpu) if p_step > 0 else torch.zeros_like(p_cpu))
        p = p_cpu.to(dev)
    for k_raw in k_choices:
        k = None if k_raw is None else torch.tensor([k_raw], dtype=torch.int32, device=dev)
        got, ref = apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p), _ref_fp64_cpu(x, k, p)
        torch.npu.synchronize()
        if expected_cnt is not None:
            assert int(torch.isfinite(got).sum().item()) == expected_cnt
        assert torch.equal(got.cpu(), ref)


@pytest.mark.parametrize(
    ("entries", "p_scalar", "k_choices", "allowed_sets", "exact_fp64"),
    [
        (((0, 0.0), (1, 0.0), (2, -4.12713)), 0.496, (3, 129), ([1], [0, 1]), False),
        (((0, 0.0), (1, 0.0), (1024, -4.12713)), 0.496, (3, 129), ([1], [0, 1]), False),
        (((0, 0.0), (1, -1.0e-8), (2, -19.0)), 0.5, (None, 3, 129), ([0], [0, 1]), False),
        (((0, 0.0), (1, -1.0e-8), (2, -18.0)), 0.5, (None, 3, 129), ([0, 1],), True),
    ],
)
def test_topk_topp_pyramid_knife_edge_and_1m_fp32_weight_semantics(
    entries: tuple[tuple[int, float], ...],
    p_scalar: float,
    k_choices: tuple[int | None, ...],
    allowed_sets: tuple[list[int], ...],
    exact_fp64: bool,
) -> None:
    """Verify sub-1e-6 knife-edge permitted survivor sets and V=1M paired FP32-weight collapse."""
    dev = _npu_dev()
    x = torch.full((1, 8192), -float("inf"), dtype=torch.float32, device=dev)
    for pos, val in entries:
        x[0, pos] = val
    x_cpu, p = x.cpu(), torch.tensor([p_scalar], dtype=torch.float32, device=dev)
    ref = _ref_fp64_cpu(x, None, p)
    for k_raw in k_choices:
        k = None if k_raw is None else torch.tensor([k_raw], dtype=torch.int32, device=dev)
        got = apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p)
        torch.npu.synchronize()
        got_cpu = got.cpu()
        kept = torch.nonzero(torch.isfinite(got_cpu[0]), as_tuple=False).flatten().tolist()
        assert kept in allowed_sets and torch.equal(got_cpu[0, kept], x_cpu[0, kept])
        if exact_fp64:
            assert torch.equal(got_cpu, ref)

    if exact_fp64:
        v_1m, signs = 1 << 20, torch.tensor([-1.0, 1.0], dtype=torch.float32)[:, None]
        x_1m = torch.empty((2, v_1m), dtype=torch.float32)
        x_1m[:, 0], x_1m[:, 1:65537], x_1m[:, 65537:] = 12.0, 3.75 + signs * (2.0**-21), -15.5 - signs * (2.0**-20)
        got_1m = apply_top_k_top_p_triton_ascend(
            x_1m.to(dev), k=None, p=torch.full((2,), 1.0 - 2.0**-24, dtype=torch.float32, device=dev)
        )
        torch.npu.synchronize()
        got_1m_cpu = got_1m.cpu()
        kept_1m = torch.isfinite(got_1m_cpu).sum(dim=-1).tolist()
        assert kept_1m[0] == kept_1m[1] and abs(kept_1m[0] - 101073) <= 1
        for r in range(2):
            cut = v_1m - (kept_1m[r] - 65537)
            assert torch.equal(got_1m_cpu[r, :65537], x_1m[r, :65537])
            assert torch.isneginf(got_1m_cpu[r, 65537:cut]).all() and torch.equal(got_1m_cpu[r, cut:], x_1m[r, cut:])


def test_topk_topp_pyramid_npugraph_and_zero_serving_recompiles() -> None:
    dev, vocab = _npu_dev(), 248320
    x = torch.randn((4, vocab), dtype=torch.float32, device=dev)
    k, p = torch.full((4,), 20, dtype=torch.int32, device=dev), torch.full((4,), 0.95, dtype=torch.float32, device=dev)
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
        apply_top_k_top_p_triton_ascend(
            torch.randn((bs, vocab), dtype=torch.float32, device=dev),
            k=torch.full((bs,), 20, dtype=torch.int32, device=dev),
            p=torch.full((bs,), 0.95, dtype=torch.float32, device=dev),
        )
    torch.npu.synchronize()
    assert [_kernel_cache_count(kn) for kn in kernels] == before

    stream_key = (dev, int(torch.npu.current_stream(dev).npu_stream))
    slab_before = _PyramidWorkspacePool._slabs[stream_key]
    apply_top_k_top_p_triton_ascend(x.clone(), k=k, p=p)
    assert _PyramidWorkspacePool._slabs[stream_key] is slab_before

    buf, g = x.clone(), torch.npu.NPUGraph()
    with torch.npu.graph(g):
        apply_top_k_top_p_triton_ascend(buf, k=k, p=p)
    assert _PyramidWorkspacePool._slabs[stream_key] is slab_before

    apply_top_k_top_p_triton_ascend(
        torch.randn((128, vocab), dtype=torch.float32, device=dev),
        k=torch.full((128,), 20, dtype=torch.int32, device=dev),
        p=torch.full((128,), 0.95, dtype=torch.float32, device=dev),
    )
    assert _PyramidWorkspacePool._slabs[stream_key] is not slab_before

    buf.copy_(x)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(buf, _ref_with_mask_value(x, k, p))


@pytest.mark.parametrize("vocab", [4096, 32000, 248320])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_topk_topp_pyramid_near_cutoff_cumprob_elementwise(vocab: int, dtype: torch.dtype) -> None:
    """Verify elementwise parity adjacent to p and <= 1 boundary-token contract right at 0-ULP p."""
    dev = _npu_dev()
    base = torch.full((4, vocab), -30.0, dtype=dtype, device=dev)
    base[:, :200] = torch.linspace(4.0, 2.0, 200, dtype=torch.float32).to(dtype=dtype, device=dev).unsqueeze(0)
    probs_ref = torch.softmax(base[0].float(), dim=-1)
    sorted_p = probs_ref.sort(descending=True).values
    c150 = float(sorted_p[:150].sum().item())
    p_vec = torch.tensor(
        [max(0.01, c150 - 5e-4), min(0.999, c150 + 5e-5), min(0.999, c150 + 5e-4), min(0.999, c150)],
        dtype=torch.float32,
        device=dev,
    )
    got = apply_top_k_top_p_triton_ascend(base.clone(), k=None, p=p_vec)
    ref = _ref_fp64_cpu(base, None, p_vec, fp64=False)
    torch.npu.synchronize()
    assert torch.equal(got[:3], ref[:3])
    got_kept, ref_kept = got[3] != float("-inf"), ref[3] != float("-inf")
    assert int((got_kept != ref_kept).sum().item()) <= 1
    assert torch.equal(got[3][got_kept & ref_kept], ref[3][got_kept & ref_kept])
    got_mass, ref_mass = float(probs_ref[got_kept].sum().item()), float(probs_ref[ref_kept].sum().item())
    assert got_mass >= c150 - 1e-5 and abs(got_mass - ref_mass) <= float(sorted_p[149].item()) + 1e-5


def test_topk_topp_pyramid_interleaved_streams_and_slab_eviction() -> None:
    """Interleaved NPU streams exceeding _MAX_CACHED_STREAMS plus slab growth never corrupt in-flight kernels."""
    dev, gen = _npu_dev(), torch.Generator(device="cpu").manual_seed(99)
    streams = [torch.npu.Stream(device=dev) for _ in range(_MAX_CACHED_STREAMS + 2)]
    _PyramidWorkspacePool.clear()
    inputs = []
    for idx in range(len(streams)):
        bs = 2 if idx % 2 == 0 else 8
        x = torch.randn((bs, 32000), generator=gen, dtype=torch.float32).to(dev)
        k = torch.full((bs,), 20 if idx % 2 == 0 else 256, dtype=torch.int32, device=dev)
        inputs.append((x, x.clone(), k, torch.full((bs,), 0.95, dtype=torch.float32, device=dev)))
    big_x = torch.randn((32, 32000), generator=gen, dtype=torch.float32).to(dev)
    big_k = torch.full((32,), 20, dtype=torch.int32, device=dev)
    big_p = torch.full((32,), 0.95, dtype=torch.float32, device=dev)
    torch.npu.synchronize()

    for idx, st in enumerate(streams):
        with torch.npu.stream(st):
            apply_top_k_top_p_triton_ascend(inputs[idx][1], k=inputs[idx][2], p=inputs[idx][3])
    with torch.npu.stream(streams[-1]):
        apply_top_k_top_p_triton_ascend(big_x, k=big_k, p=big_p)
    torch.npu.synchronize()

    assert len(_PyramidWorkspacePool._slabs) <= _MAX_CACHED_STREAMS
    for orig, buf, k, p in inputs:
        assert torch.equal(buf, _ref_fp64_cpu(orig, k, p, fp64=False))


def test_apply_top_k_top_p_public_custom_mask_value_npu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Public apply_top_k_top_p routes via pyramid on A5, matches reference, and preserves caller input."""
    dev = _npu_dev()
    logits_k = torch.full((3, 4096), -10.0, dtype=torch.float32, device=dev)
    logits_k[:2, :4], logits_k[2, :] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev), float("-inf")
    logits_k_orig, k = logits_k.clone(), torch.tensor([4096, 3, 3], dtype=torch.int32, device=dev)

    logits_p = torch.full((2, 4096), -10.0, dtype=torch.float32, device=dev)
    logits_p[0, :4], logits_p[1, :] = torch.tensor([4.0, 1.0, float("-inf"), 3.0], device=dev), float("-inf")
    logits_p_orig, p = logits_p.clone(), torch.tensor([0.5, 0.95], dtype=torch.float32, device=dev)
    assert can_use_topk_topp_pyramid(logits_k, k=k, p=None) and can_use_topk_topp_pyramid(logits_p, k=None, p=p)

    monkeypatch.setattr(
        apply_top_k_top_p_mod,
        "apply_top_k_top_p_pytorch",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Unexpected PyTorch fallback on A5")),
    )
    out_k = apply_top_k_top_p(logits_k, k=k, p=None, mask_value=-100.0)
    out_p = apply_top_k_top_p(logits_p, k=None, p=p, mask_value=-100.0)
    torch.npu.synchronize()

    assert torch.equal(logits_k, logits_k_orig)
    assert torch.equal(out_k, _ref_with_mask_value(logits_k_orig, k, None, -100.0))
    assert torch.isneginf(out_k[0, 2]) and out_k[1, 2].item() == -100.0 and torch.isneginf(out_k[2]).all()
    assert torch.equal(logits_p, logits_p_orig)
    assert torch.equal(out_p, _ref_with_mask_value(logits_p_orig, None, p, -100.0))
    assert out_p[0, 2].item() == -100.0 and torch.isneginf(out_p[1]).all()
