# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card NPU Triton tests for A5 43-layer shared-expert Clipped SwiGLU."""

from __future__ import annotations

import inspect

import pytest
import torch
import torch_npu  # noqa: F401

_HIDDEN = 2304
_LIMIT = 10.0
_ALPHA = 1.0
_BETA = 0.0
_SHAPES_M = [1, 7, 14, 16, 24, 32, 48, 64]


def _import_clipped_swiglu_triton():
    try:
        from vllm_ascend.ops.triton.activation.clipped_swiglu import clipped_swiglu_triton
    except ImportError:
        pytest.skip("vllm_ascend.ops.triton.activation.clipped_swiglu.clipped_swiglu_triton not available yet")
    return clipped_swiglu_triton


def _call_clipped_swiglu(fn, x: torch.Tensor, limit: float = _LIMIT, alpha: float = _ALPHA, beta: float = _BETA):
    params = inspect.signature(fn).parameters
    kwargs = {}
    if "limit" in params:
        kwargs["limit"] = limit
    elif "swiglu_limit" in params:
        kwargs["swiglu_limit"] = limit
    if "alpha" in params:
        kwargs["alpha"] = alpha
    elif "swiglu_alpha" in params:
        kwargs["swiglu_alpha"] = alpha
    if "beta" in params:
        kwargs["beta"] = beta
    elif "swiglu_beta" in params:
        kwargs["swiglu_beta"] = beta
    return fn(x, **kwargs)


def _reference_clipped_swiglu(
    x: torch.Tensor,
    limit: float = _LIMIT,
    alpha: float = _ALPHA,
    beta: float = _BETA,
) -> torch.Tensor:
    """Eager A5 fallback formula from A5DeviceAdaptor.clipped_swiglu."""
    half = x.shape[-1] // 2
    gate = x[..., :half].clamp(max=limit)
    up = x[..., half:].clamp(min=-limit, max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up + beta)


def _bf16_ordered_int(t: torch.Tensor) -> torch.Tensor:
    """Map BF16 bit pattern to a monotonic signed integer for exact ULP distance."""
    raw = t.view(torch.int16).to(torch.int32)
    return torch.where(raw < 0, -32768 - raw, raw)


def _compare_bf16(label: str, actual: torch.Tensor, expected: torch.Tensor):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert not torch.isnan(actual).any(), f"{label}: unexpected NaN in output"
    assert not torch.isinf(actual).any(), f"{label}: unexpected Inf in output"

    abs_err = (actual.float() - expected.float()).abs()
    max_abs_err = float(abs_err.max().item())

    actual_bits = actual.view(torch.int16)
    expected_bits = expected.view(torch.int16)
    mismatch_mask = actual_bits != expected_bits
    mismatch_count = int(mismatch_mask.sum().item())
    total = int(actual.numel())
    mismatch_rate = mismatch_count / max(total, 1)

    ulp_diff = (_bf16_ordered_int(actual) - _bf16_ordered_int(expected)).abs()
    max_ulp = int(ulp_diff.max().item())
    print(
        f"[clipped_swiglu] {label}: max_abs_err={max_abs_err:.6g}, "
        f"bit_mismatch={mismatch_count}/{total} ({mismatch_rate:.4%}), max_ulp={max_ulp}"
    )
    return max_abs_err, mismatch_rate, max_ulp


def _make_boundary_tensor(m: int, h: int, case: str, device: str = "npu") -> torch.Tensor:
    """Construct BF16 [M, 2H] inputs covering clamp boundaries, zeros and extremes."""
    torch.manual_seed(2026 + m)
    if case == "gaussian":
        return torch.randn((m, 2 * h), dtype=torch.bfloat16, device=device)
    if case == "wide_gaussian":
        return (torch.randn((m, 2 * h), dtype=torch.float32, device=device) * 12.0).to(torch.bfloat16)

    x = torch.empty((m, 2 * h), dtype=torch.bfloat16, device=device)
    if case == "limit_neighbors":
        pos_lim = torch.tensor(_LIMIT, dtype=torch.bfloat16, device=device)
        neg_lim = torch.tensor(-_LIMIT, dtype=torch.bfloat16, device=device)
        pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16, device=device)
        neg_inf = torch.tensor(float("-inf"), dtype=torch.bfloat16, device=device)
        vals_pos = torch.stack(
            [
                torch.nextafter(pos_lim, neg_inf),
                pos_lim,
                torch.nextafter(pos_lim, pos_inf),
                torch.nextafter(torch.nextafter(pos_lim, pos_inf), pos_inf),
            ]
        )
        vals_neg = torch.stack(
            [
                torch.nextafter(neg_lim, neg_inf),
                neg_lim,
                torch.nextafter(neg_lim, pos_inf),
                torch.nextafter(torch.nextafter(neg_lim, pos_inf), pos_inf),
            ]
        )
        gate_vals = torch.cat([vals_pos, vals_neg])
        up_vals = torch.cat([vals_neg, vals_pos])
        idx = torch.arange(h, device=device)
        x[:, :h] = gate_vals[idx % gate_vals.numel()].unsqueeze(0).expand(m, -1)
        x[:, h:] = up_vals[(idx + 1) % up_vals.numel()].unsqueeze(0).expand(m, -1)
        return x

    if case == "signed_zero_and_tiny":
        tiny = torch.finfo(torch.bfloat16).tiny
        pos_zero = torch.tensor(0.0, dtype=torch.bfloat16, device=device)
        # Preserve negative zero sign bit 0x8000 explicitly.
        neg_zero = torch.tensor([-32768], dtype=torch.int16, device=device).view(torch.bfloat16).squeeze(0)
        vals = torch.stack(
            [
                pos_zero,
                neg_zero,
                torch.tensor(tiny, dtype=torch.bfloat16, device=device),
                torch.tensor(-tiny, dtype=torch.bfloat16, device=device),
                torch.tensor(1e-4, dtype=torch.bfloat16, device=device),
                torch.tensor(-1e-4, dtype=torch.bfloat16, device=device),
                torch.tensor(1e-3, dtype=torch.bfloat16, device=device),
                torch.tensor(-1e-3, dtype=torch.bfloat16, device=device),
            ]
        )
        idx = torch.arange(h, device=device)
        x[:, :h] = vals[idx % vals.numel()].unsqueeze(0).expand(m, -1)
        x[:, h:] = vals[(idx * 3 + 1) % vals.numel()].unsqueeze(0).expand(m, -1)
        return x

    if case == "large_neg_gate_saturated_up":
        gate_vals = torch.tensor([-1000.0, -100.0, -50.0, -20.0, 20.0, 100.0], dtype=torch.bfloat16, device=device)
        up_vals = torch.tensor([-100.0, -10.5, -10.0, 10.0, 10.5, 100.0], dtype=torch.bfloat16, device=device)
        idx = torch.arange(h, device=device)
        x[:, :h] = gate_vals[idx % gate_vals.numel()].unsqueeze(0).expand(m, -1)
        x[:, h:] = up_vals[(idx + 2) % up_vals.numel()].unsqueeze(0).expand(m, -1)
        return x

    raise ValueError(f"Unknown case: {case}")


@pytest.mark.parametrize("m", _SHAPES_M)
@pytest.mark.parametrize(
    "case",
    ["gaussian", "wide_gaussian", "limit_neighbors", "signed_zero_and_tiny", "large_neg_gate_saturated_up"],
)
@torch.inference_mode()
def test_clipped_swiglu_triton_accuracy_and_boundaries(m, case):
    clipped_swiglu_triton = _import_clipped_swiglu_triton()
    x = _make_boundary_tensor(m, _HIDDEN, case)

    actual = _call_clipped_swiglu(clipped_swiglu_triton, x, _LIMIT, _ALPHA, _BETA)
    expected = _reference_clipped_swiglu(x, _LIMIT, _ALPHA, _BETA)

    max_abs_err, mismatch_rate, _ = _compare_bf16(f"M={m} case={case}", actual, expected)
    assert max_abs_err <= 1e-2, f"M={m} case={case}: max_abs_err={max_abs_err} exceeded 1e-2"
    assert mismatch_rate <= 0.05, f"M={m} case={case}: excessive bit mismatch rate {mismatch_rate:.4%}"


@pytest.mark.parametrize("m", [7, 16])
@torch.inference_mode()
def test_clipped_swiglu_triton_npu_graph_replay(m):
    """Capture on a non-default stream and verify fixed output pointer across replays."""
    clipped_swiglu_triton = _import_clipped_swiglu_triton()
    x_buf = _make_boundary_tensor(m, _HIDDEN, "gaussian")

    capture_stream = torch.npu.Stream()
    capture_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(capture_stream):
        # Warm up Triton specialization before entering graph capture.
        _ = _call_clipped_swiglu(clipped_swiglu_triton, x_buf, _LIMIT, _ALPHA, _BETA)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture_stream):
            out_buf = _call_clipped_swiglu(clipped_swiglu_triton, x_buf, _LIMIT, _ALPHA, _BETA)
    torch.npu.current_stream().wait_stream(capture_stream)

    out_ptr = out_buf.data_ptr()
    for idx, case in enumerate(["wide_gaussian", "limit_neighbors", "large_neg_gate_saturated_up"]):
        new_in = _make_boundary_tensor(m, _HIDDEN, case)
        if idx == 0:
            new_in = -new_in
        x_buf.copy_(new_in)
        graph.replay()
        torch.npu.current_stream().synchronize()
        assert out_buf.data_ptr() == out_ptr
        expected = _reference_clipped_swiglu(x_buf, _LIMIT, _ALPHA, _BETA)
        max_abs_err, mismatch_rate, _ = _compare_bf16(f"graph M={m} replay={idx} ({case})", out_buf, expected)
        assert max_abs_err <= 1e-2
        assert mismatch_rate <= 0.05


def _bench_ms(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.npu.synchronize()
    return float(start.elapsed_time(end)) / iters


@torch.inference_mode()
def test_clipped_swiglu_probe_and_bench():
    """Probe native npu_clipped_swiglu on A5 CANN P253 and benchmark 43-layer cost."""
    x16 = _make_boundary_tensor(16, _HIDDEN, "wide_gaussian")
    x7 = _make_boundary_tensor(7, _HIDDEN, "wide_gaussian")
    ref16 = _reference_clipped_swiglu(x16, _LIMIT, _ALPHA, _BETA)

    eager_16_ms = _bench_ms(lambda: _reference_clipped_swiglu(x16, _LIMIT, _ALPHA, _BETA))
    eager_7_ms = _bench_ms(lambda: _reference_clipped_swiglu(x7, _LIMIT, _ALPHA, _BETA))
    eager_43_ms = 40.0 * eager_16_ms + 3.0 * eager_7_ms
    print(
        f"[bench] eager: M16={eager_16_ms * 1000:.2f}us, M7={eager_7_ms * 1000:.2f}us, "
        f"43-layer={eager_43_ms:.3f}ms"
    )

    native_fn = getattr(torch_npu, "npu_clipped_swiglu", None)
    if native_fn is None:
        print("[probe] torch_npu.npu_clipped_swiglu: not exposed")
    else:
        try:
            native_out = native_fn(x16, interleaved=False, alpha=_ALPHA, limit=_LIMIT, bias=_BETA)
            _compare_bf16("native npu_clipped_swiglu M=16", native_out, ref16)
            nat_16_ms = _bench_ms(lambda: native_fn(x16, interleaved=False, alpha=_ALPHA, limit=_LIMIT, bias=_BETA))
            nat_7_ms = _bench_ms(lambda: native_fn(x7, interleaved=False, alpha=_ALPHA, limit=_LIMIT, bias=_BETA))
            print(
                f"[bench] native: M16={nat_16_ms * 1000:.2f}us, M7={nat_7_ms * 1000:.2f}us, "
                f"43-layer={40.0 * nat_16_ms + 3.0 * nat_7_ms:.3f}ms"
            )
        except Exception as exc:
            print(f"[probe] torch_npu.npu_clipped_swiglu failed on A5: {type(exc).__name__}: {exc}")

    try:
        from vllm_ascend.ops.triton.activation.clipped_swiglu import clipped_swiglu_triton
    except ImportError:
        print("[bench] clipped_swiglu_triton: not available yet (skipped)")
        return

    tri_16_ms = _bench_ms(lambda: _call_clipped_swiglu(clipped_swiglu_triton, x16, _LIMIT, _ALPHA, _BETA))
    tri_7_ms = _bench_ms(lambda: _call_clipped_swiglu(clipped_swiglu_triton, x7, _LIMIT, _ALPHA, _BETA))
    tri_43_ms = 40.0 * tri_16_ms + 3.0 * tri_7_ms
    print(
        f"[bench] triton: M16={tri_16_ms * 1000:.2f}us, M7={tri_7_ms * 1000:.2f}us, "
        f"43-layer={tri_43_ms:.3f}ms (speedup={eager_43_ms / max(tri_43_ms, 1e-9):.2f}x)"
    )
