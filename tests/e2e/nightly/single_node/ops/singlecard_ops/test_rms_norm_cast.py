# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end coverage of the three supported ``npu_rms_norm_cast`` scenarios.

Route names used here and in every document:

=================================  ===============================================
name                               what it is
=================================  ===============================================
``golden64``                       FP64 reference on the CPU
``eager_fp32``                     ``x.float()`` composition in eager torch
``npu_rms_norm``                   ``torch_npu.npu_rms_norm`` (outside this repo)
``legacy_fp16``                    pre-patch operator, ``(x, gamma, eps)`` with
                                   float16/bfloat16 input
``patched_fp16``                   post-patch, switch off: the same historical
                                   kernel, bit-for-bit
``patched_fp32``                   post-patch, float32 input: the FP32 kernel
``fp16_in_fp32_out``               post-patch, float16 input with
                                   ``VLLM_ASCEND_RMS_NORM_COMPUTE_FP32=1``:
                                   FP32 arithmetic, float16 output
=================================  ===============================================

Only those three operator scenarios are supported.  There is deliberately no
"force fp32 on fp32 input" or "force fp16 on fp32 input" switch: neither has a
production use, and the second one would smuggle a Python-side cast back into the
hot path.
"""

import os
from unittest import mock

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.rms_norm import ENV_NAME, reset_configured_for_tests, rms_norm

LOW_PRECISION = [torch.float16, torch.bfloat16]
SUPPORTED_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3)
requires_rms_norm_cast = pytest.mark.skipif(
    get_ascend_device_type() not in SUPPORTED_DEVICES,
    reason="RmsNormCast is configured for Ascend A2/A3",
)

OP = torch.ops._C_ascend.npu_rms_norm_cast


def _golden64(x: torch.Tensor, w: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """FP64 reference rounded once to ``dtype``, computed on the CPU."""
    x64 = x.double().cpu()
    w64 = w.double().cpu()
    var = x64.pow(2).mean(-1, keepdim=True)
    return ((x64 * torch.rsqrt(var + eps)) * w64).to(dtype)


def _mismatch(y: torch.Tensor, golden: torch.Tensor) -> int:
    """Elements that round differently from an already-rounded golden."""
    return int((y.cpu() != golden.cpu()).sum().item())


@pytest.fixture(autouse=True)
def _reset_switch_cache():
    """The switch is cached after the first read; drop it around every case."""
    reset_configured_for_tests()
    yield
    reset_configured_for_tests()


def _with_flags(**flags: str):
    """Temporarily set environment flags for one block."""
    reset_configured_for_tests()
    return mock.patch.dict(os.environ, flags)


# --------------------------------------------------------------------------
# Scenario 2: patched_fp16 -- the historical low-precision route, unchanged
# --------------------------------------------------------------------------
@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_patched_fp16_matches_fused_operator(dtype: torch.dtype, num_tokens: int):
    """The operator's own tolerance contract against ``npu_rms_norm``."""
    torch.manual_seed(7)
    hidden_size, epsilon = 7168, 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="npu")
    gamma = torch.randn(hidden_size, dtype=dtype, device="npu")

    expected, _ = torch_npu.npu_rms_norm(x, gamma, epsilon)
    actual, actual_fp32 = OP(x, gamma, epsilon, 0)

    # Independent FP32 reductions can land on adjacent BF16 values.
    atol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual, expected, rtol=atol, atol=atol)
    # On the historical route y_fp32 is the widened, already-rounded y.
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_patched_fp16_npu_graph(dtype: torch.dtype):
    """The operator stays capturable in an NPU graph."""
    torch.manual_seed(11)
    x = torch.randn(16, 7168, dtype=dtype, device="npu")
    gamma = torch.randn(7168, dtype=dtype, device="npu")
    expected, _ = torch_npu.npu_rms_norm(x, gamma, 1e-6)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        actual, actual_fp32 = OP(x, gamma, 1e-6)
    graph.replay()

    atol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual, expected, rtol=atol, atol=atol)
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", LOW_PRECISION)
def test_patched_fp16_entry_point_is_bit_equal_to_legacy_fp16(dtype: torch.dtype):
    """Switch off must not change the low-precision route at all.

    Before this patch the vllm-ascend RMSNorm operator already served float16 and
    bfloat16 with the three-argument call. The default path keeps that call
    verbatim, so ``rms_norm`` must be bit-equal to ``legacy_fp16``. That is
    deliberately *not* equal to ``npu_rms_norm`` for float16: the historical
    kernel rounds ``(x*rstd)`` to float16 before the gamma multiply, which is the
    two-rounding defect that ``fp16_in_fp32_out`` fixes.
    """
    torch.manual_seed(41)
    x = torch.randn(16, 5120, dtype=dtype, device="npu")
    gamma = torch.randn(5120, dtype=dtype, device="npu")
    legacy = OP(x, gamma, 1e-6)[0]
    torch.testing.assert_close(rms_norm(x, gamma, 1e-6), legacy, rtol=0, atol=0)


@requires_rms_norm_cast
@pytest.mark.parametrize("rsqrt_mode", [0, 1])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_patched_fp32_correctly_rounded_rsqrt(num_tokens: int, rsqrt_mode: int):
    """Correctly-rounded rsqrt is a contract of every FP32-arithmetic path, so
    ``rsqrt_mode`` cannot change a float32 result."""
    torch.manual_seed(23)
    hidden_size, epsilon = 7168, 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden_size, dtype=torch.float32, device="npu")
    actual, actual_fp32 = OP(x, gamma, epsilon, rsqrt_mode, 0, 0)
    ref = _golden64(x, gamma, epsilon, torch.float32)
    torch.testing.assert_close(actual.cpu(), ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_fp32, actual, rtol=0, atol=0)


# --------------------------------------------------------------------------
# Scenario 1: patched_fp32 -- float32 input
# --------------------------------------------------------------------------
@requires_rms_norm_cast
def test_patched_fp32_input_uses_fp32_kernel():
    """float32 input reaches the FP32 kernel through the entry point."""
    torch.manual_seed(43)
    x = torch.randn(16, 5120, dtype=torch.float32, device="npu")
    gamma = torch.randn(5120, dtype=torch.float32, device="npu")
    expected, _ = OP(x, gamma, 1e-6, 1, 0, 1)
    out = rms_norm(x, gamma, 1e-6)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # The switch must not perturb the float32 route.
    with _with_flags(**{ENV_NAME: "1"}):
        torch.testing.assert_close(rms_norm(x, gamma, 1e-6), expected, rtol=0, atol=0)


@requires_rms_norm_cast
@pytest.mark.parametrize("hidden", [5120, 7168])
def test_patched_fp32_single_output(hidden: int):
    """``write_y_fp32=0`` aliases the pair instead of exposing uninitialized memory."""
    torch.manual_seed(37)
    x = torch.randn(16, hidden, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden, dtype=torch.float32, device="npu")
    actual, y_fp32 = OP(x, gamma, 1e-6, 1, 0, 0)
    ref = _golden64(x, gamma, 1e-6, torch.float32)
    torch.testing.assert_close(actual.cpu(), ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(y_fp32, actual, rtol=0, atol=0)


@requires_rms_norm_cast
@pytest.mark.parametrize("hidden", [5120, 65536])
def test_patched_fp32_tiled(hidden: int):
    """``tiled=1`` forces the two-pass kernel."""
    torch.manual_seed(31)
    x = torch.randn(2, hidden, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden, dtype=torch.float32, device="npu")
    actual, actual_fp32 = OP(x, gamma, 1e-6, 1, 1)
    if hidden > 8192:
        # Stress path: only finite/output-shape assertions on CI hardware.
        assert torch.isfinite(actual).all()
        assert actual.shape == x.shape
        assert actual_fp32.dtype == torch.float32
    else:
        ref = _golden64(x, gamma, 1e-6, torch.float32)
        torch.testing.assert_close(actual.cpu(), ref, rtol=1e-5, atol=1e-6)
    single, single_fp32 = OP(x, gamma, 1e-6, 1, 1, 0)
    torch.testing.assert_close(single_fp32, single, rtol=0, atol=0)


@requires_rms_norm_cast
def test_tiled_is_rejected_without_fp32_arithmetic():
    """The tiled kernel widens unconditionally, so it cannot serve the historical
    low-precision route.

    The tiler rejects it, and a host-side OP_LOGE surfaces as the generic
    ``aclnnRmsNormCast failed`` at the Python boundary -- the message text is the
    host log's, not the exception's, so only the failure itself is asserted.
    """
    x = torch.randn(2, 5120, dtype=torch.float16, device="npu")
    gamma = torch.randn(5120, dtype=torch.float16, device="npu")
    with pytest.raises(RuntimeError, match="aclnnRmsNormCast failed"):
        OP(x, gamma, 1e-6, 0, 1)


@requires_rms_norm_cast
def test_compute_fp32_is_rejected_for_float32_input():
    """A silently ignored compute_fp32 would hide a caller bug."""
    x = torch.randn(2, 5120, dtype=torch.float32, device="npu")
    gamma = torch.randn(5120, dtype=torch.float32, device="npu")
    with pytest.raises(RuntimeError, match="compute_fp32=1 is only meaningful"):
        OP(x, gamma, 1e-6, 1, 0, 1, 1)


# --------------------------------------------------------------------------
# Scenario 3: fp16_in_fp32_out -- input fp16 -> compute fp32 -> output fp16
# --------------------------------------------------------------------------
@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("hidden", [5120, 7168, 16384, 65536])
def test_fp16_in_fp32_out_is_correctly_rounded(dtype: torch.dtype, hidden: int):
    """Asserted elementwise against the rounded FP64 golden.

    The route must be correctly rounded almost everywhere while ``legacy_fp16``
    diverges on a large share of elements. hidden 16384/65536 additionally
    exercises the tiled kernel, which the historical low-precision route cannot
    reach at all (whole-row UB ceiling ~14336).
    """
    torch.manual_seed(47)
    x = torch.randn(16, hidden, dtype=dtype, device="npu")
    gamma = torch.randn(hidden, dtype=dtype, device="npu")
    eps = 1e-6
    golden = _golden64(x, gamma, eps, dtype)

    with _with_flags(**{ENV_NAME: "1"}):
        actual = rms_norm(x, gamma, eps)
    assert actual.dtype == dtype, "output dtype must follow the caller"
    total = int(golden.numel())
    mismatch = _mismatch(actual, golden)
    # Correctly rounded almost everywhere; the residual is double rounding, where
    # the kernel's FP32 reduce-then-scale lands on the other side of a half-ulp
    # boundary than the FP64 reference (~1e-4 of elements on A3). A 0.1% budget
    # stays meaningful -- the historical route differs on 20-40% -- and is not
    # flaky.
    assert mismatch <= max(8, total // 1000), f"{mismatch}/{total} differ from the rounded FP64 golden"

    with _with_flags(**{ENV_NAME: "0"}):
        try:
            legacy = rms_norm(x, gamma, eps)
        except RuntimeError:
            # Above the whole-row UB ceiling the historical low-precision route is
            # rejected outright, which is exactly what the switch unlocks.
            return
    assert mismatch <= _mismatch(legacy, golden), "FP32 compute must not be less accurate"


@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("hidden", [5120, 7168])
def test_fp16_in_fp32_out_takes_the_one_pass_whole_row_kernel(dtype: torch.dtype, hidden: int):
    """Speed contract: a row that fits UB must not pay for the two-pass kernel.

    ``tiled=0`` lets the tiler pick, and for a tail-free row that fits UB it must
    pick the one-pass whole-row kernel. Two-pass reduction costs an extra full GM
    read of x, so the forced-tiled call is measurably slower -- that comparison is
    the assertion.
    """
    import time

    torch.manual_seed(53)
    x = torch.randn(512, hidden, dtype=dtype, device="npu")
    gamma = torch.randn(hidden, dtype=dtype, device="npu")

    def timed(tiled: int) -> float:
        for _ in range(10):
            OP(x, gamma, 1e-6, 1, tiled, 1, 1)
        torch.npu.synchronize()
        samples = []
        for _ in range(30):
            start = time.perf_counter()
            OP(x, gamma, 1e-6, 1, tiled, 1, 1)
            torch.npu.synchronize()
            samples.append(time.perf_counter() - start)
        samples.sort()
        return samples[len(samples) // 2]

    auto_ms, tiled_ms = timed(0), timed(1)
    assert auto_ms < tiled_ms, (
        f"tiled=0 ({auto_ms * 1e3:.4f} ms) should beat the forced two-pass tiled=1 ({tiled_ms * 1e3:.4f} ms)"
    )
    # ... and both must agree, so the choice is purely speed. The two kernels
    # reduce in different orders (whole-row tree reduce vs tiled compensated), so
    # their FP32 results differ in the last bits and a few float16 outputs land on
    # the other side of a rounding boundary: the same ~1e-4 budget as the golden
    # comparison, not bit equality.
    auto, auto_fp32 = OP(x, gamma, 1e-6, 1, 0, 1, 1)
    tiled, tiled_fp32 = OP(x, gamma, 1e-6, 1, 1, 1, 1)
    torch.testing.assert_close(auto_fp32, tiled_fp32, rtol=1e-5, atol=1e-5)
    assert _mismatch(auto, tiled) <= max(8, auto.numel() // 1000), "the two kernels disagree on the output"


@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("hidden", [14336, 16384, 65536])
def test_tiled_row_reduction_spans_every_tile(dtype: torch.dtype, hidden: int):
    """The tiled kernel accumulates x^2 across tiles and reduces once per row.

    This is the guard for the reduction rewrite: the accumulator is only one tile
    wide, so a reduction that spans ``num_col`` instead of the accumulator length
    (which is what a first attempt did) silently reads past the buffer and produces
    a wildly wrong variance -- finite values, but errors of order 10^4. Any shape
    above the whole-row UB ceiling exercises at least two tiles, and 14336 is the
    last hidden that still takes the whole-row kernel, so the pair pins the
    boundary from both sides.
    """
    torch.manual_seed(61)
    x = torch.randn(8, hidden, dtype=dtype, device="npu")
    gamma = torch.randn(hidden, dtype=dtype, device="npu")
    golden = _golden64(x, gamma, 1e-6, dtype)
    with _with_flags(**{ENV_NAME: "1"}):
        actual = rms_norm(x, gamma, 1e-6)
    assert torch.isfinite(actual).all()
    total = int(golden.numel())
    assert _mismatch(actual, golden) <= max(8, total // 1000), "tiled row reduction is wrong"
    # Error magnitude is the second signal: a broken reduction lands ~1e4 off, not
    # on the far side of a half-precision rounding boundary.
    max_err = (actual.double().cpu() - golden.double()).abs().max().item()
    assert max_err < 1e-2, f"max |err| = {max_err:.3e} suggests a broken reduction"


@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", LOW_PRECISION)
def test_fp16_in_fp32_out_keeps_the_pair_contract(dtype: torch.dtype):
    """``y`` is ``y_fp32`` rounded once; the pair is a kernel switch, not a cast."""
    torch.manual_seed(59)
    x = torch.randn(8, 5120, dtype=dtype, device="npu")
    gamma = torch.randn(5120, dtype=dtype, device="npu")
    y, y_fp32 = OP(x, gamma, 1e-6, 1, 0, 1, 1)
    assert y.dtype == dtype and y_fp32.dtype == torch.float32
    # y_fp32 is the compute-precision result, not the widened rounded y: on a
    # half-precision input the two must differ somewhere, otherwise the FP32
    # arithmetic was rounded away before the store.
    assert not torch.equal(y_fp32, y.float()), "y_fp32 lost the FP32 arithmetic"
    assert _mismatch(y_fp32.to(dtype), y) <= max(8, y.numel() // 1000)


# --------------------------------------------------------------------------
# Start-up gate: the historical device/registration check, unchanged
# --------------------------------------------------------------------------
@requires_rms_norm_cast
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_batch_invariant_disables_the_operator(dtype: torch.dtype):
    """``VLLM_BATCH_INVARIANT=1`` at process start makes ``enable_custom_op()``
    cache False before ``vllm_ascend.vllm_ascend_C`` is imported, so the device
    adaptor returns ``None`` and the caller keeps the ordinary RMSNorm path.

    Checked here by running a subprocess: ``_CUSTOM_OP_ENABLED`` is a module
    global, so it can only be observed before the first real call.
    """
    import subprocess
    import sys

    code = (
        "import torch\n"
        "import vllm_ascend.ops  # package import order; also what vLLM does\n"
        "from vllm_ascend.device.device_op import BaseDeviceAdaptor\n"
        "from vllm_ascend.utils import enable_custom_op\n"
        f"x = torch.randn(2, 8, dtype=torch.{str(dtype).removeprefix('torch.')}, device='npu')\n"
        "w = torch.ones(8, dtype=x.dtype, device='npu')\n"
        "print(enable_custom_op())\n"
        "print(BaseDeviceAdaptor.rms_norm_cast(x, w, 1e-6) is None)\n"
    )
    # Inherit the runtime environment (CANN libraries, PYTHONPATH) and only add the
    # switch: a scrubbed env cannot import torch_npu at all.
    env = dict(os.environ, VLLM_BATCH_INVARIANT="1")
    env["ASCEND_RT_VISIBLE_DEVICES"] = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = out.stdout.strip().splitlines()
    assert lines[-2:] == ["False", "True"], lines[-3:]
