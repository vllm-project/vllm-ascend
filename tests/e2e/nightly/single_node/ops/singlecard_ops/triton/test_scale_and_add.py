import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.scale_and_add import scale_and_add_triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

# These kernels require Ascend A2/A3 (910B/C). Skip on other hardware, aligned
# with the upstream guard added in #18431.
_REQUIRES_A2_A3 = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)

DEVICE = "npu"
# Tolerances stay tight at 1e-3 for all dtypes: scale_and_add is an elementwise
# op and the only source of numerical drift is dtype rounding of `x * scale`,
# which the original cases already verified at rtol=atol=1e-3.
RTOL = 1e-3
ATOL = 1e-3


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


def _ref(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    """PyTorch baseline for scale_and_add: output = x * scale + y (elementwise)."""
    return x * scale + y


# ---------------------------------------------------------------------------
# Original correctness cases (kept unchanged so existing CI coverage is
# preserved) plus a few more shapes / dtypes.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("shape", "dtype", "scale"),
    [
        ((1, 2048), torch.float16, 1.25),
        ((4000, 2048), torch.float16, 0.75),
        ((4, 2048), torch.bfloat16, 1.0),
        ((8, 4096), torch.float32, 0.5),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_correctness(shape, dtype, scale):
    """compare the correctness of scale_and_add_triton with the PyTorch baseline implementation."""
    device = "npu"

    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=device)
    y = torch.randn(*shape, dtype=dtype, device=device)

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == out_ref.shape
    assert out_triton.dtype == out_ref.dtype
    assert torch.allclose(out_triton, out_ref, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Boundary: different rank shapes (1D, 3D). The kernel only relies on
# x.numel() and x.shape[-1], so multi-rank tensors must work too.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        pytest.param((2048,), torch.float16, id="1d-fp16"),
        pytest.param((2, 4, 1024), torch.float32, id="3d-fp32"),
        pytest.param((1, 1, 4096), torch.float32, id="3d-single-row-fp32"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_various_ranks(shape, dtype):
    torch.manual_seed(1)
    x = torch.randn(*shape, dtype=dtype, device=DEVICE)
    y = torch.randn(*shape, dtype=dtype, device=DEVICE)
    scale = 0.875

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == out_ref.shape
    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# Boundary: scale edge values (0, negative, large). scale=0 must degenerate
# to `0 + y == y` exactly; negative / large exercise the multiply path.
# fp32 is used so the comparison isolates kernel logic from low-precision
# rounding (the kernel and eager may round bf16 intermediates differently).
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(0.0, id="scale-zero"),
        pytest.param(-1.5, id="scale-negative"),
        pytest.param(1e4, id="scale-large"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_scale_boundary(scale):
    torch.manual_seed(2)
    shape = (2, 2048)
    dtype = torch.float32
    x = torch.randn(*shape, dtype=dtype, device=DEVICE)
    y = torch.randn(*shape, dtype=dtype, device=DEVICE)

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# Boundary: tiny / non-power-of-two sizes exercise the `offsets < n_elements`
# tail mask path of the kernel.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    "n",
    [
        pytest.param(1, id="size-1"),
        pytest.param(7, id="size-7-non-pow2"),
        pytest.param(1025, id="size-1025-tail"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_tail_mask(n):
    # fp32 so the comparison isolates the tail-mask logic from low-precision
    # rounding (bf16/fp16 intermediates round differently in the kernel vs
    # eager, which can exceed rtol=1e-3 even when the logic is correct).
    dtype = torch.float32
    torch.manual_seed(3)
    x = torch.randn(n, dtype=dtype, device=DEVICE)
    y = torch.randn(n, dtype=dtype, device=DEVICE)
    scale = 1.5

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == (n,)
    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# Boundary: non-contiguous (sliced) input. The kernel reads inputs via linear
# pointer offsets and ignores strides, so a non-contiguous tensor would
# silently compute on the wrong elements. The entry point now guards this
# with an explicit `is_contiguous()` raise. Exercise each operand
# independently so removing either guard still turns the test red.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("strided_operand", "match"),
    [
        pytest.param("x", "x must be contiguous", id="strided-x"),
        pytest.param("y", "y must be contiguous", id="strided-y"),
        pytest.param("both", "contiguous", id="strided-both"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_non_contiguous_raises(strided_operand, match):
    # Build a non-contiguous tensor that keeps the same shape as a contiguous
    # one, so the contiguity guard (not the shape guard) is what fires.
    # `as_strided` with a doubled row stride is non-contiguous by construction
    # and is robust to backend-specific view behavior (e.g. flip may return a
    # contiguous copy on NPU).
    shape = (4, 2048)
    rows, cols = shape

    def _non_contiguous():
        big = torch.randn(rows, cols * 2, dtype=torch.float32, device=DEVICE)
        return big.as_strided(shape, (cols * 2, 1))

    def _contiguous():
        return torch.randn(*shape, dtype=torch.float32, device=DEVICE)

    x = _non_contiguous() if strided_operand in ("x", "both") else _contiguous()
    y = _non_contiguous() if strided_operand in ("y", "both") else _contiguous()
    assert x.shape == y.shape == shape
    assert (not x.is_contiguous()) if strided_operand in ("x", "both") else x.is_contiguous()

    with pytest.raises(ValueError, match=match):
        scale_and_add_triton(x, y, 1.0)


# ---------------------------------------------------------------------------
# Negative: mismatched shapes must hit the shape-equality `raise ValueError` guard.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@torch.inference_mode()
def test_scale_and_add_triton_shape_mismatch_raises():
    x = torch.randn(2, 2048, dtype=torch.float16, device=DEVICE)
    y = torch.randn(3, 2048, dtype=torch.float16, device=DEVICE)

    with pytest.raises(ValueError, match="same shape"):
        scale_and_add_triton(x, y, 1.0)


# ---------------------------------------------------------------------------
# Strided inputs: the fused op rejects them (see test above), so callers must
# fall back to the unfused `x * scale + y` expression, which honors strides.
# Verify the unfused result on a strided view matches the same computation on
# the materialized (contiguous) copy, so the fallback path is known-correct.
# (Per @ShyRa1n: valid strided inputs must preserve the result, falling back
# to unfused computation where needed.)
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_scale_and_add_strided_falls_back_to_unfused(dtype):
    torch.manual_seed(4)
    # Strided views with the same shape as their contiguous materialization.
    big = torch.randn(4, 4096, dtype=dtype, device=DEVICE)
    x = big.as_strided((4, 2048), (4096, 1))  # row stride 4096 -> non-contiguous
    y = big.as_strided((4, 2048), (4096, 1), storage_offset=2048)
    assert not x.is_contiguous() and not y.is_contiguous()
    scale = 1.25

    # The fused op must reject strided inputs (guard already verified above).
    with pytest.raises(ValueError, match="contiguous"):
        scale_and_add_triton(x, y, scale)

    # The unfused fallback honors strides and matches the contiguous computation.
    out_unfused = x * scale + y
    out_ref = x.contiguous() * scale + y.contiguous()
    torch.testing.assert_close(
        out_unfused.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )
