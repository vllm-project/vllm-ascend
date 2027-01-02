import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.activation.swiglustep import _swiglustep_kernel, swiglustep_forward_triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _swiglustep_reference(x: torch.Tensor, limit: float = 7.0) -> torch.Tensor:
    # Independent of the kernel under test: slice gate (first half) and up
    # (second half), apply silu-then-clamp(max) on gate and symmetric clamp
    # on up -- the SwigluStep order, not clamp-then-silu (SwigluOAI).
    d = x.shape[-1] // 2
    gate = torch.nn.functional.silu(x[..., :d]).clamp(max=limit)
    up = x[..., d:].clamp(min=-limit, max=limit)
    return gate * up


# The kernel requires N (= last_dim // 2) to be a multiple of 16 for
# bf16/fp16 (32-byte UB alignment on NPU vector core), so every shape here
# has a last dim that is a multiple of 32. Real MoE shape is N=1280
# (Step-3.7 moe_intermediate_size).
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend NPU",
)
@pytest.mark.parametrize(
    ("shape", "dtype", "limit"),
    [
        ((1, 2560), torch.float16, 7.0),
        ((128, 2560), torch.float16, 7.0),
        ((4000, 2560), torch.bfloat16, 7.0),
        ((4, 128, 2560), torch.bfloat16, 7.0),
        ((8, 4096), torch.float16, 1.0),
        ((4, 16384), torch.bfloat16, 7.0),
        ((131, 49184), torch.float16, 7.0),
    ],
)
@torch.inference_mode()
def test_swiglustep_triton_correctness(shape, dtype, limit):
    """compare swiglustep_forward_triton with an independent pytorch baseline."""
    init_device_properties_triton()
    device = "npu"

    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=device)

    out_triton = swiglustep_forward_triton(x, limit=limit)
    out_ref = _swiglustep_reference(x, limit=limit)

    # bf16 loses ~2 digits around silu(large) / clamp boundary; fp16 is tighter.
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (5e-3, 5e-3)

    assert out_triton.shape == out_ref.shape
    assert out_triton.dtype == out_ref.dtype
    assert torch.allclose(out_triton, out_ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend NPU",
)
@torch.inference_mode()
def test_swiglustep_triton_clamps_to_golden_value():
    """gate=+100 -> silu(~100) clamped to limit(7); up=-100 -> -7; out = -49."""
    init_device_properties_triton()
    # N=16 to satisfy N%16==0 (32-byte UB alignment for fp16)
    x = torch.full((1, 32), 100.0, dtype=torch.float16, device="npu")
    x[:, 16:] = -100.0  # up half = second half of columns

    out = swiglustep_forward_triton(x, limit=7.0)

    assert out.shape == (1, 16)
    expected = torch.full((1, 16), -49.0, dtype=torch.float16, device="npu")
    assert torch.allclose(out, expected, atol=1e-3)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend NPU",
)
@torch.inference_mode()
def test_swiglustep_triton_handles_non_contiguous_input():
    """the wrapper must contiguous() a strided view before launching."""
    init_device_properties_triton()
    torch.manual_seed(0)
    base = torch.randn(4, 5120, dtype=torch.bfloat16, device="npu")
    x = base[:, ::2]  # (4, 2560) strided view, non-contiguous
    assert not x.is_contiguous()

    out_triton = swiglustep_forward_triton(x, limit=7.0)
    out_ref = _swiglustep_reference(x, limit=7.0)

    assert out_triton.shape == out_ref.shape
    assert torch.allclose(out_triton, out_ref, atol=2e-2, rtol=2e-2)


def _count_compiled_variants(kernel_obj) -> int:
    while not hasattr(kernel_obj, "device_caches") and not hasattr(kernel_obj, "cache") and hasattr(kernel_obj, "fn"):
        kernel_obj = kernel_obj.fn
    if hasattr(kernel_obj, "device_caches"):
        return sum(len(v[0] if isinstance(v, tuple) else v) for v in kernel_obj.device_caches.values())
    cache = getattr(kernel_obj, "cache", {})
    return sum(len(v) if isinstance(v, dict) else 1 for v in cache.values())


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend NPU",
)
@torch.inference_mode()
def test_swiglustep_triton_empty_int64_offset_and_constant_m_specialization():
    init_device_properties_triton()
    for empty_shape, expected_shape in (((0, 2560), (0, 1280)), ((3, 0, 2560), (3, 0, 1280)), ((4, 0), (4, 0))):
        out_empty = swiglustep_forward_triton(torch.empty(empty_shape, dtype=torch.bfloat16, device="npu"))
        assert out_empty.shape == expected_shape and out_empty.dtype == torch.bfloat16
    with pytest.raises(AssertionError):
        swiglustep_forward_triton(torch.empty((0, 18), dtype=torch.bfloat16, device="npu"))

    after_first = None
    for idx, m_rows in enumerate((1, 16, 17, 128, 4000)):
        xm = torch.randn((m_rows, 2560), dtype=torch.bfloat16, device="npu")
        swiglustep_forward_triton(xm, limit=7.0)
        torch.npu.synchronize()
        if idx == 0:
            after_first = _count_compiled_variants(_swiglustep_kernel)
    assert _count_compiled_variants(_swiglustep_kernel) == after_first

    free_bytes, _ = torch.npu.mem_get_info()
    if free_bytes < 8 * (1024**3):
        pytest.skip("Requires >= 8 GiB free NPU HBM for >2^31-element int64 offset test")
    num_rows, total_cols = 262160, 8192
    half_cols = total_cols // 2
    x_large = torch.ones((num_rows, total_cols), dtype=torch.bfloat16, device="npu")
    r_idx = torch.arange(20, device="npu", dtype=torch.float32)[:, None]
    c_idx = torch.arange(half_cols, device="npu", dtype=torch.float32)[None, :]
    x_large[262140:262160, :half_cols] = (0.25 + 0.1875 * r_idx + (c_idx % 16) * 0.0625).to(torch.bfloat16)
    x_large[262140:262160, half_cols:] = (-1.75 + 0.25 * r_idx - (c_idx % 8) * 0.125).to(torch.bfloat16)
    out_large = swiglustep_forward_triton(x_large, limit=7.0)
    ref_slice = _swiglustep_reference(x_large[262140:262160], limit=7.0)
    assert out_large.shape == (num_rows, half_cols)
    assert torch.allclose(out_large[262140:262160], ref_slice, atol=2e-2, rtol=2e-2)
