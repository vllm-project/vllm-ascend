import gc
import subprocess
import sys

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _l2norm_ref(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None) -> torch.Tensor:
    x_fp32 = x.float()
    out = x_fp32 * torch.rsqrt((x_fp32 * x_fp32).sum(dim=-1, keepdim=True) + eps)
    return out.to(output_dtype or x.dtype)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("B", "T", "H", "D", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (1, 63, 1, 60, torch.float),
            (2, 500, 4, 64, torch.float),
            (2, 1000, 2, 100, torch.float),
            (3, 1024, 4, 128, torch.float),
            (1, 16, 16, 128, torch.bfloat16),
            (2, 37, 8, 96, torch.float16),
            (1, 96, 16, 128, torch.bfloat16),
            (1, 100, 16, 128, torch.bfloat16),
            (1, 2048, 16, 128, torch.bfloat16),
            (1, 32, 4, 512, torch.bfloat16),
            (1, 32, 4, 2048, torch.bfloat16),
        ]
    ],
)
def test_l2norm(B: int, T: int, H: int, D: int, dtype: torch.dtype):
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"
    rtol, atol = (3e-4, 1e-3) if dtype == torch.float32 else (3e-3, 5e-3)
    if dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    x = torch.randn(B, T, H, D, dtype=dtype).to(device).requires_grad_(True)
    x = x * 0.5 + 0.3

    ref = _l2norm_ref(x)
    tri = l2norm_fwd(x)

    assert torch.allclose(tri, ref, rtol=rtol, atol=atol)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_l2norm_non_contiguous_and_edge_cases():
    torch.manual_seed(42)
    init_device_properties_triton()
    device = "npu"

    # Non-contiguous 2D slice (previously corrupted silently)
    full = torch.randn(32, 256, device=device, dtype=torch.bfloat16)
    sl = full[:, :128]
    ref_sl = _l2norm_ref(sl)
    tri_sl = l2norm_fwd(sl)
    torch.testing.assert_close(tri_sl, ref_sl, rtol=1e-2, atol=1e-2)

    # Non-contiguous 4D transposed view
    x4 = torch.randn(2, 16, 32, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)
    ref4 = _l2norm_ref(x4)
    tri4 = l2norm_fwd(x4)
    torch.testing.assert_close(tri4, ref4, rtol=1e-2, atol=1e-2)

    # Empty tensor and output_dtype override
    empty = torch.empty(1, 0, 16, 128, device=device, dtype=torch.bfloat16)
    out_empty = l2norm_fwd(empty, output_dtype=torch.float32)
    assert out_empty.shape == empty.shape and out_empty.dtype == torch.float32

    # NPUGraph capture and replay
    x_buf = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
    out_buf = torch.empty_like(x_buf)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_buf.copy_(l2norm_fwd(x_buf))
    x_buf.copy_(torch.randn(64, 128, device=device, dtype=torch.bfloat16))
    g.replay()
    torch.npu.synchronize()
    ref_g = _l2norm_ref(x_buf)
    torch.testing.assert_close(out_buf, ref_g, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_l2norm_small_norm_epsilon(dtype: torch.dtype):
    init_device_properties_triton()
    device = "npu"
    rtol, atol = (3e-4, 1e-4) if dtype == torch.float32 else (1e-2, 1e-3)

    # Row 0: single 1e-4 entry; default eps=1e-6 yields ~0.0995 (vs F.normalize's 1.0)
    # Row 1: all-zero row (must stay zero without NaN)
    # Row 2: normal-scale row in the same tile
    x = torch.zeros(3, 128, device=device, dtype=dtype)
    x[0, 0] = 1e-4
    x[2] = 0.5

    ref = _l2norm_ref(x)
    tri = l2norm_fwd(x)
    torch.testing.assert_close(tri, ref, rtol=rtol, atol=atol)

    # Non-default eps check (guards do_not_specialize=["eps", ...])
    ref_eps = _l2norm_ref(x, eps=1e-4)
    tri_eps = l2norm_fwd(x, eps=1e-4)
    torch.testing.assert_close(tri_eps, ref_eps, rtol=rtol, atol=atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_l2norm_max_feature_dim_boundary(dtype: torch.dtype):
    init_device_properties_triton()
    torch.manual_seed(42)
    device = "npu"
    # Tighten atol well below 1 / sqrt(16384) ~= 0.0078125 per the reference accuracy
    # criteria so an all-zero output cannot pass for any dtype.
    tols = {
        torch.float32: (2**-10, 2**-16),
        torch.float16: (2**-9, 2**-9),
        torch.bfloat16: (2**-6, 2**-10),
    }
    rtol, atol = tols[dtype]

    # D=16383 and D=16384 both pad to BD=16384 (64 KiB in fp32) and must succeed.
    # Row 0 tests random inputs; row 1 is all-ones (~0.0078125 after L2 norm at D=16384).
    for dim in (16383, 16384):
        x = torch.randn(2, dim, device=device, dtype=dtype) * 0.5 + 0.1
        x[1] = 1.0
        torch.testing.assert_close(l2norm_fwd(x), _l2norm_ref(x), rtol=rtol, atol=atol)

    # D=16385 pads to BD=32768 (128 KiB in fp32) and must fail fast with RuntimeError
    # before Triton compilation rather than hitting a UB overflow MLIRCompilationError.
    x_over = torch.randn(2, 16385, device=device, dtype=dtype)
    with pytest.raises(RuntimeError, match="doesn't support feature dim > 16384"):
        l2norm_fwd(x_over)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_l2norm_cold_process_standalone():
    code = (
        "import torch, torch_npu; "
        "from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd; "
        "x = torch.randn(8, 128, device='npu', dtype=torch.bfloat16); "
        "y = l2norm_fwd(x); "
        "torch.npu.synchronize(); "
        "assert y.shape == (8, 128) and y.dtype == torch.bfloat16"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, f"Cold-process call failed:\n{result.stderr}"
