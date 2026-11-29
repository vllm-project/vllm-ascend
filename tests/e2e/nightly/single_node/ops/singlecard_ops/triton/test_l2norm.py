import gc

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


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
            (1, 2048, 16, 128, torch.bfloat16),
            (1, 32, 4, 512, torch.bfloat16),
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

    ref = F.normalize(x.float(), dim=-1, p=2).to(dtype)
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
    ref_sl = F.normalize(sl.float(), dim=-1, p=2).to(torch.bfloat16)
    tri_sl = l2norm_fwd(sl)
    torch.testing.assert_close(tri_sl, ref_sl, rtol=1e-2, atol=1e-2)

    # Non-contiguous 4D transposed view
    x4 = torch.randn(2, 16, 32, 128, device=device, dtype=torch.bfloat16).transpose(1, 2)
    ref4 = F.normalize(x4.float(), dim=-1, p=2).to(torch.bfloat16)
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
    ref_g = F.normalize(x_buf.float(), dim=-1, p=2).to(torch.bfloat16)
    torch.testing.assert_close(out_buf, ref_g, rtol=1e-2, atol=1e-2)
