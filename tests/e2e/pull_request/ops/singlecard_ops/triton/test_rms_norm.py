import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.rms_norm import triton_q_rms
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"
TOLERANCES = {
    torch.float16: (2e-3, 2e-2),
    torch.bfloat16: (2e-2, 5e-2),
    torch.float32: (1e-4, 1e-4),
}


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


def rms_norm_ref(x: torch.Tensor, eps: float) -> torch.Tensor:
    x_fp32 = x.cpu().float()
    out = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + eps)
    return out.to(x.dtype)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("shape", "eps", "dtype"),
    [
        pytest.param((1, 1, 128), 1e-6, torch.float16, id="single-row-dtype0"),
        pytest.param((1, 1, 128), 1e-6, torch.bfloat16, id="single-row-dtype1"),
        pytest.param((2, 8, 512), 1e-5, torch.bfloat16, id="multi-head-dtype1"),
        pytest.param((1, 17, 2048), 1e-5, torch.bfloat16, id="max-hidden-size-dtype1"),
        pytest.param((1, 17, 2048), 1e-5, torch.float32, id="max-hidden-size-dtype2"),
    ],
)
@torch.inference_mode()
def test_triton_q_rms_correctness(dtype, shape, eps):
    torch.manual_seed(42)
    q = (torch.randn(shape, dtype=torch.float32) * 0.5).to(dtype=dtype, device=DEVICE)

    actual = triton_q_rms(q, eps)
    expected = rms_norm_ref(q, eps)
    rtol, atol = TOLERANCES[dtype]

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(
        actual.float().cpu(),
        expected.float().cpu(),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
def test_triton_q_rms_fp16_no_overflow():
    # Sum of squares (512 * 16^2 = 131072) and outlier squares (300^2 = 90000)
    # exceed FP16 max (65504) and must accumulate in FP32 without zeroing out.
    q_const = torch.full((4, 64, 512), 16.0, dtype=torch.float16, device=DEVICE)
    actual_const = triton_q_rms(q_const, 1e-6)
    expected_const = rms_norm_ref(q_const, 1e-6)
    torch.testing.assert_close(
        actual_const.float().cpu(),
        expected_const.float().cpu(),
        rtol=TOLERANCES[torch.float16][0],
        atol=TOLERANCES[torch.float16][1],
    )

    torch.manual_seed(0)
    q_outlier = torch.randn((4, 64, 512), dtype=torch.float16, device=DEVICE)
    q_outlier[:, :, 0] = 300.0
    actual_outlier = triton_q_rms(q_outlier, 1e-6)
    expected_outlier = rms_norm_ref(q_outlier, 1e-6)
    torch.testing.assert_close(
        actual_outlier.float().cpu(),
        expected_outlier.float().cpu(),
        rtol=TOLERANCES[torch.float16][0],
        atol=TOLERANCES[torch.float16][1],
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_triton_q_rms_sliced_non_contiguous_input(dtype):
    # A Q view sliced from a wider projection preserves a padded row stride after
    # view(total_batch, dim), while torch.empty_like(q) allocates a compact output.
    torch.manual_seed(0)
    packed = torch.randn((64, 1, 768), dtype=torch.float32, device=DEVICE).to(dtype)
    q_sliced = packed[..., :512]
    assert q_sliced.view(-1, 512).stride(0) == 768

    actual = triton_q_rms(q_sliced, 1e-6)
    expected = rms_norm_ref(q_sliced.contiguous(), 1e-6)
    rtol, atol = TOLERANCES[dtype]

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(
        actual.float().cpu(),
        expected.float().cpu(),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_triton_q_rms_rejects_unsupported_dim():
    q = torch.empty((1, 1, 2049), dtype=torch.float16, device=DEVICE)

    with pytest.raises(NotImplementedError, match="dim > 2048 not supported"):
        triton_q_rms(q, 1e-5)
