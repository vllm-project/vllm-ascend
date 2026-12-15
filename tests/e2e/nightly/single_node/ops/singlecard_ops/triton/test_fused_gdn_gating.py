import pytest
import torch

from vllm_ascend._310p.ops.fla.fused_gdn_gating import fused_gdn_gating_pytorch
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

# Reference accuracy criteria (docs/source/developer_guide/contribution/triton_operators.md)
FP32_RTOL, FP32_ATOL = 2**-10, 2**-16
BETA_TOLERANCES = {
    torch.float32: (FP32_RTOL, FP32_ATOL),
    torch.float16: (2**-9, 2**-9),
    torch.bfloat16: (1e-2, 1e-2),
}


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("output_raw_beta", [False, True], ids=["processed-beta", "raw-beta"])
def test_fused_gdn_gating_matches_reference(output_raw_beta):
    init_device_properties_triton()
    torch.manual_seed(0)
    device = "npu"
    num_tokens, num_heads = 37, 8

    A_log = torch.randn(num_heads, dtype=torch.float16, device=device)
    dt_bias = torch.randn(num_heads, dtype=torch.float16, device=device)
    a = torch.randn(num_tokens, num_heads, dtype=torch.float16, device=device)
    b = torch.randn(num_tokens, num_heads, dtype=torch.float16, device=device)

    g, beta = fused_gdn_gating_patch(A_log, a, b, dt_bias, output_raw_beta=output_raw_beta)
    ref_g, ref_beta = fused_gdn_gating_pytorch(A_log, a, b, dt_bias)

    assert g.shape == beta.shape == (1, num_tokens, num_heads)
    assert g.is_contiguous() and beta.is_contiguous()
    torch.testing.assert_close(g.float().cpu(), ref_g.float().cpu(), rtol=2**-9, atol=2**-9, equal_nan=True)

    if output_raw_beta:
        torch.testing.assert_close(beta.cpu(), b.unsqueeze(0).cpu(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(beta.float().cpu(), ref_beta.float().cpu(), rtol=2**-9, atol=2**-9, equal_nan=True)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_gdn_gating_empty_input(dtype: torch.dtype):
    init_device_properties_triton()
    device = "npu"
    num_heads = 32

    A_log = torch.randn(num_heads, dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn(num_heads, dtype=dtype, device=device) * 0.2
    ba = torch.empty(0, num_heads * 2, dtype=dtype, device=device)
    a_nc, b_nc = ba.chunk(2, dim=-1)

    tri_g, tri_beta = fused_gdn_gating_patch(A_log=A_log, a=a_nc, b=b_nc, dt_bias=dt_bias)
    assert tri_g.shape == (1, 0, num_heads) and tri_g.dtype == torch.float32
    assert tri_beta.shape == (1, 0, num_heads) and tri_beta.dtype == dtype


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("num_tokens", [1, 16, 64, 2048])
@pytest.mark.parametrize("num_heads", [1, 4, 8, 24, 32, 48, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_gdn_gating_non_contiguous_and_shapes(num_tokens: int, num_heads: int, dtype: torch.dtype):
    init_device_properties_triton()
    torch.manual_seed(7)
    device = "npu"

    A_log = torch.randn(num_heads, dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn(num_heads, dtype=dtype, device=device) * 0.2
    # 1. Row-strided views from fused ba projection (stride(-1) == 1, non-contiguous)
    ba = torch.randn(num_tokens, num_heads * 2, dtype=dtype, device=device)
    a_nc, b_nc = ba.chunk(2, dim=-1)

    tri_g, tri_beta = fused_gdn_gating_patch(A_log=A_log, a=a_nc, b=b_nc, dt_bias=dt_bias)
    assert tri_g.shape == (1, num_tokens, num_heads) and tri_g.dtype == torch.float32
    assert tri_beta.shape == (1, num_tokens, num_heads) and tri_beta.dtype == dtype
    ref_g, ref_beta = fused_gdn_gating_pytorch(A_log=A_log, a=a_nc.contiguous(), b=b_nc.contiguous(), dt_bias=dt_bias)
    beta_rtol, beta_atol = BETA_TOLERANCES[dtype]
    torch.testing.assert_close(tri_g.cpu(), ref_g.cpu(), rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(tri_beta.float().cpu(), ref_beta.float().cpu(), rtol=beta_rtol, atol=beta_atol)

    # 2. Inner-strided transposed views (stride(-1) != 1 when num_tokens > 1 and num_heads > 1)
    a_t = torch.randn(num_heads, num_tokens, dtype=dtype, device=device).t()
    b_t = torch.randn(num_heads, num_tokens, dtype=dtype, device=device).t()
    tri_g_t, tri_beta_t = fused_gdn_gating_patch(A_log=A_log, a=a_t, b=b_t, dt_bias=dt_bias)
    assert tri_g_t.dtype == torch.float32 and tri_beta_t.dtype == dtype
    ref_g_t, ref_beta_t = fused_gdn_gating_pytorch(A_log=A_log, a=a_t.contiguous(), b=b_t.contiguous(), dt_bias=dt_bias)
    torch.testing.assert_close(tri_g_t.cpu(), ref_g_t.cpu(), rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(tri_beta_t.float().cpu(), ref_beta_t.float().cpu(), rtol=beta_rtol, atol=beta_atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_fused_gdn_gating_npu_graph_replay():
    init_device_properties_triton()
    torch.manual_seed(11)
    device = "npu"
    B, H = 16, 32

    A_log = torch.randn(H, dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn(H, dtype=torch.bfloat16, device=device) * 0.2
    a_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device)
    b_buf = torch.randn(B, H, dtype=torch.bfloat16, device=device)
    g_out = torch.empty(1, B, H, dtype=torch.float32, device=device)
    beta_out = torch.empty(1, B, H, dtype=torch.bfloat16, device=device)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_t, beta_t = fused_gdn_gating_patch(A_log=A_log, a=a_buf, b=b_buf, dt_bias=dt_bias)
        g_out.copy_(g_t)
        beta_out.copy_(beta_t)

    a_buf.copy_(torch.randn(B, H, dtype=torch.bfloat16, device=device))
    b_buf.copy_(torch.randn(B, H, dtype=torch.bfloat16, device=device))
    g.replay()
    torch.npu.synchronize()

    ref_g, ref_beta = fused_gdn_gating_pytorch(A_log=A_log, a=a_buf, b=b_buf, dt_bias=dt_bias)
    beta_rtol, beta_atol = BETA_TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(g_out.cpu(), ref_g.cpu(), rtol=FP32_RTOL, atol=FP32_ATOL)
    torch.testing.assert_close(beta_out.float().cpu(), ref_beta.float().cpu(), rtol=beta_rtol, atol=beta_atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_fused_gdn_gating_negative_softplus_tail(beta: float):
    init_device_properties_triton()
    device = "npu"

    # Exercises deep negative softplus tails (including a + bias = -20 with A_log = 20,
    # where naive log(1 + exp(-20)) rounds to 0 while log1p(exp(-20)) * -exp(20) == -1).
    a = torch.tensor(
        [[-40.0, -30.0, -25.0, -20.0, -18.0, -15.0, -10.0, -5.0, -1.0, 0.0, 1.0, 10.0, 19.9, 20.0, 20.1, 50.0]],
        dtype=torch.float32,
        device=device,
    )
    A_log = torch.tensor(
        [20.0, 20.0, 20.0, 20.0, 18.0, 15.0, 10.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    dt_bias = torch.zeros_like(A_log)
    b = torch.linspace(-10.0, 10.0, a.shape[1], dtype=torch.float32, device=device).unsqueeze(0)

    tri_g, tri_beta = fused_gdn_gating_patch(A_log=A_log, a=a, b=b, dt_bias=dt_bias, beta=beta, threshold=20.0)
    ref_g, ref_beta = fused_gdn_gating_pytorch(A_log=A_log, a=a, b=b, dt_bias=dt_bias, beta=beta, threshold=20.0)

    torch.testing.assert_close(tri_g.cpu(), ref_g.cpu(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(tri_beta.cpu(), ref_beta.cpu(), rtol=1e-5, atol=1e-5)
    if beta == 1.0:
        assert torch.isclose(tri_g[0, 0, 3].cpu(), torch.tensor(-1.0), rtol=1e-5, atol=1e-5)
