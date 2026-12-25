import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"
TOLERANCES = {
    torch.float16: (2e-3, 2e-2),
    torch.bfloat16: (2e-2, 5e-2),
    torch.float32: (1e-4, 1e-4),
}
# FP32 accuracy criteria for normalization statistics (rstd) per triton_operators.md.
FP32_STAT_TOLERANCE = (2**-10, 2**-16)


@pytest.mark.parametrize("norm_before_gate", [False, True])
@torch.inference_mode()
def test_packed_qkvz_gate_strides(norm_before_gate):
    """Read the GDN Z view without materializing its padded token rows."""
    tokens = 3
    heads, dim, qkv_width = 24, 128, 5120
    packed = torch.randn(tokens, qkv_width + heads * dim, device=DEVICE, dtype=torch.bfloat16)
    z = packed[:, qkv_width:].view(tokens, heads, dim)
    x = torch.randn(tokens * heads, dim, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(dim, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    result, _, _ = layer_norm_fwd_npu(
        x,
        weight,
        None,
        1e-6,
        z=z,
        out=out,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
    )
    reference, _, _ = layer_norm_gated_ref(
        x,
        weight,
        None,
        1e-6,
        z.reshape_as(x),
        None,
        norm_before_gate,
        True,
    )
    torch.testing.assert_close(result.cpu(), reference, rtol=2e-2, atol=5e-2)
    assert result.data_ptr() == out.data_ptr()


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


def layer_norm_gated_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
    z: torch.Tensor | None,
    group_size: int | None,
    norm_before_gate: bool,
    is_rms_norm: bool,
):
    input_dtype = x.dtype
    x = x.cpu().float()
    weight = weight.cpu().float()
    bias = bias.cpu().float() if bias is not None else None
    z = z.cpu().float() if z is not None else None

    num_rows, hidden_size = x.shape
    group_size = group_size or hidden_size
    num_groups = hidden_size // group_size
    x_grouped = x.view(num_rows, num_groups, group_size)
    z_grouped = z.view(num_rows, num_groups, group_size) if z is not None else None

    if z_grouped is not None and not norm_before_gate:
        x_grouped = x_grouped * F.silu(z_grouped)

    if is_rms_norm:
        mean = None
        x_centered = x_grouped
    else:
        mean = x_grouped.mean(dim=-1)
        x_centered = x_grouped - mean.unsqueeze(-1)

    rstd = torch.rsqrt(x_centered.square().mean(dim=-1) + eps)
    output = x_centered * rstd.unsqueeze(-1)
    output = output * weight.view(num_groups, group_size).unsqueeze(0)
    if bias is not None:
        output = output + bias.view(num_groups, group_size).unsqueeze(0)
    if z_grouped is not None and norm_before_gate:
        output = output * F.silu(z_grouped)

    # The kernel stores statistics group-major: [group, row].
    mean = mean.transpose(0, 1).contiguous().flatten() if mean is not None else None
    rstd = rstd.transpose(0, 1).contiguous().flatten()
    return output.reshape_as(x).to(input_dtype), mean, rstd


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend NPU",
)
@pytest.mark.parametrize(
    (
        "shape",
        "group_size",
        "has_bias",
        "has_gate",
        "norm_before_gate",
        "is_rms_norm",
        "dtype",
        "use_out",
    ),
    [
        pytest.param((1, 128), None, True, False, True, False, torch.float32, False, id="layer-norm-bias"),
        pytest.param((67, 192), 96, False, True, True, True, torch.float16, True, id="group-rms-post-gate"),
        pytest.param((5, 256), 128, True, True, False, True, torch.bfloat16, False, id="group-rms-pre-gate"),
        pytest.param((7, 180), 60, True, True, False, False, torch.float16, False, id="group-layer-norm-pre-gate"),
    ],
)
@torch.inference_mode()
def test_layer_norm_fwd_npu_correctness(
    shape,
    group_size,
    has_bias,
    has_gate,
    norm_before_gate,
    is_rms_norm,
    dtype,
    use_out,
):
    torch.manual_seed(42)
    x = (torch.randn(shape, dtype=torch.float32) * 0.5).to(dtype=dtype, device=DEVICE)
    weight = (torch.randn(shape[-1], dtype=torch.float32) * 0.2 + 1.0).to(dtype=dtype, device=DEVICE)
    bias = (torch.randn(shape[-1], dtype=torch.float32) * 0.1).to(dtype=dtype, device=DEVICE) if has_bias else None
    z = (torch.randn(shape, dtype=torch.float32) * 0.5).to(dtype=dtype, device=DEVICE) if has_gate else None
    out = torch.empty_like(x) if use_out else None
    eps = 1e-5

    actual, actual_mean, actual_rstd = layer_norm_fwd_npu(
        x,
        weight,
        bias,
        eps,
        z=z,
        out=out,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )
    expected, expected_mean, expected_rstd = layer_norm_gated_ref(
        x,
        weight,
        bias,
        eps,
        z,
        group_size,
        norm_before_gate,
        is_rms_norm,
    )

    if out is not None:
        assert actual.data_ptr() == out.data_ptr()
    assert actual.shape == x.shape
    assert actual.dtype == dtype
    rtol, atol = TOLERANCES[dtype]
    torch.testing.assert_close(actual.float().cpu(), expected.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_rstd.cpu(), expected_rstd, rtol=rtol, atol=atol)
    if is_rms_norm:
        assert actual_mean is None
    else:
        assert actual_mean is not None
        assert expected_mean is not None
        torch.testing.assert_close(actual_mean.cpu(), expected_mean, rtol=rtol, atol=atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend NPU",
)
@torch.inference_mode()
def test_layer_norm_fwd_npu_rejects_invalid_group_size():
    x = torch.empty((2, 10), dtype=torch.float16, device=DEVICE)
    weight = torch.ones(10, dtype=torch.float16, device=DEVICE)

    with pytest.raises(AssertionError):
        layer_norm_fwd_npu(x, weight, None, 1e-5, group_size=6)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("num_tokens", [0, 1, 16, 128, 2048])
@pytest.mark.parametrize("num_heads", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_layer_norm_fwd_npu_strided_3d_z(num_tokens: int, num_heads: int, dtype: torch.dtype):
    head_dim = 128
    torch.manual_seed(17)
    x = (torch.randn((num_tokens, num_heads, head_dim), dtype=torch.float32) * 0.5).to(dtype=dtype, device=DEVICE)
    weight = (torch.randn(head_dim, dtype=torch.float32) * 0.2 + 1.0).to(dtype=dtype, device=DEVICE)
    qkvz = (torch.randn((num_tokens, 3 * num_heads * head_dim), dtype=torch.float32) * 0.5).to(
        dtype=dtype, device=DEVICE
    )
    _, z = qkvz.split([2 * num_heads * head_dim, num_heads * head_dim], dim=-1)
    z_3d = z.reshape(num_tokens, num_heads, head_dim)

    actual, actual_mean, actual_rstd = layer_norm_fwd_npu(
        x.reshape(-1, head_dim),
        weight,
        None,
        1e-6,
        z=z_3d,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="swish",
    )
    assert actual_mean is None
    assert actual.shape == (num_tokens * num_heads, head_dim)
    assert actual_rstd.dtype == torch.float32
    if num_tokens > 0:
        expected, _, expected_rstd = layer_norm_gated_ref(
            x.reshape(-1, head_dim),
            weight,
            None,
            1e-6,
            z_3d.reshape(-1, head_dim),
            None,
            True,
            True,
        )
        rtol, atol = TOLERANCES[dtype]
        rstd_rtol, rstd_atol = FP32_STAT_TOLERANCE
        torch.testing.assert_close(actual.float().cpu(), expected.float(), rtol=rtol, atol=atol)
        torch.testing.assert_close(actual_rstd.cpu(), expected_rstd, rtol=rstd_rtol, atol=rstd_atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
def test_layer_norm_fwd_npu_strided_3d_z_graph_replay():
    num_tokens, num_heads, head_dim = 16, 32, 128
    torch.manual_seed(23)
    x_buf = torch.randn((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device=DEVICE) * 0.2 + 1.0
    qkvz_buf = torch.randn((num_tokens, 3 * num_heads * head_dim), dtype=torch.bfloat16, device=DEVICE)
    _, z_view = qkvz_buf.split([2 * num_heads * head_dim, num_heads * head_dim], dim=-1)
    z_3d = z_view.reshape(num_tokens, num_heads, head_dim)
    out_buf = torch.empty((num_tokens * num_heads, head_dim), dtype=torch.bfloat16, device=DEVICE)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        layer_norm_fwd_npu(
            x_buf.reshape(-1, head_dim),
            weight,
            None,
            1e-6,
            z=z_3d,
            out=out_buf,
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="swish",
        )

    x_buf.copy_(torch.randn_like(x_buf))
    qkvz_buf.copy_(torch.randn_like(qkvz_buf))
    g.replay()
    torch.npu.synchronize()

    expected, _, _ = layer_norm_gated_ref(
        x_buf.reshape(-1, head_dim),
        weight,
        None,
        1e-6,
        z_3d.reshape(-1, head_dim),
        None,
        True,
        True,
    )
    rtol, atol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(out_buf.float().cpu(), expected.float(), rtol=rtol, atol=atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("layout", ["transposed_htd", "padded_head"])
@pytest.mark.parametrize("group_size", [None, 64])
@torch.inference_mode()
def test_layer_norm_fwd_npu_strided_3d_z_non_dense_head_stride(layout: str, group_size: int | None):
    num_tokens, num_heads, head_dim = 16, 32, 128
    torch.manual_seed(29)
    x = (torch.randn((num_tokens, num_heads, head_dim), dtype=torch.float32) * 0.5).to(
        dtype=torch.bfloat16, device=DEVICE
    )
    weight = (torch.randn(head_dim, dtype=torch.float32) * 0.2 + 1.0).to(dtype=torch.bfloat16, device=DEVICE)
    if layout == "transposed_htd":
        z_3d = torch.randn((num_heads, num_tokens, head_dim), dtype=torch.bfloat16, device=DEVICE).transpose(0, 1)
    else:
        z_3d = torch.randn((num_tokens, num_heads, head_dim * 2), dtype=torch.bfloat16, device=DEVICE)[:, :, :head_dim]
    assert z_3d.stride(1) != head_dim and z_3d.stride(-1) == 1

    actual, _, actual_rstd = layer_norm_fwd_npu(
        x.reshape(-1, head_dim),
        weight,
        None,
        1e-6,
        z=z_3d,
        group_size=group_size,
        norm_before_gate=True,
        is_rms_norm=True,
        activation="swish",
    )
    expected, _, expected_rstd = layer_norm_gated_ref(
        x.reshape(-1, head_dim),
        weight,
        None,
        1e-6,
        z_3d.reshape(-1, head_dim),
        group_size,
        True,
        True,
    )
    assert actual_rstd.dtype == torch.float32
    rtol, atol = TOLERANCES[torch.bfloat16]
    rstd_rtol, rstd_atol = FP32_STAT_TOLERANCE
    torch.testing.assert_close(actual.float().cpu(), expected.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_rstd.cpu(), expected_rstd, rtol=rstd_rtol, atol=rstd_atol)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
def test_ascend_rms_norm_gated_preserves_strided_3d_z(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config

    import vllm_ascend.ops.layernorm as layernorm_mod

    num_tokens, num_heads, head_dim = 16, 32, 128
    torch.manual_seed(31)
    with set_current_vllm_config(VllmConfig()):
        norm = layernorm_mod.AscendRMSNormGated(
            head_dim, eps=1e-6, norm_before_gate=True, device=DEVICE, dtype=torch.bfloat16
        )
    x = torch.randn((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=DEVICE) * 0.5
    qkvz = torch.randn((num_tokens, 3 * num_heads * head_dim), dtype=torch.bfloat16, device=DEVICE) * 0.5
    _, z_split = qkvz.split([2 * num_heads * head_dim, num_heads * head_dim], dim=-1)
    z_split_3d = z_split.reshape(num_tokens, num_heads, head_dim)
    z_trans_3d = torch.randn((num_heads, num_tokens, head_dim), dtype=torch.bfloat16, device=DEVICE).transpose(0, 1)

    orig_fwd = layernorm_mod.layer_norm_fwd_npu
    captured = []

    def spy_fwd(*args, **kwargs):
        z_arg = kwargs.get("z")
        captured.append((z_arg.data_ptr(), z_arg.shape, z_arg.stride(), z_arg.is_contiguous()))
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(layernorm_mod, "layer_norm_fwd_npu", spy_fwd)

    # 1. Split qkvz view reaches layer_norm_fwd_npu with identical storage & strides (even with out=None)
    out_split = norm.forward_oot(x, z_split_3d)
    assert captured[-1] == (z_split_3d.data_ptr(), z_split_3d.shape, z_split_3d.stride(), False)
    ref_split, _, _ = layer_norm_gated_ref(
        x.reshape(-1, head_dim), norm.weight.data, None, 1e-6, z_split_3d.reshape(-1, head_dim), None, True, True
    )
    rtol, atol = TOLERANCES[torch.bfloat16]
    torch.testing.assert_close(out_split.reshape(-1, head_dim).float().cpu(), ref_split.float(), rtol=rtol, atol=atol)

    # 2. Non-dense head-stride 3-D transposed view also passes zero-copy
    out_trans = norm.forward_oot(x, z_trans_3d)
    assert captured[-1] == (z_trans_3d.data_ptr(), z_trans_3d.shape, z_trans_3d.stride(), False)
    ref_trans, _, _ = layer_norm_gated_ref(
        x.reshape(-1, head_dim), norm.weight.data, None, 1e-6, z_trans_3d.reshape(-1, head_dim), None, True, True
    )
    torch.testing.assert_close(out_trans.reshape(-1, head_dim).float().cpu(), ref_trans.float(), rtol=rtol, atol=atol)

    # 3. Non-unit last-dim stride falls back safely to contiguous 2-D
    z_bad_last = torch.randn((num_tokens, head_dim, num_heads), dtype=torch.bfloat16, device=DEVICE).transpose(1, 2)
    assert z_bad_last.stride(-1) != 1
    _ = norm.forward_oot(x, z_bad_last)
    assert captured[-1][1] == (num_tokens * num_heads, head_dim) and captured[-1][3] is True


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_layer_norm_fwd_npu_cold_process_standalone():
    code = (
        "import torch, torch_npu; "
        "from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu; "
        "x = torch.randn(8, 128, device='npu', dtype=torch.bfloat16); "
        "w = torch.ones(128, device='npu', dtype=torch.bfloat16); "
        "y, m, r = layer_norm_fwd_npu(x, w, None, 1e-6, is_rms_norm=True); "
        "torch.npu.synchronize(); "
        "assert y.shape == (8, 128) and m is None and r.shape == (8,)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, f"Cold-process call failed:\n{result.stderr}"
