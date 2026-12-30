import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_3d_npu, layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"
TOLERANCES = {
    torch.float16: (2e-3, 2e-2),
    torch.bfloat16: (2e-2, 5e-2),
    torch.float32: (1e-4, 1e-4),
}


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


def _reference_3d(x, weight, eps, z, norm_before_gate, activation):
    xf = x.float()
    zf = z.float() if z is not None else None
    if zf is not None and not norm_before_gate:
        xf = xf * (zf * torch.sigmoid(zf) if activation in ("swish", "silu") else torch.sigmoid(zf))
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps) * weight.float()
    if zf is not None and norm_before_gate:
        y = y * (zf * torch.sigmoid(zf) if activation in ("swish", "silu") else torch.sigmoid(zf))
    return y.to(x.dtype)


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="Requires NPU")
@pytest.mark.parametrize(
    ("shape", "z_packed_width", "activation", "norm_before_gate", "use_out"),
    [
        ((4, 48, 128), 128, "swish", False, False),
        ((3, 48, 128), 256, "sigmoid", False, True),
        ((2, 4, 96), 96, "swish", True, False),
        # Padded row larger than UB, and a head grid beyond the device limit.
        ((2, 3, 16384), 16400, "silu", True, True),
        ((1, 65536, 7), None, "swish", False, True),
    ],
)
def test_layer_norm_fwd_3d_npu_accuracy(shape, z_packed_width, activation, norm_before_gate, use_out):
    torch.manual_seed(0)
    T, H, D = shape
    x = torch.randn(T, H, D, device="npu", dtype=torch.bfloat16)
    weight = (torch.randn(D, device="npu", dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)
    z = None
    if z_packed_width is not None:
        z_packed = torch.randn(T, H, z_packed_width, device="npu", dtype=torch.bfloat16)
        z = z_packed[..., :D]
    out = torch.empty_like(x) if use_out else None

    expected = _reference_3d(
        x.cpu(), weight.cpu(), 1e-6, z.cpu() if z is not None else None, norm_before_gate, activation
    )
    actual = layer_norm_fwd_3d_npu(
        x, weight, 1e-6, z=z, out=out, norm_before_gate=norm_before_gate, activation=activation
    )
    if use_out:
        assert actual is out
    assert actual.shape == x.shape
    assert actual.dtype == torch.bfloat16
    # Require every element to pass the BF16 bound (stricter than the
    # quality bar's 99% tolerance criterion, while keeping max error <= 1).
    observed = actual.cpu().float()
    torch.testing.assert_close(observed, expected.float(), rtol=2**-6, atol=2**-6)
    assert (observed - expected.float()).abs().max() <= 1.0


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="Requires NPU")
def test_strided_gate_aclgraph_replay_updates_only_active_rows():
    torch.npu.set_device(0)
    x = torch.randn(4, 48, 128, device="npu", dtype=torch.bfloat16)
    gate = torch.randn(4, 96, 128, device=x.device, dtype=x.dtype)[:, :48]
    weight = torch.ones(128, device=x.device, dtype=x.dtype)
    output = torch.full((8, 48, 128), -7, device=x.device, dtype=x.dtype)
    prefix, address = output[:4], output[:4].data_ptr()
    main, stream, graph = torch.npu.current_stream(), torch.npu.Stream(), torch.npu.NPUGraph()
    with torch.npu.stream(stream):
        stream.wait_stream(main)
        assert layer_norm_fwd_3d_npu(x, weight, 1e-6, z=gate, out=prefix) is prefix
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            layer_norm_fwd_3d_npu(x, weight, 1e-6, z=gate, out=prefix)
        for step in (0.25, -0.75):
            x.add_(step)
            gate.mul_(-1)
            graph.replay()
            actual = output.cpu()
            expected = _reference_3d(x.cpu(), weight.cpu(), 1e-6, gate.cpu(), True, "swish")
            torch.testing.assert_close(actual[:4].float(), expected.float(), rtol=2**-6, atol=2**-6)
            assert (actual[:4].float() - expected.float()).abs().max() <= 1 and (actual[4:] == -7).all()
            assert prefix.data_ptr() == address
