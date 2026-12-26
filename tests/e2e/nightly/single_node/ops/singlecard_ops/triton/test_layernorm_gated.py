import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton import layernorm_gated
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, init_device_properties_triton

TOLERANCES = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


def assert_reference_accuracy(actual, expected):
    """Apply both contribution-guide bounds using the output tensor's dtype."""
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    rtol, atol, max_error = TOLERANCES[actual.dtype]
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    assert torch.isfinite(actual).all(), "Non-finite actual output"
    assert torch.isfinite(expected).all(), "Non-finite reference output"
    error = (actual - expected).abs()
    within_tolerance = error <= atol + rtol * expected.abs()
    assert within_tolerance.sum().item() >= 0.99 * error.numel()
    assert error.max().item() <= max_error


def test_reference_accuracy_bounds():
    for dtype, (_, atol, max_error) in TOLERANCES.items():
        expected = torch.zeros(100, dtype=dtype)
        actual = expected.clone()
        actual[-1] = 2 * atol
        assert_reference_accuracy(actual, expected)  # Exactly 99% within tolerance.
        actual[-2] = 2 * atol
        with pytest.raises(AssertionError):
            assert_reference_accuracy(actual, expected)
        actual[-2] = 0
        actual[-1] = 2 * max_error
        with pytest.raises(AssertionError):
            assert_reference_accuracy(actual, expected)
        for value in (float("nan"), float("inf")):
            actual[-1] = value
            with pytest.raises(AssertionError):
                assert_reference_accuracy(actual, expected)
            with pytest.raises(AssertionError):
                assert_reference_accuracy(expected, actual)

    # The same error passes for fp16 output but fails for fp32 statistics.
    assert_reference_accuracy(torch.tensor([0.001], dtype=torch.float16), torch.zeros(1, dtype=torch.float16))
    with pytest.raises(AssertionError):
        assert_reference_accuracy(torch.tensor([0.001], dtype=torch.float32), torch.zeros(1, dtype=torch.float32))


DEVICE = "npu"
A2_A3_ONLY = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)


@pytest.mark.parametrize("tokens,heads,qkv_width", [(3, 24, 5120), (17, 24, 5120), (128, 32, 8192), (320, 32, 8192)])
@pytest.mark.parametrize("norm_before_gate", [False, True])
@torch.inference_mode()
def test_packed_qkvz_gate_strides(tokens, heads, qkv_width, norm_before_gate):
    """Read the GDN Z view without materializing its padded token rows."""
    dim = 128
    packed = torch.randn(tokens, qkv_width + heads * dim, device=DEVICE, dtype=torch.bfloat16)
    z = packed[:, qkv_width:].view(tokens, heads, dim)
    x = torch.randn(tokens * heads, dim, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.randn(dim, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    result, mean, rstd = layer_norm_fwd_npu(
        x,
        weight,
        None,
        1e-6,
        z=z,
        out=out,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
    )
    reference, reference_mean, reference_rstd = layer_norm_gated_ref(
        x,
        weight,
        None,
        1e-6,
        z.reshape_as(x),
        None,
        norm_before_gate,
        True,
    )
    assert_reference_accuracy(result, reference)
    assert_reference_accuracy(rstd, reference_rstd)
    assert mean is reference_mean is None
    assert result.data_ptr() == out.data_ptr()


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Requires Ascend NPU")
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
    activation: str = "swish",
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

    gate = None
    if z_grouped is not None:
        gate = torch.sigmoid(z_grouped) if activation == "sigmoid" else F.silu(z_grouped)
    if gate is not None and not norm_before_gate:
        x_grouped = x_grouped * gate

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
    if gate is not None and norm_before_gate:
        output = output * gate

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
        "activation",
    ),
    [
        pytest.param((1, 128), None, True, False, True, False, torch.float32, False, "swish", id="layer-norm-bias"),
        pytest.param(
            (67, 192), 96, False, True, True, True, torch.float16, True, "swish", id="swish-group-rms-post-gate"
        ),
        pytest.param(
            (5, 256), 128, True, True, False, True, torch.bfloat16, False, "swish", id="swish-group-rms-pre-gate"
        ),
        pytest.param(
            (7, 180), 60, True, True, False, False, torch.float16, False, "swish", id="swish-group-layer-norm-pre-gate"
        ),
        pytest.param(
            (7, 180),
            60,
            True,
            True,
            False,
            False,
            torch.float16,
            False,
            "sigmoid",
            id="sigmoid-group-layer-norm-pre-gate",
        ),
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
    activation,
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
        activation=activation,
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
        activation,
    )

    if out is not None:
        assert actual.data_ptr() == out.data_ptr()
    assert actual.shape == x.shape
    assert actual.dtype == dtype
    assert_reference_accuracy(actual, expected)
    assert_reference_accuracy(actual_rstd, expected_rstd)
    if is_rms_norm:
        assert actual_mean is None
    else:
        assert actual_mean is not None
        assert expected_mean is not None
        assert_reference_accuracy(actual_mean, expected_mean)


def test_persistent_rms_post(monkeypatch):
    case = dict(rows=20449, width=128, kernel="_layer_norm_fwd_persistent_hoist_kernel_npu")
    _check_numerics(case, monkeypatch)


@A2_A3_ONLY
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(rows=288, width=128, post=False), id="rms-pre-m288-regression"),
        pytest.param(
            dict(
                rows=60,
                width=192,
                dtype=torch.float16,
                weight_dtype=torch.float32,
                bias_dtype=torch.float16,
                rms=False,
                post=False,
                padding=(16, 32, 48),
                caller_out=True,
            ),
            id="ln-column-tail-fp16-mixed-weight",
        ),
        pytest.param(
            dict(
                rows=60, width=192, groups=2, bias_dtype=torch.float32, rms=False, padding=(16, 32, 48), caller_out=True
            ),
            id="grouped-ln-mixed-bias",
        ),
        pytest.param(
            dict(rows=65, width=512, weight_dtype=torch.float32, padding=(16, 32, 48), caller_out=True),
            id="base-bf16-strided-output",
        ),
        pytest.param(
            dict(rows=2048, width=512, dtype=torch.float32, bias_dtype=torch.float32, rms=False, post=False),
            id="hoist-fp32-ln-pre",
        ),
        pytest.param(dict(rows=1024, width=513), id="hoist-bn1024-column-tail"),
        pytest.param(
            dict(
                rows=5,
                width=1024,
                dtype=torch.float16,
                weight_dtype=torch.float32,
                post=False,
                kernel="_layer_norm_fwd_1pass_kernel_npu",
            ),
            id="base-fp16-pre-wide",
        ),
        pytest.param(
            dict(rows=512, width=1025, dtype=torch.float16, bias_dtype=torch.float32, rms=False, post=False),
            id="hoist-ln-bn2048-column-tail",
        ),
        pytest.param(dict(rows=3, width=2048, dtype=torch.float32, has_gate=False), id="base-fp32-ungated"),
        pytest.param(dict(rows=5, width=2049), id="base-bn4096-small-row-tile"),
        pytest.param(dict(rows=65, width=4097), id="base-bn8192-gated-tail"),
        pytest.param(
            dict(rows=256, width=8192, dtype=torch.float32, has_gate=False, rms=False), id="hoist-bn8192-ungated-ln"
        ),
        pytest.param(
            dict(rows=256, width=8192, has_gate=False, weight_dtype=torch.float32), id="hoist-bn8192-ungated-mixed-rms"
        ),
        pytest.param(dict(rows=20449, width=512), id="persistent-wide-rms"),
    ],
)
def test_layer_norm_fwd_npu_numerics(case, monkeypatch):
    _check_numerics(case, monkeypatch)


@torch.inference_mode()
def _check_numerics(case, monkeypatch):
    """Representative device numerics/storage and two kernel-execution checks; no tile assertions."""
    if get_ub_size_bytes() < 192 * 1024:
        pytest.skip("Adaptive numerical cases require at least 192 KiB UB")
    reached = []
    if "kernel" in case:
        kernel = getattr(layernorm_gated, case["kernel"])
        original_run = kernel.run

        def observe_run(*args, **kwargs):
            reached.append(True)
            return original_run(*args, **kwargs)

        monkeypatch.setattr(kernel, "run", observe_run)
    rows, width = case["rows"], case["width"]
    groups = case.get("groups", 1)
    columns = groups * width
    dtype = case.get("dtype", torch.bfloat16)
    w_dtype, b_dtype = case.get("weight_dtype", dtype), case.get("bias_dtype")
    post, rms = case.get("post", True), case.get("rms", True)
    has_gate, caller_out = case.get("has_gate", True), case.get("caller_out", False)
    padding = case.get("padding", (0, 0, 0))
    generator = torch.Generator(device="cpu").manual_seed(32744904)
    x_storage = (torch.randn((rows, columns + padding[0]), generator=generator) * 0.5).to(dtype=dtype, device=DEVICE)
    z_storage = (
        (torch.randn((rows, columns + padding[1]), generator=generator) * 0.5).to(dtype=dtype, device=DEVICE)
        if has_gate
        else None
    )
    x, z = x_storage[:, :columns], z_storage[:, :columns] if has_gate else None
    # Keep independent parameter precision in storage and the FP32 reference.
    weight = (torch.randn(columns, generator=generator) * 0.2 + 1).to(dtype=w_dtype, device=DEVICE)
    bias = (torch.randn(columns, generator=generator) * 0.1).to(dtype=b_dtype, device=DEVICE) if b_dtype else None
    out_storage = torch.full((rows, columns + padding[2]), 123, dtype=dtype, device=DEVICE) if caller_out else None
    out = out_storage[:, :columns] if caller_out else None
    saved = [value.clone() if value is not None else None for value in (x_storage, z_storage, weight, bias)]
    actual, mean, rstd = layer_norm_fwd_npu(
        x,
        weight,
        bias,
        1e-6,
        z=z,
        out=out,
        group_size=width,
        norm_before_gate=post,
        is_rms_norm=rms,
    )
    expected, expected_mean, expected_rstd = layer_norm_gated_ref(
        x,
        weight,
        bias,
        1e-6,
        z,
        width,
        post,
        rms,
    )
    if "kernel" in case:
        assert reached, f"Expected representative kernel {case['kernel']} to execute"
    assert_reference_accuracy(actual, expected)
    assert_reference_accuracy(rstd, expected_rstd)
    if rms:
        assert mean is expected_mean is None
    else:
        assert_reference_accuracy(mean, expected_mean)
    for value, before in zip((x_storage, z_storage, weight, bias), saved):
        if value is not None:
            assert torch.equal(value, before)
    if caller_out:
        assert actual.data_ptr() == out.data_ptr()
        assert torch.all(out_storage[:, columns:] == 123)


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
