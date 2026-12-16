import pytest
import torch
import torch.nn.functional as F

import vllm_ascend.ops.triton.layernorm_gated as layernorm_gated
from tests.accuracy_utils import assert_reference_accuracy
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num, init_device_properties_triton

DEVICE = "npu"
A2_A3_ONLY = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)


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
            (67, 192), 96, False, True, True, True, torch.float16, True, "sigmoid", id="sigmoid-group-rms-post-gate"
        ),
        pytest.param(
            (5, 256), 128, True, True, False, True, torch.bfloat16, False, "swish", id="swish-group-rms-pre-gate"
        ),
        pytest.param(
            (5, 256), 128, True, True, False, True, torch.bfloat16, False, "sigmoid", id="sigmoid-group-rms-pre-gate"
        ),
        pytest.param(
            (65, 192),
            None,
            True,
            True,
            True,
            True,
            torch.float32,
            False,
            "swish",
            marks=A2_A3_ONLY,
            id="swish-single-group-base16",
        ),
        pytest.param(
            (65, 192),
            None,
            True,
            True,
            True,
            True,
            torch.float32,
            False,
            "sigmoid",
            marks=A2_A3_ONLY,
            id="sigmoid-single-group-base16",
        ),
        pytest.param(
            (65, 512),
            None,
            False,
            True,
            False,
            True,
            torch.float16,
            False,
            "swish",
            marks=A2_A3_ONLY,
            id="swish-base16-width-limit",
        ),
        pytest.param(
            (65, 512),
            None,
            False,
            True,
            False,
            True,
            torch.float16,
            False,
            "sigmoid",
            marks=A2_A3_ONLY,
            id="sigmoid-base16-width-limit",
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


class _KernelLaunchRecorder:
    def __init__(self, kernel):
        self.kernel = kernel
        self.grids = []
        self.launch_kwargs = []
        self.launch_args = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        launch = self.kernel[grid]

        def record_launch(*args, **kwargs):
            self.launch_kwargs.append(kwargs)
            self.launch_args.append(args)
            return launch(*args, **kwargs)

        return record_launch


@A2_A3_ONLY
@pytest.mark.parametrize(
    ("rows_kind", "dtype", "is_rms_norm", "has_bias", "has_gate", "norm_before_gate"),
    [
        pytest.param(
            "before",
            torch.bfloat16,
            True,
            False,
            True,
            True,
            id="before-quarter-wave-rmsnorm-post-gate",
        ),
        pytest.param(
            "at",
            torch.float16,
            False,
            True,
            True,
            False,
            id="quarter-wave-boundary-layernorm-pre-gate-fp16",
        ),
        pytest.param(
            "above",
            torch.bfloat16,
            True,
            False,
            True,
            True,
            id="above-quarter-wave-rmsnorm-post-gate",
        ),
        pytest.param(
            "model",
            torch.float32,
            True,
            False,
            True,
            True,
            id="gdn-flattened-m20449-n128-fp32",
        ),
        pytest.param(
            "large",
            torch.bfloat16,
            True,
            False,
            True,
            True,
            id="hoist-rmsnorm-post-gate-large-m",
        ),
    ],
)
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
@torch.inference_mode()
def test_layer_norm_fwd_npu_hoist_routes(
    rows_kind,
    dtype,
    is_rms_norm,
    has_bias,
    has_gate,
    norm_before_gate,
    activation,
    monkeypatch,
):
    vector_cores = get_vectorcore_num()
    threshold = (vector_cores + 3) // 4 * 32 - 31
    rows = {
        "before": max(1, threshold - 1),
        "at": threshold,
        "above": threshold + 1,
        "large": 65536,
        "model": 20449,
    }[rows_kind]
    shape = (rows, 128)

    qualified = get_ub_size_bytes() >= 192 * 1024
    uses_hoist = qualified and 4 * ((rows + 31) // 32) >= vector_cores
    kernel_name = "_layer_norm_fwd_persistent_hoist_kernel_npu" if uses_hoist else "_layer_norm_fwd_1pass_kernel_npu"
    original_kernel = getattr(layernorm_gated, kernel_name)
    recorder = _KernelLaunchRecorder(original_kernel)
    monkeypatch.setattr(layernorm_gated, kernel_name, recorder)

    generator = torch.Generator(device="cpu").manual_seed(0x1F3A5C8)
    x = torch.randn(shape, generator=generator, dtype=dtype).to(DEVICE)
    weight = torch.randn((128,), generator=generator, dtype=dtype).to(DEVICE)
    bias = torch.randn((128,), generator=generator, dtype=dtype).to(DEVICE) if has_bias else None
    z = torch.randn(shape, generator=generator, dtype=dtype).to(DEVICE) if has_gate else None
    eps = 1e-6

    actual, actual_mean, actual_rstd = layer_norm_fwd_npu(
        x,
        weight,
        bias,
        eps,
        z=z,
        group_size=128,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
        activation=activation,
    )
    expected, expected_mean, expected_rstd = layer_norm_gated_ref(
        x, weight, bias, eps, z, 128, norm_before_gate, is_rms_norm, activation
    )

    assert recorder.launch_kwargs[-1]["ACTIVATION"] == (1 if activation == "sigmoid" else 0)
    if not uses_hoist:
        base_bm = 16 if qualified else 64
        assert recorder.grids == [((rows + base_bm - 1) // base_bm, 1)]
        assert recorder.launch_kwargs[-1]["BLOCK_M"] == base_bm
        assert recorder.launch_kwargs[-1]["BLOCK_N"] == 128
    else:
        assert recorder.grids == [(min(vector_cores, (rows + 31) // 32),)]
        assert recorder.launch_kwargs[-1]["BLOCK_M"] == 32
        assert recorder.launch_kwargs[-1]["BLOCK_N"] == 128
    assert_reference_accuracy(actual, expected)
    assert_reference_accuracy(actual_rstd, expected_rstd)
    if is_rms_norm:
        assert actual_mean is None
        assert expected_mean is None
    else:
        assert_reference_accuracy(actual_mean, expected_mean)


@A2_A3_ONLY
@pytest.mark.parametrize(
    ("rows", "width", "dtype", "post_gate", "base_bm", "hoist_bm"),
    [
        (639, 1, torch.bfloat16, True, 16, 32),
        (639, 64, torch.bfloat16, True, 16, 32),
        (288, 127, torch.bfloat16, True, 16, 32),
        (289, 127, torch.bfloat16, True, 16, 32),
        (144, 192, torch.bfloat16, True, 16, 16),
        (145, 192, torch.bfloat16, True, 16, 16),
        (145, 256, torch.bfloat16, True, 16, 16),
        (72, 512, torch.bfloat16, True, 16, 8),
        (73, 512, torch.bfloat16, True, 16, 8),
        (36, 513, torch.bfloat16, True, 8, 4),
        (37, 513, torch.bfloat16, True, 8, 4),
        (65, 1024, torch.float16, False, 8, 4),
        (18, 1025, torch.bfloat16, True, 4, 2),
        (19, 1025, torch.bfloat16, True, 4, 2),
        (9, 2049, torch.bfloat16, True, 2, 1),
        (10, 2049, torch.bfloat16, True, 2, 1),
        (65, 4097, torch.bfloat16, True, 1, None),
        (20441, 512, torch.bfloat16, True, 16, 8),
        (20441, 1024, torch.bfloat16, True, 8, 4),
    ],
)
@torch.inference_mode()
def test_layer_norm_fwd_npu_adaptive_wide_routes(rows, width, dtype, post_gate, base_bm, hoist_bm, monkeypatch):
    vector_cores = get_vectorcore_num()
    if get_ub_size_bytes() < 192 * 1024:
        pytest.skip("Wide adaptive routes require at least 192 KiB UB")
    hoist = hoist_bm is not None and 4 * ((rows + hoist_bm - 1) // hoist_bm) >= vector_cores
    block_m = hoist_bm if hoist else base_bm

    base = _KernelLaunchRecorder(layernorm_gated._layer_norm_fwd_1pass_kernel_npu)
    persistent = _KernelLaunchRecorder(layernorm_gated._layer_norm_fwd_persistent_hoist_kernel_npu)
    monkeypatch.setattr(layernorm_gated, "_layer_norm_fwd_1pass_kernel_npu", base)
    monkeypatch.setattr(layernorm_gated, "_layer_norm_fwd_persistent_hoist_kernel_npu", persistent)

    generator = torch.Generator(device="cpu").manual_seed(0x1F3A5C8)
    x = torch.randn((rows, width), generator=generator, dtype=dtype).to(DEVICE)
    z = torch.randn((rows, width), generator=generator, dtype=dtype).to(DEVICE)
    weight = torch.randn((width,), generator=generator, dtype=dtype).to(DEVICE)
    eps = 1e-6
    actual, mean, rstd = layer_norm_fwd_npu(x, weight, None, eps, z=z, norm_before_gate=post_gate, is_rms_norm=True)
    expected, expected_mean, expected_rstd = layer_norm_gated_ref(x, weight, None, eps, z, width, post_gate, True)

    selected, unused = (persistent, base) if hoist else (base, persistent)
    tiles = (rows + block_m - 1) // block_m
    assert selected.grids == ([(min(vector_cores, tiles),)] if hoist else [(tiles, 1)])
    assert not unused.grids
    assert selected.launch_kwargs[0]["BLOCK_M"] == block_m
    assert selected.launch_kwargs[0]["BLOCK_N"] == 1 << (width - 1).bit_length()
    assert mean is expected_mean is None
    assert_reference_accuracy(actual, expected)
    assert_reference_accuracy(rstd, expected_rstd)


@A2_A3_ONLY
@torch.inference_mode()
def test_layer_norm_fwd_npu_strided_hoist_caller_out(monkeypatch):
    vector_cores = get_vectorcore_num()
    if get_ub_size_bytes() < 192 * 1024:
        pytest.skip("Adaptive routes require at least 192 KiB UB")
    generator = torch.Generator(device="cpu").manual_seed(0x1F3A5C8)
    rows, width = max(639, ((vector_cores + 3) // 4 - 1) * 32 + 1), 127
    x_storage = torch.randn((rows, width + 16), generator=generator).to(DEVICE)
    z_storage = torch.randn((rows, width + 32), generator=generator).to(DEVICE)
    x, z = x_storage[:, :width], z_storage[:, :width]
    out_storage = torch.full((rows, width + 48), 123.0, device=DEVICE)
    out = out_storage[:, :width]
    weight = torch.randn(width, generator=generator).to(DEVICE)
    bias = torch.randn(width, generator=generator).to(DEVICE)
    x_before, z_before = x_storage.clone(), z_storage.clone()
    recorder = _KernelLaunchRecorder(layernorm_gated._layer_norm_fwd_persistent_hoist_kernel_npu)
    monkeypatch.setattr(layernorm_gated, "_layer_norm_fwd_persistent_hoist_kernel_npu", recorder)
    actual, mean, rstd = layer_norm_fwd_npu(
        x, weight, bias, 1e-6, z=z, out=out, norm_before_gate=False, activation="sigmoid"
    )
    expected, expected_mean, expected_rstd = layer_norm_gated_ref(
        x, weight, bias, 1e-6, z, None, False, False, "sigmoid"
    )
    assert actual.data_ptr() == out.data_ptr()
    assert recorder.grids == [(min(vector_cores, (rows + 31) // 32),)]
    assert recorder.launch_kwargs[0]["BLOCK_M"] == 32
    assert_reference_accuracy(actual, expected)
    assert_reference_accuracy(mean, expected_mean)
    assert_reference_accuracy(rstd, expected_rstd)
    assert torch.equal(x_storage, x_before) and torch.equal(z_storage, z_before)
    assert torch.all(out_storage[:, width:] == 123.0)


@A2_A3_ONLY
@pytest.mark.parametrize(
    (
        "rows",
        "width",
        "dtype",
        "w_dtype",
        "b_dtype",
        "post",
        "rms",
        "hoist_bm",
        "caller_out",
        "padding",
        "base_bm",
        "has_gate",
        "activation",
    ),
    [
        (128, 128, torch.bfloat16, torch.float32, None, True, True, 32, True, (0, 0, 0), 16, True, "swish"),
        (639, 128, torch.bfloat16, torch.float32, None, True, True, 32, False, (0, 0, 0), 16, True, "swish"),
        (639, 127, torch.bfloat16, torch.float32, None, False, True, 32, False, (0, 0, 0), 16, True, "swish"),
        (639, 127, torch.bfloat16, torch.float32, torch.float32, False, False, 32, False, (0, 0, 0), 16, True, "swish"),
        (65, 192, torch.bfloat16, torch.float32, None, True, True, 16, True, (0, 0, 0), 16, True, "swish"),
        (65, 512, torch.bfloat16, torch.float32, None, False, True, 8, False, (0, 0, 0), 16, True, "swish"),
        (65, 384, torch.bfloat16, torch.float32, torch.float32, True, False, 8, True, (16, 32, 48), 16, True, "swish"),
        (65, 512, torch.bfloat16, torch.bfloat16, torch.float32, False, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (65, 512, torch.bfloat16, torch.float32, torch.bfloat16, False, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (65, 512, torch.float16, torch.float32, None, False, True, 8, False, (0, 0, 0), 16, True, "swish"),
        (65, 512, torch.float16, torch.float32, torch.float32, True, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (2561, 127, torch.float16, torch.float32, None, False, True, 32, False, (0, 0, 0), 16, True, "swish"),
        (2561, 128, torch.float16, torch.float32, None, True, True, 32, False, (0, 0, 0), 16, True, "swish"),
        (2561, 127, torch.float16, torch.float32, torch.float32, False, False, 32, False, (0, 0, 0), 16, True, "swish"),
        (
            2561,
            128,
            torch.float16,
            torch.float32,
            torch.float32,
            True,
            False,
            32,
            True,
            (16, 32, 48),
            16,
            True,
            "swish",
        ),
        (
            2561,
            127,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            False,
            False,
            32,
            False,
            (0, 0, 0),
            16,
            True,
            "swish",
        ),
        (
            2561,
            128,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            True,
            False,
            32,
            False,
            (0, 0, 0),
            16,
            True,
            "swish",
        ),
        (
            2561,
            127,
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            False,
            False,
            32,
            False,
            (0, 0, 0),
            16,
            True,
            "swish",
        ),
        (
            2561,
            128,
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            32,
            False,
            (0, 0, 0),
            16,
            True,
            "swish",
        ),
        (2561, 127, torch.float16, torch.float16, torch.float32, False, False, 32, False, (0, 0, 0), 16, True, "swish"),
        (2561, 128, torch.float16, torch.float16, torch.float32, True, False, 32, False, (0, 0, 0), 16, True, "swish"),
        (2561, 127, torch.float16, torch.float32, torch.float16, False, False, 32, False, (0, 0, 0), 16, True, "swish"),
        (2561, 128, torch.float16, torch.float32, torch.float16, True, False, 32, False, (0, 0, 0), 16, True, "swish"),
        (2561, 192, torch.float16, torch.float32, None, False, True, 16, False, (0, 0, 0), 16, True, "swish"),
        (2561, 384, torch.float16, torch.float32, torch.float32, True, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (73, 384, torch.bfloat16, torch.bfloat16, torch.float32, False, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (
            2561,
            192,
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            16,
            False,
            (0, 0, 0),
            16,
            True,
            "swish",
        ),
        (2561, 384, torch.float16, torch.float16, torch.float32, True, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (145, 192, torch.float16, torch.float32, torch.float16, False, False, 16, False, (0, 0, 0), 16, True, "swish"),
        (
            2561,
            192,
            torch.float32,
            torch.float32,
            torch.float32,
            False,
            False,
            16,
            False,
            (0, 0, 0),
            16,
            True,
            "sigmoid",
        ),
        (
            2561,
            384,
            torch.float32,
            torch.float32,
            torch.float32,
            False,
            False,
            8,
            False,
            (0, 0, 0),
            16,
            True,
            "sigmoid",
        ),
        (
            2561,
            384,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            True,
            False,
            8,
            False,
            (0, 0, 0),
            16,
            False,
            "swish",
        ),
        (2561, 384, torch.float16, torch.float16, None, True, True, 8, False, (0, 0, 0), 16, True, "sigmoid"),
        (2561, 513, torch.float16, torch.float16, None, False, True, 4, False, (0, 0, 0), 8, True, "swish"),
        (2561, 1024, torch.float16, torch.float32, None, False, True, 4, False, (0, 0, 0), 8, True, "swish"),
        (36, 513, torch.bfloat16, torch.float32, None, True, True, 4, True, (0, 0, 0), 8, True, "swish"),
        (19, 1025, torch.bfloat16, torch.float32, None, True, True, 2, True, (16, 32, 48), 4, True, "swish"),
        (10, 2049, torch.bfloat16, torch.float32, None, True, True, 1, True, (16, 32, 48), 2, True, "swish"),
        (65, 4097, torch.bfloat16, torch.float32, None, True, True, None, True, (0, 0, 0), 1, True, "swish"),
        (37, 513, torch.bfloat16, torch.float32, None, True, True, 4, False, (16, 32, 0), 8, True, "swish"),
        (36, 1024, torch.float16, torch.float32, None, False, True, 4, True, (16, 32, 48), 8, True, "swish"),
        (144, 192, torch.float16, torch.float32, torch.float16, False, False, 16, False, (0, 0, 0), 16, True, "swish"),
        (72, 384, torch.bfloat16, torch.bfloat16, torch.float32, False, False, 8, False, (0, 0, 0), 16, True, "swish"),
        (36, 1024, torch.float16, torch.float32, torch.float32, False, False, 4, True, (16, 32, 48), 8, True, "swish"),
        (161, 1024, torch.float16, torch.float32, torch.float32, False, False, 4, True, (16, 32, 48), 8, True, "swish"),
        (18, 1025, torch.float16, torch.float32, torch.float32, True, False, 2, True, (0, 0, 48), 4, True, "swish"),
        (81, 1025, torch.float16, torch.float32, torch.float32, True, False, 2, True, (0, 0, 48), 4, True, "swish"),
        (9, 4096, torch.bfloat16, torch.bfloat16, torch.float32, False, False, 1, False, (0, 0, 0), 1, True, "swish"),
        (41, 4096, torch.bfloat16, torch.bfloat16, torch.float32, False, False, 1, False, (0, 0, 0), 1, True, "swish"),
        (36, 513, torch.bfloat16, torch.bfloat16, torch.float32, True, False, 4, False, (0, 0, 0), 8, True, "swish"),
        (161, 513, torch.bfloat16, torch.bfloat16, torch.float32, True, False, 4, False, (0, 0, 0), 8, True, "swish"),
        (18, 2048, torch.float32, torch.float32, torch.float32, False, False, 2, True, (16, 32, 48), 4, True, "swish"),
        (81, 2048, torch.float32, torch.float32, torch.float32, False, False, 2, True, (16, 32, 48), 4, True, "swish"),
        (9, 2049, torch.float32, torch.float32, torch.float32, True, False, 1, False, (0, 0, 0), 2, True, "swish"),
        (41, 2049, torch.float32, torch.float32, torch.float32, True, False, 1, False, (0, 0, 0), 2, True, "swish"),
        (36, 1024, torch.bfloat16, torch.bfloat16, None, False, True, 4, False, (0, 0, 0), 8, True, "swish"),
        (161, 1024, torch.bfloat16, torch.bfloat16, None, False, True, 4, False, (0, 0, 0), 8, True, "swish"),
        (18, 1025, torch.float16, torch.float16, None, True, True, 2, True, (0, 0, 48), 4, True, "swish"),
        (81, 1025, torch.float16, torch.float16, None, True, True, 2, True, (0, 0, 48), 4, True, "swish"),
        (9, 4096, torch.float32, torch.float32, None, False, True, 1, True, (16, 32, 48), 2, True, "swish"),
        (41, 4096, torch.float32, torch.float32, None, False, True, 1, True, (16, 32, 48), 2, True, "swish"),
        (36, 513, torch.float32, torch.float32, None, True, True, 4, False, (0, 0, 0), 8, True, "swish"),
        (161, 513, torch.float32, torch.float32, None, True, True, 4, False, (0, 0, 0), 8, True, "swish"),
        (18, 2048, torch.bfloat16, torch.float32, torch.bfloat16, True, False, 2, True, (0, 0, 48), 4, False, "swish"),
        (81, 2048, torch.bfloat16, torch.float32, torch.bfloat16, True, False, 2, True, (0, 0, 48), 4, False, "swish"),
        (9, 2049, torch.float16, torch.float32, None, False, True, 1, False, (0, 0, 0), 2, True, "sigmoid"),
        (41, 2049, torch.float16, torch.float32, None, False, True, 1, False, (0, 0, 0), 2, True, "sigmoid"),
        (36, 1024, torch.float32, torch.float32, torch.float32, True, False, 4, True, (16, 32, 48), 8, True, "sigmoid"),
        (
            161,
            1024,
            torch.float32,
            torch.float32,
            torch.float32,
            True,
            False,
            4,
            True,
            (16, 32, 48),
            8,
            True,
            "sigmoid",
        ),
        (36, 1025, torch.float32, torch.float32, None, True, True, 4, True, (0, 0, 48), 4, False, "swish"),
        (161, 1025, torch.float32, torch.float32, None, True, True, 4, True, (0, 0, 48), 4, False, "swish"),
        (65, 4097, torch.float16, torch.float16, None, True, True, None, True, (0, 0, 48), 1, True, "swish"),
        (65, 8192, torch.float32, torch.float32, None, False, True, None, True, (16, 32, 48), 1, True, "swish"),
        (65, 4097, torch.float32, torch.float32, None, True, True, None, False, (0, 0, 0), 1, True, "swish"),
        (
            65,
            8192,
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            True,
            False,
            None,
            True,
            (0, 0, 48),
            1,
            False,
            "swish",
        ),
        (65, 4097, torch.float32, torch.float32, None, True, True, 1, True, (0, 0, 48), 1, False, "swish"),
        (65, 8192, torch.float16, torch.float16, None, True, True, 1, True, (16, 0, 48), 1, False, "swish"),
        (9, 4097, torch.float16, torch.float32, None, True, True, 1, False, (0, 0, 0), 1, False, "swish"),
        (9, 8192, torch.bfloat16, torch.bfloat16, None, True, True, 1, True, (16, 0, 48), 1, False, "swish"),
        (65, 4097, torch.bfloat16, torch.float32, None, True, True, 1, False, (0, 0, 0), 1, False, "swish"),
        (9, 8192, torch.float32, torch.float32, None, True, True, 1, True, (16, 0, 48), 1, False, "swish"),
        (65, 4097, torch.float16, torch.float16, None, True, False, 1, False, (0, 0, 0), 1, False, "swish"),
        (9, 8192, torch.float16, torch.float32, None, True, False, 1, True, (16, 0, 48), 1, False, "swish"),
        (9, 4097, torch.bfloat16, torch.bfloat16, None, True, False, 1, False, (0, 0, 0), 1, False, "swish"),
        (65, 8192, torch.bfloat16, torch.float32, None, True, False, 1, True, (16, 0, 48), 1, False, "swish"),
        (65, 4097, torch.float32, torch.float32, None, True, False, 1, False, (0, 0, 0), 1, False, "swish"),
        (9, 8192, torch.float32, torch.float32, None, True, False, 1, True, (16, 0, 48), 1, False, "swish"),
    ],
)
@pytest.mark.parametrize("seed", [32744904, 32744905])
@torch.inference_mode()
def test_layer_norm_fwd_npu_mixed_parameter_precision(
    rows,
    width,
    dtype,
    w_dtype,
    b_dtype,
    post,
    rms,
    hoist_bm,
    caller_out,
    padding,
    base_bm,
    has_gate,
    activation,
    seed,
    monkeypatch,
):
    vector_cores = get_vectorcore_num()
    if get_ub_size_bytes() < 192 * 1024:
        pytest.skip("Adaptive routes require at least 192 KiB UB")
    hoist = hoist_bm is not None and 4 * ((rows + hoist_bm - 1) // hoist_bm) >= vector_cores
    bm = hoist_bm if hoist else base_bm
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_storage = torch.randn((rows, width + padding[0]), generator=generator, dtype=dtype).to(DEVICE)
    z_storage = (
        torch.randn((rows, width + padding[1]), generator=generator, dtype=dtype).to(DEVICE) if has_gate else None
    )
    x, z = x_storage[:, :width], z_storage[:, :width] if has_gate else None
    # Parameter dtype is deliberately independent; never round FP32 W/B to X.
    weight = torch.randn(width, generator=generator, dtype=w_dtype).to(DEVICE)
    bias = torch.randn(width, generator=generator, dtype=b_dtype).to(DEVICE) if b_dtype is not None else None
    out_storage = torch.full((rows, width + padding[2]), 123.0, dtype=dtype, device=DEVICE) if caller_out else None
    out = out_storage[:, :width] if caller_out else None
    x_before, z_before = x_storage.clone(), z_storage.clone() if has_gate else None
    w_before, b_before = weight.clone(), bias.clone() if bias is not None else None
    base = _KernelLaunchRecorder(layernorm_gated._layer_norm_fwd_1pass_kernel_npu)
    persistent = _KernelLaunchRecorder(layernorm_gated._layer_norm_fwd_persistent_hoist_kernel_npu)
    monkeypatch.setattr(layernorm_gated, "_layer_norm_fwd_1pass_kernel_npu", base)
    monkeypatch.setattr(layernorm_gated, "_layer_norm_fwd_persistent_hoist_kernel_npu", persistent)
    actual, mean, rstd = layer_norm_fwd_npu(
        x, weight, bias, 1e-6, z=z, out=out, norm_before_gate=post, is_rms_norm=rms, activation=activation
    )
    expected, expected_mean, expected_rstd = layer_norm_gated_ref(x, weight, bias, 1e-6, z, None, post, rms, activation)
    selected, unused = (persistent, base) if hoist else (base, persistent)
    assert not unused.grids
    tiles = (rows + bm - 1) // bm
    assert selected.grids == ([(min(vector_cores, tiles),)] if hoist else [(tiles, 1)])
    assert selected.launch_kwargs[0]["BLOCK_M"] == bm
    assert selected.launch_kwargs[0]["BLOCK_N"] == 1 << (width - 1).bit_length()
    assert selected.launch_kwargs[0]["ACTIVATION"] == (1 if activation == "sigmoid" else 0)
    args = selected.launch_args[0]
    assert args[0] is x and args[2] is weight and args[3] is bias and args[4] is z
    assert (x.dtype, actual.dtype) == (dtype, dtype)
    if has_gate:
        assert z.dtype == dtype
    assert weight.dtype == w_dtype
    assert_reference_accuracy(actual, expected)
    assert_reference_accuracy(rstd, expected_rstd)
    if rms:
        assert mean is expected_mean is None
    else:
        assert_reference_accuracy(mean, expected_mean)
    assert torch.equal(x_storage, x_before)
    if has_gate:
        assert torch.equal(z_storage, z_before)
    assert torch.equal(weight, w_before)
    if bias is not None:
        assert bias.dtype == b_dtype and torch.equal(bias, b_before)
    if caller_out:
        assert actual.data_ptr() == out.data_ptr()
        assert torch.all(out_storage[:, width:] == 123.0)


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


@A2_A3_ONLY
@pytest.mark.parametrize("is_rms_norm,norm_before_gate", [(True, False), (True, True), (False, False), (False, True)])
@torch.inference_mode()
def test_grouped_adaptive_base_distinct_parameters(is_rms_norm, norm_before_gate, monkeypatch):
    """Grouped N192 must use BASE16 and preserve distinct group parameters/stats."""
    ub_bytes = get_ub_size_bytes()
    if ub_bytes < 192 * 1024:
        pytest.skip("Requires UB capacity of at least 192 KiB")
    torch.manual_seed(42)
    rows, group_size, groups = 60, 192, 2
    columns = groups * group_size
    padded = not is_rms_norm and norm_before_gate
    x_storage = torch.randn((rows, columns + (16 if padded else 0)), device=DEVICE, dtype=torch.bfloat16)
    z_storage = torch.randn((rows, columns + (32 if padded else 0)), device=DEVICE, dtype=torch.bfloat16)
    x, z = x_storage[:, :columns], z_storage[:, :columns]
    weight = torch.cat([torch.full((group_size,), value) for value in (0.5, 1.5)]).to(DEVICE, torch.bfloat16)
    bias = (
        None
        if is_rms_norm
        else torch.cat([torch.full((group_size,), value) for value in (-0.25, 0.75)]).to(DEVICE, torch.bfloat16)
    )
    originals = [value.clone() for value in (x_storage, z_storage, weight)]
    bias_before = bias.clone() if bias is not None else None
    out_storage = torch.full((rows, columns + 48), 123.0, device=DEVICE, dtype=x.dtype) if padded else None
    out = out_storage[:, :columns] if out_storage is not None else None
    recorder = _KernelLaunchRecorder(layernorm_gated._layer_norm_fwd_1pass_kernel_npu)
    monkeypatch.setattr(layernorm_gated, "_layer_norm_fwd_1pass_kernel_npu", recorder)
    actual = layer_norm_fwd_npu(
        x,
        weight,
        bias,
        1e-6,
        z=z,
        out=out,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )
    expected = layer_norm_gated_ref(x, weight, bias, 1e-6, z, group_size, norm_before_gate, is_rms_norm)
    assert recorder.grids == [(4, 2)]
    assert recorder.launch_kwargs[0]["BLOCK_M"] == 16
    assert recorder.launch_kwargs[0]["BLOCK_N"] == 256
    assert_reference_accuracy(actual[0], expected[0])
    assert_reference_accuracy(actual[2], expected[2])
    assert actual[2].shape == (groups * rows,)
    if is_rms_norm:
        assert actual[1] is None
    else:
        assert_reference_accuracy(actual[1], expected[1])
    for value, original in zip((x_storage, z_storage, weight), originals):
        assert torch.equal(value, original)
    if bias is not None:
        assert torch.equal(bias, bias_before)
    if out_storage is not None:
        assert actual[0].data_ptr() == out.data_ptr()
        assert torch.all(out_storage[:, columns:] == 123.0)
