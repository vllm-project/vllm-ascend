# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device acceptance tests; CPU mocks do not cover these checks.

Pass --dsv41-model-config to use the deployed checkpoint's dimensions.
The default dimensions are an interface example, not real-model evidence.
"""

import json
from pathlib import Path

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.compressor.compressor_triton import compressor_from_projected
from vllm_ascend.ops.triton.indexer_k_fusion import indexer_k_norm_rope_int8_store

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="DeepSeek V4.1 fusion requires A2/A3/A5",
)

ORDINARY_CACHE_ONLY = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Ordinary A2/A3 INT8 fusion; test A5 fallback separately",
)

# (index_head_dim, qk_rope_head_dim, head_dim, rms_norm_eps).
MODEL_DIMENSIONS = (pytest.param((128, 64, 512, 1e-6), id="interface-example"),)


def pytest_generate_tests(metafunc):
    if "dsv41_dimensions" not in metafunc.fixturenames:
        return
    config_path = metafunc.config.getoption("--dsv41-model-config")
    dimensions = MODEL_DIMENSIONS
    if config_path is not None:
        path = Path(config_path)
        try:
            config = json.loads(path.read_text())
            if not isinstance(config, dict):
                raise ValueError("config.json must contain an object")
            text_config = config.get("text_config", config)
            names = ("index_head_dim", "qk_rope_head_dim", "head_dim", "rms_norm_eps")
            values = tuple(text_config[name] for name in names)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise pytest.UsageError(f"Invalid DeepSeek V4.1 model config {path}: {error}") from error
        if any(type(value) is not int or value <= 0 for value in values[:3]):
            raise pytest.UsageError("DeepSeek V4.1 dimensions must be positive integers")
        if not isinstance(values[3], (int, float)) or not 0 < values[3] < float("inf"):
            raise pytest.UsageError("DeepSeek V4.1 rms_norm_eps must be finite and positive")
        dimensions = (pytest.param(values, id="deployed-deepseek-v4.1"),)
    metafunc.parametrize("dsv41_dimensions", dimensions, scope="module")


def _assert_float_accuracy(actual, expected, dtype):
    # Both gates are required by triton_operators.md. FP32 subtraction avoids
    # concealing differences through low-precision error calculation.
    limits = {
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }
    rtol, atol, maximum = limits[dtype]
    actual, expected = actual.float(), expected.float()
    if actual.numel() == 0:
        return
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    error = (actual - expected).abs()
    passed = error <= atol + rtol * expected.abs()
    assert passed.float().mean().item() >= 0.99
    assert error.max().item() <= maximum


def _native_reference(k_pre, weight, eps, cos, sin, bias=None):
    # Import after Triton ops to avoid a circular import; register on the
    # selected device before using the actual model baseline.
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.utils import enable_custom_op

    assert enable_custom_op(), "Native indexer reference requires Ascend custom ops"
    assert hasattr(torch.ops._C_ascend, "inplace_partial_rotary_mul"), "Native partial RoPE is unavailable"
    normalized, _ = torch_npu.npu_rms_norm(k_pre.contiguous(), weight.contiguous(), eps)
    if bias is not None:
        normalized.add_(bias)
    width = normalized.shape[-1]
    rotary_dim = cos.shape[-1]
    key = normalized.clone().view(-1, 1, width)
    DeviceOperator.apply_partial_rotary_inplace(
        key,
        cos.reshape(-1, 1, 1, rotary_dim).contiguous(),
        sin.reshape(-1, 1, 1, rotary_dim).contiguous(),
        start=width - rotary_dim,
        end=width,
    )
    quantized, scale = torch_npu.npu_dynamic_quant(key.squeeze(1), dst_type=torch.int8)
    return quantized, scale.reshape(-1).half()


# Correlated cases avoid a large redundant Cartesian product. Counts cover
# empty/single-row, 16-row boundaries and a larger batch; the layout cases
# exercise the stride contract without inventing a new production shape.
@ORDINARY_CACHE_ONLY
@pytest.mark.parametrize(
    "tokens,layout,slot_dtype,weight_dtype",
    [
        (0, "dense", torch.int32, torch.bfloat16),
        (1, "dense", torch.int32, torch.bfloat16),
        (15, "padded", torch.int64, torch.float32),
        (16, "four_dimensional", torch.int32, torch.bfloat16),
        (17, "padded", torch.int64, torch.bfloat16),
        (257, "dense", torch.int32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("bias_kind", [None, "zero", "bf16", "fp32"])
@torch.no_grad()
def test_indexer_matches_native_chain(tokens, layout, slot_dtype, weight_dtype, bias_kind, dsv41_dimensions):
    torch.manual_seed(1234)
    width, rotary_dim, _, eps = dsv41_dimensions
    device = "npu"
    row_width = width + 16 if layout == "padded" else width
    projection_base = torch.randn(tokens, row_width, dtype=torch.bfloat16, device=device)
    projection = projection_base[:, :width]
    if tokens:
        projection[0].zero_()  # Native zero-scale semantics are part of acceptance.
    weight_base = torch.randn(width * 2, dtype=weight_dtype, device=device)
    weight = weight_base[::2] if layout == "padded" else weight_base[:width]
    bias = None
    if bias_kind is not None:
        bias_dtype = torch.float32 if bias_kind == "fp32" else torch.bfloat16
        bias_base = torch.randn(width * 2, dtype=bias_dtype, device=device)
        bias = bias_base[::2] if layout == "padded" else bias_base[:width]
        if bias_kind == "zero":
            bias.zero_()
    angles = torch.randn(tokens, rotary_dim // 2, device=device)
    cos = angles.cos().repeat_interleave(2, dim=-1)
    sin = angles.sin().repeat_interleave(2, dim=-1)
    page_size = 16
    num_blocks = (tokens + page_size - 1) // page_size + 1
    key_storage = torch.full(
        (num_blocks, page_size + 1, 1, width + 16),
        -91,
        dtype=torch.int8,
        device=device,
    )
    scale_storage = torch.full(
        (num_blocks, page_size + 1, 1, 2),
        -7.0,
        dtype=torch.float16,
        device=device,
    )
    keys = key_storage[:, :page_size, :, :width]
    scales = scale_storage[:, :page_size, :, :1]
    row_ids = torch.arange(tokens, device=device)
    slots = torch.stack((row_ids // page_size, row_ids % page_size), dim=1).to(slot_dtype)
    # Include all four invalid-coordinate classes, not just the negative sentinel.
    if tokens >= 15:
        invalid = torch.tensor(
            [[-1, 0], [0, -1], [num_blocks, 0], [0, page_size]],
            device=device,
            dtype=slot_dtype,
        )
        slots[-4:] = invalid
    readonly = (projection, weight, cos, sin, slots) + ((bias,) if bias is not None else ())
    before_inputs = [t.clone() for t in readonly]
    key_before, scale_before = key_storage.clone(), scale_storage.clone()
    call_cos = cos[:, None, None, :] if layout == "four_dimensional" else cos
    call_sin = sin[:, None, None, :] if layout == "four_dimensional" else sin
    indexer_k_norm_rope_int8_store(projection, weight, eps, call_cos, call_sin, slots, keys, scales, bias=bias)
    torch.npu.synchronize()
    for actual, expected in zip(readonly, before_inputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if tokens == 0:
        torch.testing.assert_close(key_storage, key_before, rtol=0, atol=0)
        torch.testing.assert_close(scale_storage, scale_before, rtol=0, atol=0)
        return
    reference_keys, reference_scales = _native_reference(projection, weight, eps, cos, sin, bias=bias)
    # Host reads are allowed in acceptance tests; never copy this into the wrapper.
    coordinates = slots.cpu().tolist()
    expected_keys, expected_scales = key_before.clone(), scale_before.clone()
    valid_rows = []
    for row, (block, offset) in enumerate(coordinates):
        if 0 <= block < num_blocks and 0 <= offset < page_size:
            valid_rows.append(row)
            expected_keys[block, offset, 0, :width] = reference_keys[row]
            expected_scales[block, offset, 0, 0] = reference_scales[row]
    # Integer quantization output uses an exact gate. If this fails, investigate
    # native rounding/division/RMS reduction instead of widening INT8 tolerance.
    torch.testing.assert_close(key_storage, expected_keys, rtol=0, atol=0)
    written_scales = torch.zeros_like(scale_storage, dtype=torch.bool)
    for row in valid_rows:
        block, offset = coordinates[row]
        written_scales[block, offset, 0, 0] = True
    torch.testing.assert_close(
        scale_storage[~written_scales],
        expected_scales[~written_scales],
        rtol=0,
        atol=0,
    )
    _assert_float_accuracy(
        scale_storage[written_scales],
        expected_scales[written_scales],
        torch.float16,
    )


@ORDINARY_CACHE_ONLY
@pytest.mark.parametrize(
    "magnitude,half_range_peak",
    [(1.0, None), (2**-20, None), (2**10, None), (1.0, 4.21875), (1.0, 4.09375), (1.0, 4.90625)],
)
@torch.no_grad()
def test_indexer_quantization_ties_and_scale_ranges(magnitude, half_range_peak, dsv41_dimensions):
    width, rotary_dim, _, eps = dsv41_dimensions
    if width < 8:
        pytest.skip("Tie vector requires at least eight columns")
    projection = torch.ones(1, width, dtype=torch.bfloat16, device="npu")
    weight = torch.zeros(width, dtype=torch.bfloat16, device="npu")
    if half_range_peak is None:
        tie_values = [127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127]
    else:
        peak = half_range_peak
        tie_values = [peak, peak / 2, -peak / 2, -peak, peak / 4, -peak / 4, 0, 0]
    weight[:8] = torch.tensor(tie_values, dtype=torch.bfloat16, device="npu") * magnitude
    cos = torch.ones(1, rotary_dim, device="npu")
    sin = torch.zeros_like(cos)
    slots = torch.tensor([[0, 0]], dtype=torch.int32, device="npu")
    keys = torch.empty(1, 1, 1, width, dtype=torch.int8, device="npu")
    scales = torch.empty(1, 1, 1, 1, dtype=torch.float16, device="npu")
    indexer_k_norm_rope_int8_store(projection, weight, eps, cos, sin, slots, keys, scales)
    reference_keys, reference_scales = _native_reference(projection, weight, eps, cos, sin)
    torch.testing.assert_close(keys[0, 0, 0], reference_keys[0], rtol=0, atol=0)
    _assert_float_accuracy(scales.flatten(), reference_scales, torch.float16)
    if magnitude == 2**-20:
        # The general FP16 atol dwarfs this representable scale. Zero must
        # fail independently of INT8 equality and the general accuracy gate.
        assert bool((reference_scales > 0).all())
        assert bool((scales > 0).all())
        torch.testing.assert_close(scales.flatten().float(), reference_scales.float(), rtol=2**-9, atol=0)
        actual_dequantized = keys[0, 0, 0].float() * scales[0, 0, 0, 0].float()
        reference_dequantized = reference_keys[0].float() * reference_scales[0].float()
        torch.testing.assert_close(actual_dequantized, reference_dequantized, rtol=2**-9, atol=0)


@ORDINARY_CACHE_ONLY
@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
@torch.no_grad()
def test_indexer_graph_replay_reads_updated_slots(bias_dtype, dsv41_dimensions):
    torch.manual_seed(91)
    width, rotary_dim, _, eps = dsv41_dimensions
    projection = torch.randn(2, width, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(width, dtype=torch.bfloat16, device="npu")
    bias = torch.randn(width, dtype=bias_dtype, device="npu") if bias_dtype is not None else None
    angles = torch.randn(2, rotary_dim // 2, device="npu")
    cos = angles.cos().repeat_interleave(2, dim=-1)
    sin = angles.sin().repeat_interleave(2, dim=-1)
    slots = torch.tensor([[0, 0], [0, 1]], dtype=torch.int32, device="npu")
    # Physical padding is included in the untouched-storage comparison.
    key_storage = torch.full((2, 5, 1, width + 16), -91, dtype=torch.int8, device="npu")
    scale_storage = torch.full((2, 5, 1, 2), -7, dtype=torch.float16, device="npu")
    keys, scales = key_storage[:, :4, :, :width], scale_storage[:, :4, :, :1]
    reference_keys, reference_scales = _native_reference(projection, weight, eps, cos, sin, bias=bias)

    def publish():
        indexer_k_norm_rope_int8_store(projection, weight, eps, cos, sin, slots, keys, scales, bias=bias)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        publish()  # Compile outside capture.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        publish()
    torch.npu.synchronize()
    key_storage.fill_(-91)
    scale_storage.fill_(-7)
    addresses = tuple(t.data_ptr() for t in (projection, slots, keys, scales))

    for coordinates in ([[0, 0], [0, 1]], [[1, 2], [1, 3]], [[-1, 0], [2, 0]]):
        slots.copy_(torch.tensor(coordinates, dtype=slots.dtype, device="npu"))
        key_before, scale_before = key_storage.clone(), scale_storage.clone()
        graph.replay()
        torch.npu.synchronize()
        assert addresses == tuple(t.data_ptr() for t in (projection, slots, keys, scales))
        expected_keys = key_before.clone()
        written_scales = torch.zeros_like(scale_storage, dtype=torch.bool)
        for row, (block, offset) in enumerate(coordinates):
            if 0 <= block < 2 and 0 <= offset < 4:
                expected_keys[block, offset, 0, :width] = reference_keys[row]
                written_scales[block, offset, 0, 0] = True
                _assert_float_accuracy(scales[block, offset, 0, 0], reference_scales[row], torch.float16)
        torch.testing.assert_close(key_storage, expected_keys, rtol=0, atol=0)
        torch.testing.assert_close(scale_storage[~written_scales], scale_before[~written_scales], rtol=0, atol=0)


@pytest.mark.parametrize(
    "start,length,use_gather",
    [
        (0, 1, False),
        (0, 2, False),
        (1, 1, False),
        (1, 3, True),
        (31, 3, True),
    ],
)
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
@torch.no_grad()
def test_c2_fused_norm_matches_separate_norm(start, length, use_gather, weight_dtype, bias_dtype, dsv41_dimensions):
    torch.manual_seed(17)
    _, _, width, eps = dsv41_dimensions
    # Extra carrier rows are graph padding and must receive bias as well.
    kv = torch.randn(length + 2, width, device="npu", dtype=torch.float32)
    scores = torch.randn_like(kv)
    weight = torch.randn(width, device="npu", dtype=weight_dtype)
    bias = torch.randn(width, device="npu", dtype=bias_dtype) if bias_dtype is not None else None
    # Block 0 is reserved; batch 1 is padding. The first request uses block 1.
    metadata = torch.tensor(
        [[start, 0], [length, 0], [0, 0], [0, 0], [1, 0]],
        device="npu",
        dtype=torch.int32,
    )
    initial_state = torch.randn(3, 32, 2 * width, device="npu", dtype=torch.float32)
    reference_state, fused_state = initial_state.clone(), initial_state.clone()
    prev_rows = torch.randn(1, 2 * width, device="npu") if use_gather else None
    prev_indices = torch.tensor([0, -1], device="npu", dtype=torch.int64) if use_gather else None
    kwargs = dict(
        max_query_len=length,
        num_cores=1,
        prev_rows=prev_rows,
        prev_row_indices=prev_indices,
    )
    readonly = (kv, scores, weight, metadata)
    if bias is not None:
        readonly += (bias,)
    if use_gather:
        readonly += (prev_rows, prev_indices)
    readonly_before = [tensor.clone() for tensor in readonly]
    raw = compressor_from_projected(
        kv,
        scores,
        reference_state,
        metadata,
        torch.empty_like(kv, dtype=torch.bfloat16),
        **kwargs,
        norm_w=None,
    )
    expected, _ = torch_npu.npu_rms_norm(raw, weight, eps)
    if bias is not None:
        expected.add_(bias)
    output = torch.full_like(kv, 5, dtype=torch.bfloat16)
    result = compressor_from_projected(
        kv,
        scores,
        fused_state,
        metadata,
        output,
        **kwargs,
        norm_w=weight,
        rms_eps=eps,
        norm_b=bias,
    )
    torch.npu.synchronize()
    assert result.data_ptr() == output.data_ptr()
    for actual, before in zip(readonly, readonly_before):
        torch.testing.assert_close(actual, before, rtol=0, atol=0)
    _assert_float_accuracy(result, expected, torch.bfloat16)
    torch.testing.assert_close(fused_state, reference_state, rtol=0, atol=0)
    if use_gather:
        torch.testing.assert_close(fused_state, initial_state, rtol=0, atol=0)
    # Separate norm maps incomplete zero rows to bias, or zero without bias.
    completion_rows = [row for row in range(length) if (start + row + 1) % 2 == 0]
    untouched_rows = [row for row in range(kv.shape[0]) if row not in completion_rows]
    if untouched_rows:
        untouched_expected = torch.zeros_like(result[untouched_rows])
        if bias is not None:
            untouched_expected.copy_(bias)
        torch.testing.assert_close(result[untouched_rows], untouched_expected, rtol=0, atol=0)
