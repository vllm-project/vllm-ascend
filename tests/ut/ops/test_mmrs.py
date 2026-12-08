# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.ops import mmrs
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

ATTENTION_LAYER_NAME = "model.layers.0.self_attn.attn"


def make_layer(tp_size=2):
    return SimpleNamespace(
        custom_op=None,
        reduce_results=False,
        input_is_parallel=True,
        disable_tp=False,
        bias=None,
        tp_size=tp_size,
        tp_rank=0,
        quant_method=UnquantizedLinearMethod(),
        weight=torch.ones(32, 256, dtype=torch.bfloat16),
        skip_bias_add=False,
        return_bias=True,
        input_size_per_partition=256,
        output_size=32,
        prefix="model.layers.0.self_attn.o_proj",
    )


def make_config(**overrides):
    config = SimpleNamespace(
        lora_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def make_op(layer, min_tokens=1, max_tokens=65535):
    return mmrs.SequenceParallelMMReduceScatterOp(
        layer, ATTENTION_LAYER_NAME, min_tokens=min_tokens, max_tokens=max_tokens
    )


@pytest.fixture
def harness():
    layer = make_layer()
    group = Mock(world_size=2, rank_in_group=0)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "original-tp"
    metadata = SimpleNamespace(num_prefills=1, num_decodes=0)
    context = SimpleNamespace(attn_metadata={ATTENTION_LAYER_NAME: metadata})
    profile = Mock()
    profile.supports.return_value = True
    with (
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs, "is_forward_context_available", return_value=True),
        patch.object(mmrs, "get_forward_context", return_value=context),
        patch.object(mmrs, "get_current_vllm_config", return_value=make_config()),
        patch.object(mmrs, "get_current_hardware_profile", return_value=profile),
        patch.object(
            mmrs.torch_npu, "get_npu_format", return_value=mmrs.ACL_FORMAT_FRACTAL_ND, create=True
        ) as weight_format,
        # The CPU torch_npu wheel has no fused MM+ReduceScatter entry point;
        # provide one so the static gate can pass on any platform.
        patch.object(mmrs.torch_npu, "npu_mm_reduce_scatter_base", create=True),
        patch.object(mmrs.DeviceOperator, "npu_mm_reduce_scatter_base") as fused,
        patch.object(mmrs, "sp_reduce_scatter") as reduce_scatter,
    ):
        op = make_op(layer)

        def projection(owner, x, bias):
            return x.float().matmul(owner.weight.t().float()).to(x.dtype)

        def scatter(x):
            padded = torch.nn.functional.pad(x, (0, 0, 0, (-x.shape[0]) % group.world_size))
            return (padded * group.world_size).chunk(group.world_size, dim=0)[group.rank_in_group]

        def fused_projection(x1, x2, hcom, world_size, **kwargs):
            assert x1.shape[0] % world_size == 0
            return scatter(x1.float().matmul(x2.float()).to(x1.dtype))

        layer.quant_method.apply = Mock(side_effect=projection)
        fused.side_effect = fused_projection
        reduce_scatter.side_effect = scatter
        yield SimpleNamespace(
            layer=layer,
            op=op,
            group=group,
            metadata=metadata,
            context=context,
            profile=profile,
            fused=fused,
            reduce_scatter=reduce_scatter,
            projection=projection,
            scatter=scatter,
            weight_format=weight_format,
        )


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_fused_projection_matches_mm_plus_rs_on_every_rank(harness, tp_size, tokens):
    h = harness
    h.group.world_size = tp_size
    x = torch.arange(tokens * 256).remainder(4).reshape(tokens, 256).to(torch.bfloat16)
    for rank in range(tp_size):
        h.group.rank_in_group = rank
        expected = h.scatter(h.projection(h.layer, x, None))
        actual = h.op.run(x)
        torch.testing.assert_close(actual, expected)
        assert actual.shape == ((tokens + tp_size - 1) // tp_size, 32)
    h.reduce_scatter.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()
    args, kwargs = h.fused.call_args
    # [K, N] view of the unquantized weight (no per-call copy).
    assert args[1].shape == (256, 32)
    assert args[1].stride() == (1, 256)
    assert args[1].untyped_storage().data_ptr() == h.layer.weight.untyped_storage().data_ptr()
    assert args[2:4] == ("original-tp", tp_size)
    assert "x1_scale" not in kwargs and "x2_scale" not in kwargs
    assert "bias" not in kwargs
    assert kwargs["reduce_op"] == "sum"
    # comm_mode is the device adaptor's per-platform choice (AIV on A2/A3,
    # AI CPU or CCU on A5); the layer op does not override it.
    assert "comm_mode" not in kwargs
    if tokens % tp_size:
        assert torch.count_nonzero(args[0][tokens:]) == 0


@pytest.mark.parametrize("prefills,decodes", [(0, 2), (1, 1)])
def test_decode_and_mixed_fallback_preserve_shards(harness, prefills, decodes):
    h = harness
    h.metadata.num_prefills = prefills
    h.metadata.num_decodes = decodes
    x = torch.ones(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(h.op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.layer.quant_method.apply.assert_called_once_with(h.layer, x, None)
    h.reduce_scatter.assert_called_once()


@pytest.mark.parametrize("metadata", [None, {}, {"another.attn": SimpleNamespace(num_prefills=1, num_decodes=0)}])
def test_missing_or_unrelated_metadata_falls_back(harness, metadata):
    h = harness
    h.context.attn_metadata = metadata
    assert h.op.run(torch.ones(1, 256, dtype=torch.bfloat16)).shape == (1, 32)
    h.fused.assert_not_called()
    h.reduce_scatter.assert_called_once()


def test_nz_weight_falls_back_without_fusion(harness):
    # Only ND weights fuse (weight_nz_mode=1); an NZ weight keeps the MM + RS
    # fallback instead of paying a per-layer format conversion.
    h = harness
    h.weight_format.return_value = ACL_FORMAT_FRACTAL_NZ
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(h.op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.reduce_scatter.assert_called_once()


def test_non_bf16_input_falls_back(harness):
    h = harness
    x = torch.ones(3, 256, dtype=torch.float16)
    torch.testing.assert_close(h.op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.reduce_scatter.assert_called_once()


@pytest.fixture
def int8_harness(harness):
    h = harness
    scheme = mmrs.AscendW8A8DynamicLinearMethod()
    h.layer.weight = torch.arange(256 * 32).remainder(7).reshape(256, 32).to(torch.int8)
    h.layer.weight_scale = torch.linspace(0.01, 0.04, 32).to(torch.bfloat16)

    def dynamic_quant(x, **kwargs):
        scale = x.float().abs().amax(dim=-1).clamp_min(1e-5) / 127
        return torch.round(x.float() / scale[:, None]).clamp(-127, 127).to(torch.int8), scale

    def projection(owner, x, bias):
        assert bias is None
        prepared = x if isinstance(x, PreparedLinearInput) else scheme.prepare_input_for_overlap(owner, x)
        return (
            prepared.quantized.float().matmul(owner.weight.float())
            * prepared.scale.reshape(-1, 1)
            * owner.weight_scale.float()
        ).to(prepared.output_dtype)

    def fused_projection(x1, x2, hcom, world_size, **kwargs):
        assert hcom == "original-tp" and world_size == h.group.world_size
        assert x1.dtype == x2.dtype == torch.int8
        assert kwargs["comm_mode"] == "aiv"
        local = (x1.float().matmul(x2.float()) * kwargs["x1_scale"] * kwargs["x2_scale"]).to(kwargs["output_dtype"])
        return h.scatter(local)

    h.layer.quant_method = SimpleNamespace(quant_method=scheme, apply=Mock(side_effect=projection))
    h.projection = projection
    h.fused.side_effect = fused_projection
    with (
        patch.object(mmrs.SequenceParallelW8A8MMReduceScatterOp, "_int8_interface_available", return_value=True),
        patch.object(mmrs.torch_npu, "npu_dynamic_quant", side_effect=dynamic_quant, create=True) as quantize,
    ):
        h.op = mmrs.SequenceParallelW8A8MMReduceScatterOp(h.layer, ATTENTION_LAYER_NAME)
        h.quantize = quantize
        yield h


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tp_size,tokens", [(2, 3), (4, 8)])
@pytest.mark.parametrize("weight_format", [mmrs.ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ])
def test_int8_fusion_preserves_padded_shards_and_output_dtype(int8_harness, dtype, tp_size, tokens, weight_format):
    h = int8_harness
    h.group.world_size = tp_size
    h.weight_format.return_value = weight_format
    x = torch.arange(tokens * 256).remainder(19).reshape(tokens, 256).to(dtype) - 9
    expected = h.projection(h.layer, x, None)
    for rank in range(tp_size):
        h.group.rank_in_group = rank
        actual = h.op.run(x)
        torch.testing.assert_close(actual, h.scatter(expected))
        assert actual.dtype == dtype
        assert actual.shape == ((tokens + tp_size - 1) // tp_size, 32)
    h.reduce_scatter.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()
    args, kwargs = h.fused.call_args
    assert args[1] is h.layer.weight  # Already [K, N]; do not transpose an INT8 weight.
    assert kwargs["x1_scale"].shape == (args[0].shape[0], 1)
    assert kwargs["x2_scale"].shape == (1, 32)
    assert kwargs["x1_scale"].dtype == kwargs["x2_scale"].dtype == torch.float32
    if tokens % tp_size:
        assert torch.count_nonzero(args[0][tokens:]) == 0
        assert torch.all(kwargs["x1_scale"][tokens:] == 1)


@pytest.mark.parametrize("fixture_name", ["harness", "int8_harness"])
@pytest.mark.parametrize("weight_format", [mmrs.ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, 99])
@pytest.mark.parametrize("aot", [False, True])
def test_weight_format_gate_supports_fullgraph_compile(request, fixture_name, weight_format, aot):
    if aot and not hasattr(torch._dynamo.config, "enable_aot_compile"):
        pytest.skip("AOT compilation is unavailable in this PyTorch version")
    torch._dynamo.reset()
    h = request.getfixturevalue(fixture_name)
    layer = SimpleNamespace(weight=h.layer.weight, weight_scale=getattr(h.layer, "weight_scale", None), output_size=32)
    op = type(h.op).__new__(type(h.op))
    op.layer = layer

    def forward(inputs):
        if op._weight_supported(inputs):
            weight = layer.weight if fixture_name == "int8_harness" else layer.weight.t()
            return inputs.float() @ weight.float()
        return inputs.new_zeros((inputs.shape[0], 32), dtype=torch.float32)

    library = torch.library.Library("test_mmrs_format", "FRAGMENT")
    library.define("get_format(Tensor weight) -> int")
    library.impl("get_format", lambda weight: weight_format, "CPU")
    with patch.object(mmrs.torch_npu, "get_npu_format", torch.ops.test_mmrs_format.get_format.default):
        settings = {"enable_aot_compile": aot} if hasattr(torch._dynamo.config, "enable_aot_compile") else {}
        with torch._dynamo.config.patch(**settings):
            compiled = torch.compile(forward, backend="eager", fullgraph=True)
        inputs = torch.ones(3, 256, dtype=torch.bfloat16)
        if aot:
            compiled = compiled.aot_compile(((inputs,), {}))
        torch.testing.assert_close(compiled(inputs), forward(inputs))
        layer.weight.add_(1)
        torch.testing.assert_close(compiled(inputs), forward(inputs))


def test_int8_tp8_uses_original_quantized_projection(int8_harness):
    h = int8_harness
    h.group.world_size = 8
    op = mmrs.SequenceParallelW8A8MMReduceScatterOp(h.layer, ATTENTION_LAYER_NAME)
    assert not op.enabled
    x = torch.ones(9, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.reduce_scatter.assert_called_once()


def test_int8_prepared_input_reuses_activation_quantization(int8_harness):
    h = int8_harness
    x = torch.arange(3 * 256).remainder(11).reshape(3, 256).to(torch.bfloat16)
    prepared = h.layer.quant_method.quant_method.prepare_input_for_overlap(h.layer, x)
    h.quantize.reset_mock()
    torch.testing.assert_close(h.op.run(prepared), h.scatter(h.projection(h.layer, prepared, None)))
    h.quantize.assert_not_called()


def test_int8_rank_local_scales_are_applied_before_reduction(int8_harness):
    h = int8_harness
    prepared = [
        PreparedLinearInput(
            torch.full((3, 256), rank + 1, dtype=torch.int8),
            torch.tensor([0.01, 0.02, 0.04]) * (rank + 1),
            torch.bfloat16,
        )
        for rank in range(2)
    ]
    weights = [h.layer.weight.clone(), h.layer.weight.clone() + 1]
    scales = [h.layer.weight_scale.clone(), h.layer.weight_scale.clone() * 3]
    partials = [
        (x.quantized.float().matmul(weight.float()) * x.scale[:, None] * scale.float()).to(torch.bfloat16)
        for x, weight, scale in zip(prepared, weights, scales)
    ]
    summed = torch.stack(partials).sum(dim=0, dtype=torch.bfloat16)
    padded = torch.nn.functional.pad(summed, (0, 0, 0, 1))

    def collective(x1, x2, hcom, world_size, **kwargs):
        rank = h.group.rank_in_group
        local = (x1.float().matmul(x2.float()) * kwargs["x1_scale"] * kwargs["x2_scale"]).to(torch.bfloat16)
        torch.testing.assert_close(local[:3], partials[rank])
        return padded.chunk(world_size, dim=0)[rank]

    h.fused.side_effect = collective
    for rank in range(2):
        h.group.rank_in_group = rank
        h.layer.weight, h.layer.weight_scale = weights[rank], scales[rank]
        torch.testing.assert_close(h.op.run(prepared[rank]), padded.chunk(2, dim=0)[rank])


@pytest.mark.parametrize("case", ["missing_scale", "scale_shape", "scale_dtype", "output_dtype"])
def test_int8_invalid_prepared_input_is_not_fused(int8_harness, case):
    scale = torch.ones(3)
    output_dtype = torch.bfloat16
    if case == "missing_scale":
        scale = None
    elif case == "scale_shape":
        scale = torch.ones(3, 2)
    elif case == "scale_dtype":
        scale = scale.to(torch.bfloat16)
    else:
        output_dtype = torch.float32
    x = PreparedLinearInput(torch.ones(3, 256, dtype=torch.int8), scale, output_dtype)
    assert not int8_harness.op._can_fuse(x)
    int8_harness.fused.assert_not_called()


def test_int8_fusion_reads_reloaded_weight_and_scale(int8_harness):
    h = int8_harness
    x = torch.ones(4, 256, dtype=torch.bfloat16)
    first = h.op.run(x)
    h.layer.weight = h.layer.weight.clone() + 1
    h.layer.weight_scale = h.layer.weight_scale.clone() * 2
    second = h.op.run(x)
    torch.testing.assert_close(second, h.scatter(h.projection(h.layer, x, None)))
    assert not torch.equal(first, second)
    assert h.fused.call_args.args[1] is h.layer.weight


@pytest.mark.parametrize("prefills,decodes", [(0, 2), (1, 1)])
def test_int8_small_m_decode_and_mixed_batches_keep_quantized_fallback(int8_harness, prefills, decodes):
    h = int8_harness
    h.metadata.num_prefills, h.metadata.num_decodes = prefills, decodes
    h.op.min_tokens = 4
    x = torch.ones(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(h.op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.layer.quant_method.apply.assert_called_once_with(h.layer, x, None)
    h.reduce_scatter.assert_called_once()


@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed", "capture"])
def test_int8_m_gate_uses_rows_before_reduce_scatter_in_every_phase(int8_harness, phase):
    h = int8_harness
    if phase == "decode":
        h.metadata.num_prefills, h.metadata.num_decodes = 0, 3
    elif phase == "mixed":
        h.metadata.num_decodes = 1
    elif phase == "capture":
        h.context.attn_metadata = None
    op = mmrs.SequenceParallelW8A8MMReduceScatterOp(h.layer, ATTENTION_LAYER_NAME, min_tokens=3)
    x = torch.ones(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_called_once()
    h.reduce_scatter.assert_not_called()
    # The three unpadded rows control dispatch; padding to TP2 cannot meet M=4.
    op.min_tokens = 4
    assert not op._can_fuse(x)


@pytest.mark.parametrize("case", ["static", "fp8", "weight_shape", "weight_scale", "unsupported_format"])
def test_int8_unsupported_quantization_and_layout_do_not_fuse(int8_harness, case):
    h = int8_harness
    if case == "static":
        h.layer.quant_method.quant_method = object()
    elif case == "fp8":
        h.layer.quant_method.quant_method.act_quant_type = torch.float8_e4m3fn
    elif case == "weight_shape":
        h.layer.weight = h.layer.weight.t().contiguous()
    elif case == "weight_scale":
        h.layer.weight_scale = torch.ones(256)
    else:
        h.weight_format.return_value = 99
    op = mmrs.SequenceParallelW8A8MMReduceScatterOp(h.layer, ATTENTION_LAYER_NAME)
    assert not op._can_fuse(torch.ones(4, 256, dtype=torch.bfloat16))
    h.fused.assert_not_called()


def test_int8_old_torch_npu_interface_keeps_fallback(int8_harness):
    h = int8_harness
    with patch.object(mmrs.SequenceParallelW8A8MMReduceScatterOp, "_int8_interface_available", return_value=False):
        op = mmrs.SequenceParallelW8A8MMReduceScatterOp(h.layer, ATTENTION_LAYER_NAME)
    x = torch.ones(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.layer.quant_method.apply.assert_called_once()


def test_int8_collective_failure_is_not_retried(int8_harness):
    h = int8_harness
    h.fused.side_effect = RuntimeError("INT8 MMRS collective failed")
    with pytest.raises(RuntimeError, match="INT8 MMRS collective failed"):
        h.op.run(torch.ones(4, 256, dtype=torch.bfloat16))
    h.reduce_scatter.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()


@pytest.mark.parametrize("has_scales", [True, False])
def test_int8_interface_checks_native_schema(has_scales):
    names = ["x1_scale", "x2_scale", "output_dtype", "comm_mode"] if has_scales else ["input", "x2"]
    native = SimpleNamespace(
        default=SimpleNamespace(_schema=SimpleNamespace(arguments=[SimpleNamespace(name=n) for n in names]))
    )
    with patch.object(mmrs.torch.ops, "npu", SimpleNamespace(npu_mm_reduce_scatter_base=native)):
        assert mmrs.SequenceParallelW8A8MMReduceScatterOp._int8_interface_available() is has_scales


@pytest.mark.parametrize("tokens,expected", [(255, False), (256, True), (16383, True), (16384, False)])
def test_model_token_limit_boundaries(harness, tokens, expected):
    # The model gates the token count (GEMM M) to its favorable range.
    h = harness
    op = make_op(h.layer, min_tokens=256, max_tokens=16384)
    x = torch.ones(tokens, 256, dtype=torch.bfloat16)
    assert op._can_fuse(x) is expected
    torch.testing.assert_close(op.run(x), h.scatter(h.projection(h.layer, x, None)))
    assert h.fused.called is expected
    assert h.reduce_scatter.called is not expected


@pytest.mark.parametrize(
    "min_tokens,max_tokens,expected",
    [(1, 16384, True), (3, 16384, False), (1, 2, False)],
)
def test_model_supplied_token_limits(harness, min_tokens, max_tokens, expected):
    h = harness
    op = make_op(h.layer, min_tokens=min_tokens, max_tokens=max_tokens)
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    assert op._can_fuse(x) is expected


@pytest.mark.parametrize("bad_case", ["weight_dtype", "weight_shape", "format", "small_k", "empty"])
def test_unsupported_runtime_layout_is_rejected_before_collective(harness, bad_case):
    h = harness
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    if bad_case == "weight_dtype":
        h.layer.weight = h.layer.weight.float()
    elif bad_case == "weight_shape":
        h.layer.weight = h.layer.weight.t().contiguous()
    elif bad_case == "format":
        h.weight_format.return_value = 3
    elif bad_case == "small_k":
        x = x[:, :128]
    elif bad_case == "empty":
        x = x[:0]
    assert not h.op._can_fuse(x)
    h.fused.assert_not_called()


def test_fused_failure_is_not_retried_as_another_collective(harness):
    h = harness
    h.fused.side_effect = RuntimeError("collective failed")
    with pytest.raises(RuntimeError, match="collective failed"):
        h.op.run(torch.ones(2, 256, dtype=torch.bfloat16))
    h.reduce_scatter.assert_not_called()


def test_apply_follows_return_bias_contract(harness):
    h = harness
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    expected = h.scatter(h.projection(h.layer, x, None))
    output, bias = h.op.apply(x)
    torch.testing.assert_close(output, expected)
    assert bias is None
    h.op.return_bias = False
    torch.testing.assert_close(h.op.apply(x), expected)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("bias", torch.ones(32)),
        ("reduce_results", True),
        ("input_is_parallel", False),
        ("disable_tp", True),
        ("quant_method", object()),
        ("weight", torch.ones(32, 256, dtype=torch.float32)),
        ("weight", torch.ones(32, 256, dtype=torch.float16)),
    ],
)
def test_static_layer_rejections_never_fuse(harness, attribute, value):
    # Installation always succeeds; an unsupported layer simply never leaves
    # the fallback path.
    h = harness
    setattr(h.layer, attribute, value)
    op = make_op(h.layer)
    assert op._static_reason is not None
    assert op._can_fuse(torch.ones(2, 256, dtype=torch.bfloat16)) is False
    h.fused.assert_not_called()


@pytest.mark.parametrize("tp_size", [1, 16])
def test_unsupported_tp_size_never_fuses(harness, tp_size):
    h = harness
    h.group.world_size = tp_size
    op = make_op(h.layer)
    assert op._static_reason is not None
    assert op._can_fuse(torch.ones(2, 256, dtype=torch.bfloat16)) is False
    h.fused.assert_not_called()


def test_existing_custom_op_keeps_ownership(harness):
    # A pre-existing custom op (e.g. fine-grained OTP) owns the layer's
    # communication; this op only delegates and never fuses.
    h = harness
    previous = Mock()
    sentinel = torch.ones(2, 32)
    previous.apply_impl.return_value = (sentinel, None)
    h.layer.custom_op = previous
    op = make_op(h.layer)
    assert op._static_reason is not None
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    assert op._can_fuse(x) is False
    output, bias = op.apply_impl(x)
    previous.apply_impl.assert_called_once_with(x)
    assert output is sentinel and bias is None
    h.fused.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()


def test_non_parallel_input_is_split_before_fallback(harness):
    # A non-TP-partitioned input never fuses, and the fallback still splits
    # it along the last dim like the original forward.
    h = harness
    h.layer.input_is_parallel = False
    op = make_op(h.layer)
    assert op._static_reason is not None
    x = torch.arange(2 * 512, dtype=torch.float32).remainder(5).reshape(2, 512).to(torch.bfloat16)
    output = op.run(x)
    applied = h.layer.quant_method.apply.call_args.args[1]
    torch.testing.assert_close(applied, x[:, :256].contiguous())
    torch.testing.assert_close(output, h.scatter(h.projection(h.layer, x[:, :256], None)))
    h.fused.assert_not_called()


@pytest.mark.parametrize("gate", ["lora", "decode_node", "pcp", "dcp", "hardware"])
def test_config_and_hardware_gates_only_disable_fusion(harness, gate):
    # Every former install-time rejection now means: installed, but the
    # dynamic gate never leaves the fallback path.
    h = harness
    config = make_config()
    profile = Mock()
    profile.supports.return_value = True
    if gate == "lora":
        config.lora_config = object()
    elif gate == "decode_node":
        config.kv_transfer_config = SimpleNamespace(is_kv_consumer=True, is_kv_producer=False)
    elif gate == "pcp":
        config.parallel_config.prefill_context_parallel_size = 2
    elif gate == "dcp":
        config.parallel_config.decode_context_parallel_size = 2
    elif gate == "hardware":
        profile.supports.side_effect = lambda capability: (
            capability is not mmrs.HardwareCapability.MM_REDUCE_SCATTER_BF16
        )
    with (
        patch.object(mmrs, "get_current_vllm_config", return_value=config),
        patch.object(mmrs, "get_current_hardware_profile", return_value=profile),
    ):
        op = make_op(h.layer)
    assert op._static_reason is not None
    x = torch.ones(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(op.run(x), h.scatter(h.projection(h.layer, x, None)))
    h.fused.assert_not_called()
    h.reduce_scatter.assert_called_once()


@pytest.mark.parametrize(
    "kv_role,expected",
    [
        (None, True),  # No PD split: the node serves prefill.
        ("kv_producer", True),  # Pure prefill node.
        ("kv_both", True),  # Producer and consumer.
        ("kv_consumer", False),  # Pure decode node: fusion can never fire.
    ],
)
def test_pd_node_role_only_gates_fusion(harness, kv_role, expected):
    h = harness
    transfer = None
    if kv_role is not None:
        transfer = SimpleNamespace(
            is_kv_producer=kv_role in ("kv_producer", "kv_both"),
            is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        )
    with patch.object(mmrs, "get_current_vllm_config", return_value=make_config(kv_transfer_config=transfer)):
        op = make_op(h.layer)
    assert (op._static_reason is None) is expected
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(op.run(x), h.scatter(h.projection(h.layer, x, None)))
    assert h.fused.called is expected
    assert h.reduce_scatter.called is not expected


def test_fusion_queries_the_bf16_mmrs_capability(harness):
    h = harness
    profile = Mock()
    profile.supports.return_value = True
    with patch.object(mmrs, "get_current_hardware_profile", return_value=profile):
        make_op(h.layer)
    assert profile.supports.call_args.args[0] is mmrs.HardwareCapability.MM_REDUCE_SCATTER_BF16


def test_weight_changes_are_picked_up_without_cache(harness):
    # Nothing about the weight is cached: a fresh transposed view is passed
    # per fused call, and the layout check runs per forward.
    h = harness
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    first = h.op.run(x)
    torch.testing.assert_close(first, h.scatter(h.projection(h.layer, x, None)))
    # Loader-style object replacement is visible on the very next call.
    h.layer.weight = torch.full((32, 256), 2, dtype=torch.bfloat16)
    second = h.op.run(x)
    torch.testing.assert_close(second, h.scatter(h.projection(h.layer, x, None)))
    torch.testing.assert_close(second, first * 2)
    # In-place mutation likewise.
    h.layer.weight.fill_(3)
    torch.testing.assert_close(h.op.run(x), h.scatter(h.projection(h.layer, x, None)))
    assert h.weight_format.call_count == 3  # validated on every fused forward


def test_enabled_property_reflects_static_gate(harness):
    h = harness
    assert h.op.enabled is True
    h.layer.bias = torch.zeros(32, dtype=torch.bfloat16)
    disabled_op = make_op(h.layer)
    assert disabled_op.enabled is False


def test_apply_into_uses_fused_path_on_pure_prefill(harness):
    h = harness
    x = torch.arange(3 * 256).remainder(4).reshape(3, 256).to(torch.bfloat16)
    out = torch.full((2, 32), float("nan"), dtype=torch.bfloat16)
    expected = h.scatter(h.projection(h.layer, x, None))

    returned = h.op.apply_into(x, out)

    assert returned is out
    torch.testing.assert_close(out, expected)
    h.fused.assert_called_once()
    h.reduce_scatter.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()


def test_apply_into_refreshes_hcom_after_tp_group_restore(harness):
    h = harness
    x = torch.arange(3 * 256).remainder(4).reshape(3, 256).to(torch.bfloat16)
    expected = h.scatter(h.projection(h.layer, x, None))

    first_out = torch.full((2, 32), float("nan"), dtype=torch.bfloat16)
    assert h.op.apply_into(x, first_out) is first_out
    torch.testing.assert_close(first_out, expected)
    assert h.fused.call_args.args[2] == "original-tp"

    restored_group = Mock()
    restored_group._get_backend.return_value.get_hccl_comm_name.return_value = "restored-tp"
    h.group.device_group = restored_group

    second_out = torch.full((2, 32), float("nan"), dtype=torch.bfloat16)
    assert h.op.apply_into(x, second_out) is second_out
    torch.testing.assert_close(second_out, expected)
    assert h.fused.call_args.args[2] == "restored-tp"
    restored_group._get_backend.assert_called_once_with(torch.device("npu"))
    restored_group._get_backend.return_value.get_hccl_comm_name.assert_called_once_with(h.group.rank_in_group)


def test_apply_into_uses_direct_reduce_scatter_for_aligned_decode(harness):
    h = harness
    h.metadata.num_prefills = 0
    h.metadata.num_decodes = 2
    h.group.device_communicator = SimpleNamespace()
    x = torch.arange(4 * 256).remainder(4).reshape(4, 256).to(torch.bfloat16)
    out = torch.full((2, 32), float("nan"), dtype=torch.bfloat16)
    expected = h.scatter(h.projection(h.layer, x, None))

    def fake_rs(output, input_, group=None):
        assert output is out
        assert group is h.group.device_group
        output.copy_(h.scatter(input_))

    with patch.object(mmrs.dist, "reduce_scatter_tensor", side_effect=fake_rs) as direct_rs:
        returned = h.op.apply_into(x, out)

    assert returned is out
    torch.testing.assert_close(out, expected)
    direct_rs.assert_called_once()
    h.fused.assert_not_called()
    h.reduce_scatter.assert_not_called()


@pytest.mark.parametrize(
    ("tokens", "custom_rs"),
    [
        # Unaligned token count (3 % 2 != 0) cannot use direct reduce_scatter_tensor.
        (3, None),
        # Aligned count with a custom_reduce_scatter communicator delegates to sp_reduce_scatter.
        (4, object()),
    ],
    ids=["unaligned", "custom_rs"],
)
def test_apply_into_falls_back_to_sp_reduce_scatter_when_unaligned_or_custom_rs(harness, tokens, custom_rs):
    h = harness
    h.metadata.num_prefills = 0
    h.metadata.num_decodes = 2
    h.group.device_communicator = (
        SimpleNamespace() if custom_rs is None else SimpleNamespace(custom_reduce_scatter=custom_rs)
    )
    x = torch.arange(tokens * 256).remainder(4).reshape(tokens, 256).to(torch.bfloat16)
    out = torch.full(((tokens + h.group.world_size - 1) // h.group.world_size, 32), float("nan"), dtype=torch.bfloat16)
    expected = h.scatter(h.projection(h.layer, x, None))

    with patch.object(mmrs.dist, "reduce_scatter_tensor") as direct_rs:
        returned = h.op.apply_into(x, out)

    assert returned is out
    torch.testing.assert_close(out, expected)
    direct_rs.assert_not_called()
    h.fused.assert_not_called()
    h.reduce_scatter.assert_called_once()


def test_apply_into_delegates_to_previous_custom_op(harness):
    h = harness
    expected = torch.full((2, 32), 7, dtype=torch.bfloat16)
    previous = Mock()
    previous.apply_impl.return_value = (expected, None)
    h.layer.custom_op = previous
    op = make_op(h.layer)
    out = torch.full_like(expected, float("nan"))

    returned = op.apply_into(torch.ones(4, 256, dtype=torch.bfloat16), out)

    assert returned is out
    torch.testing.assert_close(out, expected)
    previous.apply_impl.assert_called_once()
    h.fused.assert_not_called()
    h.reduce_scatter.assert_not_called()
