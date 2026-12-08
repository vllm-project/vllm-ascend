# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import agmm
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

KEY = "model.layers.3.self_attn.attn"


@pytest.fixture
def harness():
    scheme = AscendW8A8DynamicLinearMethod()
    layer = SimpleNamespace(
        custom_op=None,
        gather_output=False,
        disable_tp=False,
        bias=None,
        skip_bias_add=False,
        return_bias=True,
        prefix="model.layers.3.self_attn.qkv_proj",
        output_size_per_partition=32,
        weight=torch.arange(256 * 32).remainder(7).reshape(256, 32).to(torch.int8),
        weight_scale=torch.linspace(0.01, 0.04, 32).to(torch.bfloat16),
    )
    group = Mock(world_size=2, rank_in_group=0)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "original-tp"
    metadata = SimpleNamespace(num_prefills=1, num_decodes=0)
    context = SimpleNamespace(attn_metadata={KEY: metadata})
    config = SimpleNamespace(
        lora_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    h = SimpleNamespace(layer=layer, group=group, metadata=metadata, context=context, config=config)

    def quantize(x, **kwargs):
        scale = x.float().abs().amax(dim=-1).clamp_min(1e-5) / 127
        return (x.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale

    def projection(owner, x, bias):
        q, scale = quantize(x)
        y = (q.float() @ owner.weight.float() * scale[:, None] * owner.weight_scale.float()).to(x.dtype)
        return y if bias is None else y + bias

    def collective(q, weight, hcom, world_size, **kwargs):
        assert hcom == "original-tp" and world_size == group.world_size
        assert weight is layer.weight  # Loaded [K, local N], no transpose.
        assert kwargs["comm_mode"] == "aiv" and kwargs["gather_output"] is True
        local_q, local_scale = quantize(h.inputs[group.rank_in_group])
        torch.testing.assert_close(q, local_q)
        torch.testing.assert_close(kwargs["x1_scale"], local_scale[:, None])
        torch.testing.assert_close(kwargs["x2_scale"], layer.weight_scale.float().reshape(1, -1))
        assert kwargs["x1_scale"].dtype == kwargs["x2_scale"].dtype == torch.float32
        gathered = torch.cat(h.inputs)
        gathered_q, gathered_scale = quantize(gathered)
        y = (gathered_q.float() @ weight.float() * gathered_scale[:, None] * kwargs["x2_scale"]).to(
            kwargs["output_dtype"]
        )
        return y, gathered_q

    layer.quant_method = SimpleNamespace(quant_method=scheme, apply=Mock(side_effect=projection))
    h.projection = projection
    with (
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(agmm, "get_current_vllm_config", return_value=config),
        patch.object(agmm, "get_current_hardware_profile", return_value=SimpleNamespace(supports=lambda cap: True)),
        patch.object(agmm, "is_forward_context_available", return_value=True) as available,
        patch("vllm.forward_context.get_forward_context", return_value=context),
        patch.object(agmm.SequenceParallelW8A8AllGatherMMOp, "_int8_interface_available", return_value=True),
        patch.object(agmm.torch_npu, "get_npu_format", return_value=agmm.ACL_FORMAT_FRACTAL_ND, create=True) as fmt,
        patch.object(agmm.torch_npu, "npu_dynamic_quant", side_effect=quantize, create=True),
        patch.object(agmm.DeviceOperator, "npu_all_gather_base_mm", side_effect=collective) as fused,
        patch.object(agmm, "sp_all_gather", side_effect=lambda x: torch.cat(h.inputs)) as gather,
    ):
        h.op = agmm.SequenceParallelW8A8AllGatherMMOp(layer, KEY)
        h.fused, h.gather, h.fmt, h.available = fused, gather, fmt, available
        h.inputs = [torch.randn(3, 256).to(torch.bfloat16) * (rank + 1) for rank in range(2)]
        yield h


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("weight_format", [agmm.ACL_FORMAT_FRACTAL_ND, agmm.ACL_FORMAT_FRACTAL_NZ])
def test_fusion_matches_gather_then_quantized_projection(harness, tp_size, dtype, weight_format):
    h = harness
    h.group.world_size = tp_size
    h.fmt.return_value = weight_format
    # Distinct token scales across ranks and a final padding row.
    h.inputs = [torch.randn(3, 256).to(dtype) * (rank + 1) for rank in range(tp_size)]
    h.inputs[-1][-1] = 0
    for rank in range(tp_size):
        h.group.rank_in_group = rank
        h.layer.weight_scale.mul_(1.125)
        expected = h.projection(h.layer, torch.cat(h.inputs), None)
        actual, bias = h.op.apply(h.inputs[rank])
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (3 * tp_size, 32) and actual.dtype == dtype
        assert bias is None
    h.gather.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()


@pytest.mark.parametrize("weight_format", [agmm.ACL_FORMAT_FRACTAL_ND, agmm.ACL_FORMAT_FRACTAL_NZ, 99])
@pytest.mark.parametrize("aot", [False, True])
def test_weight_format_gate_supports_fullgraph_compile(harness, weight_format, aot):
    if aot and not hasattr(torch._dynamo.config, "enable_aot_compile"):
        pytest.skip("AOT compilation is unavailable in this PyTorch version")
    torch._dynamo.reset()
    h = harness
    layer = SimpleNamespace(weight=h.layer.weight, weight_scale=h.layer.weight_scale, output_size_per_partition=32)
    op = agmm.SequenceParallelW8A8AllGatherMMOp.__new__(agmm.SequenceParallelW8A8AllGatherMMOp)
    op.layer, op._static_reason, op.min_tokens = layer, None, 1
    group = SimpleNamespace(world_size=2, rank_in_group=0)

    def forward(inputs):
        if op._can_fuse(inputs):
            return inputs.float() @ layer.weight.float()
        return inputs.new_zeros((inputs.shape[0], 32), dtype=torch.float32)

    library = torch.library.Library("test_agmm_format", "FRAGMENT")
    with (
        patch("vllm_ascend.ops.linear_op.get_tp_group", lambda: group),
        patch.object(agmm, "is_forward_context_available", lambda: True),
    ):
        library.define("get_format(Tensor weight) -> int")
        library.impl("get_format", lambda weight: weight_format, "CPU")
        with patch.object(agmm.torch_npu, "get_npu_format", torch.ops.test_agmm_format.get_format.default):
            settings = {"enable_aot_compile": aot} if hasattr(torch._dynamo.config, "enable_aot_compile") else {}
            with torch._dynamo.config.patch(**settings):
                compiled = torch.compile(forward, backend="eager", fullgraph=True)
            inputs = torch.ones(3, 256, dtype=torch.bfloat16)
            if aot:
                compiled = compiled.aot_compile(((inputs,), {}))
            torch.testing.assert_close(compiled(inputs), forward(inputs))
            layer.weight.add_(1)
            torch.testing.assert_close(compiled(inputs), forward(inputs))


def test_tp8_uses_original_quantized_projection(harness):
    h = harness
    h.group.world_size = 8
    h.inputs = [torch.randn(3, 256).to(torch.bfloat16) for _ in range(8)]
    op = agmm.SequenceParallelW8A8AllGatherMMOp(h.layer, KEY)
    assert op._static_reason == "requires TP size 2 or 4"
    actual, _ = op.apply(h.inputs[0])
    torch.testing.assert_close(actual, h.projection(h.layer, torch.cat(h.inputs), None))
    h.fused.assert_not_called()
    h.gather.assert_called_once()


@pytest.mark.parametrize("case", ["prefill", "decode", "mixed", "missing", "dummy", "old_api"])
def test_fallback_preserves_original_quant_method_and_one_gather(harness, case):
    h = harness
    h.op.min_tokens = 7  # Three local rows at TP2 give global M=6.
    if case == "decode":
        h.metadata.num_prefills, h.metadata.num_decodes = 0, 3
    elif case == "mixed":
        h.metadata.num_decodes = 1
    elif case == "missing":
        h.context.attn_metadata = {}
    elif case == "dummy":
        h.available.return_value = False
    elif case == "old_api":
        h.op._static_reason = "old API"
    actual, _ = h.op.apply(h.inputs[0])
    torch.testing.assert_close(actual, h.projection(h.layer, torch.cat(h.inputs), None))
    h.fused.assert_not_called()
    h.gather.assert_called_once_with(h.inputs[0])
    h.layer.quant_method.apply.assert_called_once()
    torch.testing.assert_close(h.layer.quant_method.apply.call_args.args[1], torch.cat(h.inputs))


@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed", "capture"])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_m_gate_uses_gathered_rows_independently_of_phase(harness, phase, tp_size):
    h = harness
    h.group.world_size = tp_size
    h.inputs = [torch.randn(3, 256).to(torch.bfloat16) for _ in range(tp_size)]
    if phase == "decode":
        h.metadata.num_prefills, h.metadata.num_decodes = 0, 3
    elif phase == "mixed":
        h.metadata.num_decodes = 1
    elif phase == "capture":
        h.context.attn_metadata = None
    op = agmm.SequenceParallelW8A8AllGatherMMOp(h.layer, KEY, min_tokens=3 * tp_size)
    actual, _ = op.apply(h.inputs[0])
    torch.testing.assert_close(actual, h.projection(h.layer, torch.cat(h.inputs), None))
    h.fused.assert_called_once()
    h.gather.assert_not_called()
    op.min_tokens += 1
    assert not op._can_fuse(h.inputs[0])


@pytest.mark.parametrize("case", ["shape", "scale_shape", "scale_dtype", "format", "empty", "small_k", "dtype"])
def test_runtime_layout_guards(harness, case):
    h = harness
    x = h.inputs[0]
    if case == "shape":
        h.layer.weight = h.layer.weight.t().contiguous()
    elif case == "scale_shape":
        h.layer.weight_scale = torch.ones(256)
    elif case == "scale_dtype":
        h.layer.weight_scale = torch.ones(32, dtype=torch.int64)
    elif case == "format":
        h.fmt.return_value = 99
    elif case == "empty":
        x = x[:0]
    elif case == "small_k":
        x = x[:, :128]
    else:
        x = x.float()
    assert not h.op._can_fuse(x)
    h.fused.assert_not_called()


def test_weight_reload_and_return_bias_contract(harness):
    h = harness
    h.layer.weight = h.layer.weight.clone() + 1
    h.layer.weight_scale = h.layer.weight_scale.clone() * 2
    h.op.return_bias = False
    actual = h.op.apply(h.inputs[0])
    torch.testing.assert_close(actual, h.projection(h.layer, torch.cat(h.inputs), None))
    assert h.fused.call_args.args[1] is h.layer.weight


def test_collective_failure_is_not_retried(harness):
    h = harness
    h.fused.side_effect = RuntimeError("AGMM collective failed")
    with pytest.raises(RuntimeError, match="AGMM collective failed"):
        h.op.apply(h.inputs[0])
    h.gather.assert_not_called()
    h.layer.quant_method.apply.assert_not_called()


@pytest.mark.parametrize("gate", ["static", "fp8", "bias", "tp", "old_api", "hardware", "lora", "pcp", "dcp"])
def test_static_guards_keep_the_quantized_fallback(harness, gate):
    h = harness
    if gate == "static":
        h.layer.quant_method.quant_method = object()
    elif gate == "fp8":
        h.layer.quant_method.quant_method.act_quant_type = torch.float8_e4m3fn
    elif gate == "bias":
        h.layer.bias = torch.ones(32, dtype=torch.bfloat16)
        h.layer.skip_bias_add = True
    elif gate == "tp":
        h.group.world_size = 16
    elif gate == "lora":
        h.config.lora_config = object()
    elif gate == "pcp":
        h.config.parallel_config.prefill_context_parallel_size = 2
    elif gate == "dcp":
        h.config.parallel_config.decode_context_parallel_size = 2
    with (
        patch.object(
            agmm.SequenceParallelW8A8AllGatherMMOp, "_int8_interface_available", return_value=gate != "old_api"
        ),
        patch.object(
            agmm, "get_current_hardware_profile", return_value=SimpleNamespace(supports=lambda cap: gate != "hardware")
        ),
    ):
        op = agmm.SequenceParallelW8A8AllGatherMMOp(h.layer, KEY)
    assert op._static_reason is not None
    actual, bias = op.apply(h.inputs[0])
    torch.testing.assert_close(actual, h.projection(h.layer, torch.cat(h.inputs), None))
    assert bias is h.layer.bias if gate == "bias" else bias is None
    h.fused.assert_not_called()
    h.gather.assert_called_once()


@pytest.mark.parametrize("has_scales", [True, False])
def test_native_schema_gate(has_scales):
    names = ["x1_scale", "x2_scale", "gather_output", "output_dtype", "comm_mode"] if has_scales else []
    native = SimpleNamespace(
        default=SimpleNamespace(_schema=SimpleNamespace(arguments=[SimpleNamespace(name=n) for n in names]))
    )
    with (
        patch.object(agmm.torch_npu, "npu_all_gather_base_mm", create=True),
        patch.object(agmm.torch.ops, "npu", SimpleNamespace(npu_all_gather_base_mm=native)),
    ):
        assert agmm.SequenceParallelW8A8AllGatherMMOp._int8_interface_available() is has_scales
