from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu  # noqa: F401 -- registers torch.npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.lora.quant_moe import (
    QuantMoELoRAImpl,
    _apply_moe_activation,
    quant_apply_mlp_with_moe_lora,
    register_quant_moe_lora_impl,
    validate_quant_moe_lora_activation_input,
)
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.quantization.quant_type import QuantType

QUANT_MOE = "vllm_ascend.lora.quant_moe"
MOE_MLP = "vllm_ascend.ops.fused_moe.moe_mlp"


def _make_input(**overrides) -> MoEMlpComputeInput:
    values = dict(
        hidden_states=torch.randn(2, 4, dtype=torch.bfloat16),
        group_list=torch.tensor([1, 1], dtype=torch.int64),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=MoEWeights(
            w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
            w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
            w1_scale=[torch.ones(1, 6)],
            w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
        ),
        quant=MoEQuantParams(quant_type=QuantType.W8A8),
        fusion=True,
        activation="silu",
        expanded_row_idx=torch.tensor([0, 1], dtype=torch.int32),
        topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        lora_context=SimpleNamespace(use_ep=False),
    )
    values.update(overrides)
    return MoEMlpComputeInput(**values)


@pytest.mark.parametrize(
    ("comm_type", "mlp_input"),
    [
        (MoECommType.ALLGATHER, _make_input()),
        (
            MoECommType.ALLTOALL,
            _make_input(
                expanded_row_idx=None,
                topk_ids=None,
                lora_context=SimpleNamespace(use_ep=True),
            ),
        ),
    ],
)
def test_dynamic_int8_lora_injects_at_float_boundaries(comm_type, mlp_input) -> None:
    quantized_input = torch.ones(2, 4, dtype=torch.int8)
    input_scale = torch.ones(2)
    gate_up_out = torch.randn(2, 6, dtype=torch.bfloat16)
    activated = torch.randn(2, 3, dtype=torch.bfloat16)
    quantized_activated = torch.ones(2, 3, dtype=torch.int8)
    activated_scale = torch.ones(2)
    down_out = torch.randn(2, 4, dtype=torch.bfloat16)
    routing = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    event = object()
    stream = Mock(record_event=Mock(return_value=event))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            side_effect=[(quantized_input, input_scale), (quantized_activated, activated_scale)],
        ) as dynamic_quant,
        patch(
            f"{QUANT_MOE}.torch_npu.npu_grouped_matmul",
            return_value=[gate_up_out],
            create=True,
        ) as gmm1,
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out) as gmm2,
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_allgather", return_value=routing) as recover_allgather,
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_all2all", return_value=routing) as recover_all2all,
        patch(f"{QUANT_MOE}.moe_lora_apply_w13") as apply_w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2") as apply_w2,
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = comm_type
        output, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    assert output is down_out
    assert output_event is event
    assert dynamic_quant.call_count == 2
    assert dynamic_quant.call_args_list[0].kwargs["hidden_states"] is mlp_input.hidden_states
    assert dynamic_quant.call_args_list[1].kwargs["hidden_states"] is activated
    assert gmm1.call_args.kwargs["x"][0] is quantized_input
    assert gmm2.call_args.kwargs["hidden_states"] is quantized_activated
    if comm_type == MoECommType.ALLGATHER:
        recover_allgather.assert_called_once_with(
            mlp_input.lora_context,
            mlp_input.expanded_row_idx,
            mlp_input.topk_ids,
        )
        recover_all2all.assert_not_called()
    else:
        recover_all2all.assert_called_once_with(
            mlp_input.lora_context,
            group_list=mlp_input.group_list,
        )
        recover_allgather.assert_not_called()
    apply_w13.assert_called_once_with(
        mlp_input.lora_context,
        gate_up_out=gate_up_out,
        hidden_states=mlp_input.hidden_states,
        lora_routing=routing,
    )
    apply_w2.assert_called_once_with(
        mlp_input.lora_context,
        down_out=down_out,
        silu_out=activated,
        lora_routing=routing,
    )


def test_dynamic_int8_lora_reads_weights_from_layer_via_quant_method() -> None:
    mlp_input = _make_input(layer=SimpleNamespace())
    quant_method = Mock()
    quant_method.get_mlp_weights.return_value = MoEWeights(
        w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
        w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
        w1_scale=[torch.ones(1, 6)],
        w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
    )
    quantized_input = torch.ones(2, 4, dtype=torch.int8)
    input_scale = torch.ones(2)
    gate_up_out = torch.randn(2, 6, dtype=torch.bfloat16)
    activated = torch.randn(2, 3, dtype=torch.bfloat16)
    quantized_activated = torch.ones(2, 3, dtype=torch.int8)
    activated_scale = torch.ones(2)
    down_out = torch.randn(2, 4, dtype=torch.bfloat16)
    routing = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    event = object()
    stream = Mock(record_event=Mock(return_value=event))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            side_effect=[(quantized_input, input_scale), (quantized_activated, activated_scale)],
        ),
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", return_value=[gate_up_out], create=True),
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out),
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_allgather", return_value=routing),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13"),
        patch(f"{QUANT_MOE}.moe_lora_apply_w2"),
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        output, output_event = quant_apply_mlp_with_moe_lora(
            mlp_compute_input=mlp_input,
            quant_method=quant_method,
        )

    assert output is down_out
    assert output_event is event
    quant_method.get_mlp_weights.assert_called_once_with(mlp_input.layer)


@pytest.mark.parametrize(
    ("comm_type", "enable_eplb", "message"),
    [
        (MoECommType.FUSED_MC2, False, "AllGather TP"),
        (MoECommType.ALLGATHER, True, "EPLB"),
    ],
)
def test_dynamic_int8_lora_rejects_unsupported_modes(comm_type, enable_eplb, message) -> None:
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=enable_eplb))
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch(f"{QUANT_MOE}.get_current_vllm_config_or_none", return_value=vllm_config),
    ):
        extra_ctx.moe_comm_type = comm_type
        with pytest.raises(NotImplementedError, match=message):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=_make_input())


def test_dynamic_int8_all2all_lora_handles_empty_ep_rank() -> None:
    lora_context = SimpleNamespace(
        use_ep=True,
        split_lora_indices=torch.tensor([0]),
        permuted_lora_indices=torch.tensor([0]),
        exchanged_lora_indices=torch.empty((0,), dtype=torch.long),
    )
    mlp_input = _make_input(
        hidden_states=torch.empty(0, 4, dtype=torch.bfloat16),
        group_list=torch.zeros(2, dtype=torch.int64),
        expanded_row_idx=None,
        topk_ids=None,
        lora_context=lora_context,
    )
    event = object()
    stream = SimpleNamespace(record_event=Mock(return_value=event))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(DeviceOperator, "npu_dynamic_quant") as dynamic_quant,
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLTOALL
        output, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    assert output is mlp_input.hidden_states
    assert output_event is event
    stream.record_event.assert_called_once_with()
    dynamic_quant.assert_not_called()
    assert not hasattr(lora_context, "split_lora_indices")
    assert not hasattr(lora_context, "permuted_lora_indices")
    assert not hasattr(lora_context, "exchanged_lora_indices")


def test_registered_backend_requires_float_input() -> None:
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    validate_quant_moe_lora_activation_input(
        quant_type=QuantType.W8A8,
        hidden_states=hidden_states,
        dynamic_scale=None,
    )
    with pytest.raises(NotImplementedError, match="unquantized activations"):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W8A8,
            hidden_states=hidden_states.to(torch.int8),
            dynamic_scale=torch.ones(2),
        )


def test_unregistered_quantized_moe_lora_fails_fast() -> None:
    with pytest.raises(NotImplementedError, match="no implementation registered"):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W4A16,
            hidden_states=torch.randn(2, 4),
            dynamic_scale=None,
        )


def test_duplicate_quant_moe_lora_registration_is_rejected() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_quant_moe_lora_impl(QuantType.W8A8)
        def _duplicate(_mlp_compute_input):
            raise AssertionError("duplicate registration must fail before apply is stored")


def test_validate_skips_when_backend_has_no_activation_check() -> None:
    impl = QuantMoELoRAImpl(apply=lambda *_args, **_kwargs: (torch.empty(0), None), validate_activation_input=None)
    with patch(f"{QUANT_MOE}._get_quant_moe_lora_impl", return_value=impl):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W8A8,
            hidden_states=torch.ones(1, 2, dtype=torch.int8),
            dynamic_scale=torch.ones(1),
        )


def test_dynamic_int8_lora_rejects_quantized_routed_activations() -> None:
    mlp_input = _make_input(
        hidden_states=torch.ones(2, 4, dtype=torch.int8),
        dynamic_scale=torch.ones(2),
    )
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises(AssertionError, match="BF16/FP16"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


def test_dynamic_int8_lora_requires_allgather_routing_metadata() -> None:
    mlp_input = _make_input(expanded_row_idx=None, topk_ids=None)
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises(AssertionError, match="expanded_row_idx"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


@pytest.mark.parametrize(
    ("weight_overrides", "message"),
    [
        ({"w1_scale_bias": torch.ones(1)}, "fused scale-bias"),
        ({"w1_offset": torch.ones(1)}, "antiquant offsets"),
        ({"w1_scale": None}, "weight scales"),
        (
            {
                "w1": [
                    torch.ones(1, 4, 6, dtype=torch.int8),
                    torch.ones(1, 4, 6, dtype=torch.int8),
                ]
            },
            "per-expert tensor lists",
        ),
    ],
)
def test_dynamic_int8_lora_rejects_unsupported_weight_layout(weight_overrides, message) -> None:
    weights_kwargs = dict(
        w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
        w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
        w1_scale=[torch.ones(1, 6)],
        w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
    )
    weights_kwargs.update(weight_overrides)
    mlp_input = _make_input(weights=MoEWeights(**weights_kwargs))
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises((NotImplementedError, AssertionError), match=message):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


def test_dynamic_int8_lora_applies_topk_scales_before_down_proj() -> None:
    activated = torch.ones(2, 3, dtype=torch.bfloat16)
    topk_scales = torch.tensor([[2.0], [3.0]], dtype=torch.bfloat16)
    mlp_input = _make_input(topk_scales=topk_scales)
    routing = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    stream = Mock(record_event=Mock(return_value=object()))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            side_effect=[
                (torch.ones(2, 4, dtype=torch.int8), torch.ones(2)),
                (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
            ],
        ),
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", return_value=[torch.randn(2, 6)], create=True),
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=torch.randn(2, 4)),
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_allgather", return_value=routing),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13"),
        patch(f"{QUANT_MOE}.moe_lora_apply_w2"),
        patch(
            f"{MOE_MLP}.get_ascend_config",
            return_value=SimpleNamespace(multistream_overlap_shared_expert=True),
        ),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    torch.testing.assert_close(activated, torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=torch.bfloat16))


def test_apply_moe_activation_dispatches_known_kernels() -> None:
    gate_up = torch.randn(2, 6)
    with patch("vllm_ascend.ops.activation.AscendSwigluOAIAndMul.swiglu_oai_forward", return_value="oai") as oai:
        assert _apply_moe_activation(gate_up, MoEActivation.SWIGLUOAI, 0.0, 1.0, 0.0) == "oai"
        oai.assert_called_once_with(gate_up)
    with patch(
        f"{QUANT_MOE}.torch_npu.npu_clipped_swiglu",
        return_value="uninterleave",
        create=True,
    ) as clipped:
        assert _apply_moe_activation(gate_up, "swigluoai_uninterleave", 4.0, 1.5, 0.2) == "uninterleave"
        clipped.assert_called_once()
    with patch("vllm_ascend.ops.activation.AscendSwigluStepAndMul.swiglustep_forward", return_value="step") as step:
        assert _apply_moe_activation(gate_up, MoEActivation.SWIGLUSTEP, 0.0, 1.0, 0.0) == "step"
        assert step.call_args.kwargs["limit"] == 7.0

    gelu_out = _apply_moe_activation(torch.ones(2, 4), MoEActivation.GELU, 0.0, 1.0, 0.0)
    assert gelu_out.shape == (2, 2)
    tanh_out = _apply_moe_activation(torch.ones(2, 4), MoEActivation.GELU_TANH, 0.0, 1.0, 0.0)
    assert tanh_out.shape == (2, 2)

    clamped = torch.tensor([[10.0, 10.0, -10.0, 10.0]])
    with patch(f"{QUANT_MOE}.torch_npu.npu_swiglu", side_effect=lambda x: x, create=True) as swiglu:
        out = _apply_moe_activation(clamped, "silu", 2.0, 1.0, 0.0)
    swiglu.assert_called_once()
    torch.testing.assert_close(out, torch.tensor([[2.0, 2.0, -2.0, 2.0]]))


def test_mc2_comm_type_is_unsupported() -> None:
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.MC2
        with pytest.raises(NotImplementedError, match="AllGather TP"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=_make_input())


def _make_w4a8_input(**overrides) -> MoEMlpComputeInput:
    overrides.setdefault("layer", SimpleNamespace())
    return _make_input(quant=MoEQuantParams(quant_type=QuantType.W4A8, is_per_channel_weight=True), **overrides)


def _make_w4a8_method(**weight_overrides) -> Mock:
    weights = {
        "w1": [torch.ones(1, 4, 3, dtype=torch.int32)],
        "w2": [torch.ones(1, 3, 2, dtype=torch.int32)],
        "w1_scale": [torch.ones(1, 6)],
        "w2_scale": [torch.ones(1, 4)],
        "w1_scale_bias": [torch.ones(1, 6)],
        "w2_scale_bias": [torch.ones(1, 4)],
        **weight_overrides,
    }
    qm = Mock()
    qm.get_mlp_weights.return_value = MoEWeights(**weights)
    qm.get_mlp_group_list.return_value = (torch.tensor([1, 1], dtype=torch.int64), 1)
    return qm


@contextmanager
def _patch_quant_moe_runtime(*, overlap: bool, activation=None):
    quantized = [(torch.ones(2, width, dtype=torch.int8), torch.ones(2)) for width in (4, 3)]
    gate_up = torch.randn(2, 6, dtype=torch.bfloat16)
    act, down = torch.randn(2, 3, dtype=torch.bfloat16), torch.randn(2, 4, dtype=torch.bfloat16)
    routing, event = (torch.tensor([0, 1]), torch.tensor([0, 1])), object()
    stream = Mock(record_event=Mock(return_value=event))
    config = SimpleNamespace(multistream_overlap_shared_expert=overlap)
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
        patch.object(DeviceOperator, "npu_dynamic_quant", side_effect=quantized) as dq,
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", side_effect=[[gate_up], [down]], create=True) as gmm,
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down) as gmm2,
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=act, side_effect=activation),
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_allgather", return_value=routing),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13") as w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2") as w2,
        patch(f"{MOE_MLP}.get_ascend_config", return_value=config),
        patch(f"{MOE_MLP}.torch.npu.current_stream", return_value=stream) as current_stream,
    ):
        yield SimpleNamespace(
            gate_up=gate_up, act=act, down=down, routing=routing, event=event, dq=dq, gmm=gmm, w13=w13, w2=w2
        )
        gmm2.assert_not_called()
        if not overlap:
            current_stream.assert_not_called()


def _check_empty_rank(qm, dtype):
    ctx = SimpleNamespace(use_ep=True, gathered_lora_indices=torch.tensor([0]))
    empty = _make_w4a8_input(hidden_states=torch.empty(0, 4, dtype=dtype), lora_context=ctx)
    with _patch_quant_moe_runtime(overlap=False) as rt:
        out, event = quant_apply_mlp_with_moe_lora(mlp_compute_input=empty, quant_method=qm)
    assert out.shape == (0, 4) and out.dtype == torch.bfloat16
    assert event is None and rt.dq.call_count == 0 and not hasattr(ctx, "gathered_lora_indices")
    rt.gmm.assert_not_called()


def test_w4a8_lora_boundaries_situ_and_method_apply() -> None:
    mlp_input, qm = _make_w4a8_input(), _make_w4a8_method()
    with _patch_quant_moe_runtime(overlap=True) as rt:
        output, out_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input, quant_method=qm)
    assert output is rt.down and out_event is rt.event and rt.dq.call_count == 2
    w, gmm1, gmm2 = qm.get_mlp_weights.return_value, rt.gmm.call_args_list[0].kwargs, rt.gmm.call_args_list[1].kwargs
    assert gmm1["weight"] is w.w1 and gmm1["bias"] is w.w1_scale_bias and gmm1["scale"][0].shape == (1, 1, 6)
    assert gmm2["weight"] is w.w2 and gmm2["bias"] is w.w2_scale_bias and gmm2["scale"][0].shape == (1, 4)
    rt.w13.assert_called_once_with(
        mlp_input.lora_context, gate_up_out=rt.gate_up, hidden_states=mlp_input.hidden_states, lora_routing=rt.routing
    )
    rt.w2.assert_called_once_with(mlp_input.lora_context, down_out=rt.down, silu_out=rt.act, lora_routing=rt.routing)

    # Empty EP rank resets indices and honors multistream_overlap_shared_expert=False.
    _check_empty_rank(qm, torch.bfloat16)

    # SITU activation and AscendW4A8DynamicFusedMoEMethod.apply lora_context forwarding.
    gate_up = torch.randn(2, 8)
    g, u = gate_up.chunk(2, dim=-1)
    torch.testing.assert_close(
        _apply_moe_activation(
            gate_up, MoEActivation.SITU, 0.0, 1.0, 0.0, activation_situ_beta=4.0, activation_situ_linear_beta=25.0
        ),
        (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(u / 25.0)),
    )
    from vllm_ascend.quantization.methods.w4a8.w4a8 import AscendW4A8DynamicFusedMoEMethod

    method = AscendW4A8DynamicFusedMoEMethod.__new__(AscendW4A8DynamicFusedMoEMethod)
    method.use_expert_weight_list, method.is_per_channel_weight = False, True
    sentinel_ctx, comm = object(), Mock(fused_experts=Mock(return_value="done"))
    layer = SimpleNamespace(
        ascend_expert_map=None,
        global_redundant_expert_num=0,
        ascend_mc2_mask=None,
        apply_router_weight_on_input=False,
        ascend_pertoken_scale=None,
        activation="silu",
        _ascend_moe_lora_context=sentinel_ctx,
    )
    with (
        patch("vllm_ascend.quantization.methods.w4a8.w4a8._EXTRA_CTX", SimpleNamespace(moe_comm_method=comm)),
        patch("vllm_ascend.quantization.methods.w4a8.w4a8.build_fused_experts_input", return_value="built") as build,
    ):
        assert (
            method.apply(cast(Any, layer), torch.randn(2, 4), torch.ones(2, 1), torch.zeros(2, 1), None, None) == "done"
        )
    assert build.call_args.kwargs["lora_context"] is sentinel_ctx


@pytest.mark.parametrize(
    ("mlp_input", "quant_method", "exc", "match"),
    [
        (
            _make_input(
                quant=MoEQuantParams(quant_type=QuantType.W4A8, is_per_channel_weight=False), layer=SimpleNamespace()
            ),
            _make_w4a8_method(),
            ValueError,
            "per-channel",
        ),
        (_make_w4a8_input(), None, NotImplementedError, "quantization method"),
        (_make_w4a8_input(layer=None), _make_w4a8_method(), AssertionError, "routed-expert layer"),
        (
            _make_w4a8_input(),
            _make_w4a8_method(w1=[torch.ones(1, 4, 3, dtype=torch.int32)] * 2),
            NotImplementedError,
            "per-expert tensor lists",
        ),
    ],
)
def test_w4a8_lora_rejects_invalid_inputs(mlp_input, quant_method, exc, match) -> None:
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
        pytest.raises(exc, match=match),
    ):
        quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input, quant_method=quant_method)


def test_w4a8_lora_uses_bf16_gmm_boundaries_for_fp16_inputs_and_empty_rank() -> None:
    mlp_input = _make_w4a8_input(hidden_states=torch.randn(2, 4, dtype=torch.float16))
    qm = _make_w4a8_method()

    def _gmm_overflow_fp16(**kwargs):
        # 65536 is representable in BF16 but overflows FP16 to +inf.
        val, cols = (65536.0, 6) if kwargs["weight"] is qm.get_mlp_weights.return_value.w1 else (1.5, 4)
        return [torch.full((2, cols), val, dtype=kwargs["output_dtype"])]

    seen_act_dtypes: list[torch.dtype] = []

    def _capture_act(gate_up, *_args, **_kwargs):
        seen_act_dtypes.append(gate_up.dtype)
        assert not torch.isinf(gate_up).any() and not torch.isnan(gate_up).any()
        return torch.ones((2, 3), dtype=gate_up.dtype)

    with _patch_quant_moe_runtime(overlap=False, activation=_capture_act) as rt:
        gmm = rt.gmm
        gmm.side_effect = _gmm_overflow_fp16
        output, _ = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input, quant_method=qm)

    assert gmm.call_count == 2
    assert gmm.call_args_list[0].kwargs["output_dtype"] == torch.bfloat16
    assert gmm.call_args_list[1].kwargs["output_dtype"] == torch.bfloat16
    assert seen_act_dtypes == [torch.bfloat16]
    assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()

    _check_empty_rank(qm, torch.float16)
