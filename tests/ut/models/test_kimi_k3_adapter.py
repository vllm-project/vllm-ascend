# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import CUDAGraphMode

import vllm_ascend.attention.mla_v1 as mla_v1
from vllm_ascend.attention.mla_v1 import AscendMLAImpl
from vllm_ascend.attention.utils import mark_fused_preprocess_weights
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models import quarot_utils
from vllm_ascend.models.kimi_k3 import kimi_k3, kimi_k3_dspark
from vllm_ascend.models.kimi_k3.kimi_k3 import (
    AscendKimiK3MultiModalProjector,
    AscendKimiLinearModel,
)
from vllm_ascend.models.kimi_k3.kimi_k3_dspark import (
    AscendK3DSparkForCausalLM,
    AscendK3DSparkModel,
)
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


@pytest.mark.parametrize("uses_mixed_projection", [False, True])
def test_kimi_kda_marks_only_mixed_qkv_for_gmm_layout(uses_mixed_projection):
    def fake_backend_init(attention, _config, _vllm_config, _prefix):
        nn.Module.__init__(attention)
        attention.uses_mixed_projection = uses_mixed_projection
        attention.in_proj_qkvgfab = nn.Module()

    with patch.object(kimi_k3.AscendKimiK3DeltaAttentionBase, "__init__", new=fake_backend_init):
        attention = kimi_k3.AscendKimiK3DeltaAttention(None, None)

    assert getattr(attention.in_proj_qkvgfab, "_single_group_gmm_nz", False) is uses_mixed_projection


@pytest.mark.parametrize("use_latent_moe", [False, True])
def test_kimi_moe_constructs_routed_gmm_projections(monkeypatch, use_latent_moe):
    def init_linear(layer, input_size, output_size, **kwargs):
        nn.Module.__init__(layer)
        layer.input_size = input_size
        layer.output_size = output_size
        layer.quant_config = kwargs.get("quant_config")

    config = SimpleNamespace(
        hidden_size=128,
        moe_intermediate_size=256,
        num_experts=4,
        num_experts_per_token=2,
        routed_expert_hidden_size=64 if use_latent_moe else None,
        latent_moe_use_norm=False,
        routed_scaling_factor=1.0,
        num_shared_experts=None,
        hidden_act="silu",
        moe_renormalize=True,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
    )
    parallel = SimpleNamespace(enable_eplb=False)
    quant_config = SimpleNamespace(get_name=lambda: "ascend")
    experts = nn.Module()
    experts.moe_config = SimpleNamespace(num_logical_experts=4, num_experts=4, num_local_experts=4)
    factory = MagicMock(return_value=experts)
    output_transform = MagicMock(return_value=nn.Module())
    monkeypatch.setattr(kimi_k3.ReplicatedLinear, "__init__", init_linear)
    monkeypatch.setattr(
        kimi_k3, "GateLinear", lambda input_size, output_size, **kwargs: nn.Linear(input_size, output_size)
    )
    monkeypatch.setattr(kimi_k3, "FusedMoEFactory", factory)
    monkeypatch.setattr(kimi_k3, "AscendKimiRoutedOutputTransform", output_transform)

    moe = kimi_k3.AscendKimiMoE(
        config=config,
        vllm_config=SimpleNamespace(parallel_config=parallel),
        quant_config=quant_config,
    )

    if use_latent_moe:
        down, up = moe.routed_expert_down_proj, moe.routed_expert_up_proj
        for projection in (down, up):
            assert isinstance(projection, kimi_k3.AscendKimiK3RoutedLinear)
            assert projection._single_group_gmm_nz is True
            assert projection.quant_config is quant_config
        assert (down.input_size, down.output_size) == (128, 64)
        assert (up.input_size, up.output_size) == (64, 128)
        output_transform.assert_called_once_with(None, up)
        assert factory.call_args.kwargs["routed_input_transform"] is down
        assert factory.call_args.kwargs["routed_output_transform"] is output_transform.return_value
    else:
        assert moe.routed_expert_down_proj is None
        assert moe.routed_expert_up_proj is None
        assert factory.call_args.kwargs["routed_input_transform"] is None
        assert factory.call_args.kwargs["routed_output_transform"] is None
        output_transform.assert_not_called()


def test_kimi_routed_overlap_uses_the_quantization_scheme_hook():
    activation = torch.empty(3, 8, dtype=torch.bfloat16)
    prepared = object()
    scheme = SimpleNamespace(prepare_input_for_overlap=MagicMock(return_value=prepared))
    projection = SimpleNamespace(quant_method=SimpleNamespace(quant_method=scheme))

    assert kimi_k3.AscendKimiK3RoutedLinear.prepare_moe_overlap_input(projection, activation) is prepared
    scheme.prepare_input_for_overlap.assert_called_once_with(projection, activation)


@pytest.mark.parametrize("runtime_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("nz_layout", [False, True])
def test_kimi_qkv_matmul_uses_model_dispatch(runtime_mode, capturing, nz_layout):
    attention = kimi_k3.AscendKimiK3DeltaAttention.__new__(kimi_k3.AscendKimiK3DeltaAttention)
    nn.Module.__init__(attention)
    inner_method = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    quantized = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
    x_scale = torch.empty(4, 2, 2, dtype=torch.uint8)
    output = torch.randn(4, 192, dtype=torch.bfloat16)
    fallback_output = output.unsqueeze(0) if nz_layout else output
    quant_method = SimpleNamespace(quant_method=inner_method, apply=MagicMock(return_value=fallback_output))
    layer = SimpleNamespace(
        quant_method=quant_method,
        weight=torch.empty((1, 128, 192) if nz_layout else (128, 192), dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty((1, 2, 192, 2) if nz_layout else (2, 192, 2), dtype=torch.uint8),
        _mxfp8_gmm_nz_layout=nz_layout,
    )
    attention.in_proj_qkvgfab = layer
    qkv_input = (quantized, x_scale)

    with (
        patch(
            "vllm_ascend.models.kimi_k3.kimi_k3.get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=runtime_mode),
        ),
        patch("vllm_ascend.models.kimi_k3.kimi_k3.is_forward_context_available", return_value=True),
        patch("vllm_ascend.models.kimi_k3.kimi_k3.torch.npu.is_current_stream_capturing", return_value=capturing),
        patch(
            "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.torch_npu.npu_grouped_matmul", return_value=[output]
        ) as grouped,
        patch.object(inner_method, "apply_single_group_gmm", wraps=inner_method.apply_single_group_gmm) as single_group,
    ):
        actual = attention._matmul_fused_qkv(qkv_input)

    torch.testing.assert_close(actual, output)
    if runtime_mode == CUDAGraphMode.NONE and not capturing:
        single_group.assert_called_once_with(layer, qkv_input)
        quant_method.apply.assert_not_called()
        kwargs = grouped.call_args.kwargs
        assert kwargs["group_list"].tolist() == [4]
        assert kwargs["group_list"].device == quantized.device
        assert kwargs["split_item"] == 2
        assert kwargs["group_type"] == 0
    else:
        grouped.assert_not_called()
        single_group.assert_not_called()
        quant_method.apply.assert_called_once_with(layer, qkv_input, bias=None)


@pytest.mark.parametrize("runtime_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("nz_layout", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_kimi_routed_linear_uses_gmm_only_in_eager(runtime_mode, capturing, nz_layout, prepared):
    layer = kimi_k3.AscendKimiK3RoutedLinear.__new__(kimi_k3.AscendKimiK3RoutedLinear)
    nn.Module.__init__(layer)
    method = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    if prepared:
        x = PreparedLinearInput(x.to(torch.float8_e4m3fn), torch.ones(4, 2, 2, dtype=torch.uint8), x.dtype)
    output = torch.randn(4, 192, dtype=torch.bfloat16)
    fallback_output = output.unsqueeze(0) if nz_layout else output
    quant_method = SimpleNamespace(quant_method=method, apply=MagicMock(return_value=fallback_output))
    layer.quant_method = quant_method
    layer.weight = nn.Parameter(torch.empty((1, 128, 192) if nz_layout else (128, 192)), requires_grad=False)
    layer._mxfp8_gmm_nz_layout = nz_layout
    layer.bias = None
    layer.skip_bias_add = False
    layer.return_bias = True

    with (
        patch(
            "vllm_ascend.models.kimi_k3.kimi_k3.get_forward_context",
            return_value=SimpleNamespace(cudagraph_runtime_mode=runtime_mode),
        ),
        patch("vllm_ascend.models.kimi_k3.kimi_k3.is_forward_context_available", return_value=True),
        patch("vllm_ascend.models.kimi_k3.kimi_k3.torch.npu.is_current_stream_capturing", return_value=capturing),
        patch.object(AscendW8A8MXFP8DynamicLinearMethod, "apply_single_group_gmm", return_value=output) as grouped,
    ):
        actual = layer.forward(x)

    torch.testing.assert_close(actual[0], output)
    assert actual[1] is None
    if runtime_mode == CUDAGraphMode.NONE and not capturing:
        grouped.assert_called_once_with(layer, x)
        quant_method.apply.assert_not_called()
    else:
        grouped.assert_not_called()
        quant_method.apply.assert_called_once_with(layer, x, bias=None)


def test_kimi_routed_nz_fallback_preserves_batched_input_shape():
    method = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    output = torch.randn(1, 4, 192)
    layer = SimpleNamespace(
        _mxfp8_gmm_nz_layout=True,
        quant_method=SimpleNamespace(quant_method=method, apply=MagicMock(return_value=output)),
    )
    with patch("vllm_ascend.models.kimi_k3.kimi_k3.is_forward_context_available", return_value=False):
        actual = kimi_k3.AscendKimiK3RoutedLinear.apply_projection(layer, torch.randn(1, 4, 128))
    assert actual is output


def test_kimi_disabling_mlapo_refreshes_projection_nz_management():
    for fa_quant_layer in (False, True):
        impl = AscendMLAImpl.__new__(AscendMLAImpl)
        impl.enable_mlapo = True
        impl.fa_quant_layer = fa_quant_layer
        impl.support_fp8_attention = True
        scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
        scheme.group_size = 32
        projections = []
        for output_size, input_size in ((128, 256), (192, 64)):
            layer = nn.Module()
            layer.quant_method = SimpleNamespace(quant_method=scheme)
            layer.weight = nn.Parameter(torch.randn(output_size, input_size).to(torch.float8_e4m3fn), False)
            layer.weight_scale = nn.Parameter(
                torch.ones(output_size, input_size // scheme.group_size, dtype=torch.uint8), False
            )
            projections.append(layer)
        impl.fused_qkv_a_proj, impl.q_proj = projections
        mark_fused_preprocess_weights(impl)
        assert impl.fused_qkv_a_proj._fused_preprocess_managed
        with (
            patch.object(kimi_k3.UpstreamKimiMLAAttention, "__init__", lambda self, **kwargs: nn.Module.__init__(self)),
            patch.object(
                kimi_k3.AscendKimiMLAAttention,
                "_attention_layer",
                new_callable=PropertyMock,
                return_value=SimpleNamespace(impl=impl),
            ),
        ):
            kimi_k3.AscendKimiMLAAttention(
                config=SimpleNamespace(),
                hidden_size=256,
                num_heads=2,
                qk_nope_head_dim=64,
                qk_rope_head_dim=32,
                v_head_dim=128,
                q_lora_rank=64,
                kv_lora_rank=32,
                use_output_gate=False,
                use_rope=False,
                disable_mlapo=True,
            )
        assert not impl.enable_mlapo
        assert impl.fused_qkv_a_proj._fused_preprocess_managed == fa_quant_layer
        assert impl.q_proj._fused_preprocess_managed == fa_quant_layer
        with (
            patch("vllm_ascend.utils._should_trans_nz", return_value=True),
            patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt, **kwargs: weight.clone()) as cast,
        ):
            for layer in projections:
                scheme.process_weights_after_loading(layer)
        assert cast.call_count == (0 if fa_quant_layer else 2)


def test_kimi_moe_leaves_routed_input_transform_to_runner():
    moe = kimi_k3.AscendKimiMoE.__new__(kimi_k3.AscendKimiMoE)
    nn.Module.__init__(moe)
    hidden_states = torch.randn(4, 8)
    router_logits = torch.randn(4, 16)
    output = torch.randn(4, 8)
    moe.gate = MagicMock(return_value=(router_logits, None))
    moe.experts = MagicMock(return_value=output)

    result = moe.forward(hidden_states)

    moe.experts.assert_called_once()
    call_kwargs = moe.experts.call_args.kwargs
    torch.testing.assert_close(call_kwargs["hidden_states"], hidden_states)
    torch.testing.assert_close(call_kwargs["router_logits"], router_logits)
    torch.testing.assert_close(result, output)


@pytest.mark.parametrize(
    ("global_tp_size", "is_sequence_parallel", "ep_size", "fine_grained_tp", "should_defer", "latent_overlap"),
    [
        (1, False, 64, True, True, None),
        (1, False, 64, True, True, True),
        (16, True, 64, False, True, None),
        (16, True, 64, False, True, False),
        (16, True, 64, False, True, True),
        (8, False, 64, True, False, None),
        (1, False, 1, True, False, None),
        (1, False, 64, False, False, None),
    ],
    ids=[
        "global-tp1-ep64-local-tp",
        "global-tp1-ep64-local-tp-with-overlap",
        "sequence-parallel",
        "latent-overlap-disabled",
        "latent-overlap-enabled",
        "global-tp8-without-sp",
        "no-ep",
        "no-local-tp",
    ],
)
def test_kimi_moe_defers_add_after_expert_outputs_are_local(
    monkeypatch, global_tp_size, is_sequence_parallel, ep_size, fine_grained_tp, should_defer, latent_overlap
):
    moe = kimi_k3.AscendKimiMoE.__new__(kimi_k3.AscendKimiMoE)
    nn.Module.__init__(moe)
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    shared = torch.ones_like(hidden)
    routed_latent = torch.zeros(2, 4, dtype=hidden.dtype)
    routed = torch.full_like(hidden, 2)
    router_logits = torch.zeros(2, 16)
    moe.gate = MagicMock(return_value=(router_logits, None))
    moe.shared_experts = nn.Identity()
    runner = MagicMock(spec=kimi_k3.AscendMoERunner, return_value=shared + routed)
    if latent_overlap is not None:
        monkeypatch.setattr(type(runner), "_use_latent_moe_overlap", lambda _: latent_overlap, raising=False)
    moe.experts = runner
    runner.moe_config = SimpleNamespace(is_sequence_parallel=is_sequence_parallel, ep_size=ep_size)
    runner.routed_output_transform = nn.Identity()
    runner.router = None
    runner._plain_tail_add = True
    runner._megamoe_shared_expert_fused = False
    runner._get_shared_expert_parallel_mode.return_value = (
        kimi_k3.SharedExpertParallelMode.FINE_GRAINED_TENSOR_PARALLEL
        if fine_grained_tp
        else kimi_k3.SharedExpertParallelMode.TENSOR_PARALLEL
    )
    runner._fused_output_is_reduced = False
    runner._quant_method = SimpleNamespace(has_unpadded_output=False)
    runner.routed_input_transform = SimpleNamespace(output_size=routed_latent.size(-1))
    runner.apply_routed_input_transform.return_value = (routed_latent, hidden)
    runner._maybe_pad_hidden_states.return_value = (routed_latent, None, 8)
    runner._forward_entry = MagicMock(return_value=(shared, routed_latent))
    runner._maybe_reduce_routed_output_before_transform.return_value = (routed_latent, True)
    runner._maybe_reduce_shared_expert_output.return_value = shared
    runner._maybe_apply_routed_scale_to_output.return_value = (shared, routed_latent)
    runner.apply_routed_output_transform.return_value = routed
    monkeypatch.setattr(kimi_k3, "get_tensor_model_parallel_world_size", lambda: global_tp_size)

    result = moe(hidden, defer_shared_add=True)

    if should_defer:
        assert isinstance(result, tuple)
        assert result[0] is shared and result[1] is routed
        layer_name = runner._encode_layer_name.return_value
        if latent_overlap:
            raw_input = runner._forward_entry.call_args.args[0]
            torch.testing.assert_close(raw_input, hidden)
            runner._forward_entry.assert_called_once_with(
                raw_input, router_logits, None, None, layer_name, routed_latent.size(-1)
            )
            runner.apply_routed_input_transform.assert_not_called()
            runner._maybe_pad_hidden_states.assert_not_called()
        else:
            runner._forward_entry.assert_called_once_with(routed_latent, router_logits, hidden, None, layer_name, 0)
        runner._maybe_reduce_routed_output_before_transform.assert_called_once_with(routed_latent, False)
        runner._maybe_reduce_shared_expert_output.assert_called_once_with(shared, True)
        runner.apply_routed_output_transform.assert_called_once_with(routed_latent)
        runner._maybe_reduce_final_output.assert_not_called()
        runner.assert_not_called()
    else:
        runner.assert_called_once()
        torch.testing.assert_close(result, shared + routed)


def test_k3_dspark_reports_draft_attention_causality():
    model = AscendK3DSparkForCausalLM.__new__(AscendK3DSparkForCausalLM)
    nn.Module.__init__(model)
    model.model = SimpleNamespace(layers=[object(), object(), object()])

    model.config = SimpleNamespace(dflash_config={"causal": True})
    assert model.get_draft_attn_causal() == [True, True, True]

    model.config = SimpleNamespace(full_attention_causal=True)
    assert model.get_draft_attn_causal() == [True, True, True]

    model.config = SimpleNamespace()
    assert model.get_draft_attn_causal() == [False, False, False]


def test_k3_dspark_context_writer_splits_fused_mla_cache(monkeypatch):
    model = AscendK3DSparkModel.__new__(AscendK3DSparkModel)
    nn.Module.__init__(model)

    fused_cache = torch.arange(36, dtype=torch.float32).reshape(2, 3, 1, 6)
    attn = SimpleNamespace(
        fused_qkv_a_proj=MagicMock(return_value=(torch.randn(3, 8),)),
        q_lora_rank=2,
        kv_cache=fused_cache,
        impl=SimpleNamespace(
            kv_lora_rank=4,
            _cache_requires_prolog_v3_writer=MagicMock(return_value=False),
            exec_kv_prefill=MagicMock(),
        ),
    )
    model.layers = [SimpleNamespace(self_attn=attn)]
    monkeypatch.setattr(
        "vllm_ascend.models.kimi_k3.kimi_k3_dspark.get_cos_and_sin_mla",
        lambda positions: (torch.ones(3, 2), torch.zeros(3, 2)),
    )

    model.precompute_and_store_context_kv(
        context_states=torch.randn(3, 8),
        context_positions=torch.tensor([0, 1, 2]),
        context_slot_mapping=torch.tensor([0, 1, 2]),
    )

    cache = attn.impl.exec_kv_prefill.call_args.args[3]
    assert isinstance(cache, tuple)
    assert cache[0].shape == (2, 3, 1, 4)
    assert cache[1].shape == (2, 3, 1, 2)
    assert cache[0].untyped_storage() is fused_cache.untyped_storage()
    assert cache[1].untyped_storage() is fused_cache.untyped_storage()
    torch.testing.assert_close(cache[0], fused_cache[..., :4])
    torch.testing.assert_close(cache[1], fused_cache[..., 4:])


def test_k3_dspark_profiles_context_projection_before_kv_allocation(monkeypatch):
    projection = MagicMock(return_value=(torch.zeros(32, 8),))
    attn = SimpleNamespace(
        fused_qkv_a_proj=projection,
        q_lora_rank=2,
        impl=SimpleNamespace(kv_lora_rank=4, exec_kv_prefill=MagicMock()),
    )
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    context = torch.ones(32, 4)
    monkeypatch.setattr(kimi_k3_dspark, "get_cos_and_sin_mla", lambda positions: (None, None))
    AscendK3DSparkModel.precompute_and_store_context_kv(model, context, torch.arange(32))
    projection.assert_called_once_with(context)
    attn.impl.exec_kv_prefill.assert_not_called()


def _make_component_major_strided_cache() -> tuple[torch.Tensor, torch.Tensor]:
    backing = torch.empty(14, dtype=torch.float32)
    nope = torch.as_strided(backing, size=(2, 2, 1, 2), stride=(6, 2, 2, 1), storage_offset=0)
    rope = torch.as_strided(backing, size=(2, 2, 1, 1), stride=(6, 1, 1, 1), storage_offset=2)
    return nope, rope


def _make_token_fused_cache() -> torch.Tensor:
    return torch.arange(2 * 2 * 1 * 3, dtype=torch.float32).reshape(2, 2, 1, 3)


@pytest.mark.parametrize("cache_factory", [_make_component_major_strided_cache, _make_token_fused_cache])
def test_k3_dspark_context_writer_routes_strided_caches_to_prolog_v3(monkeypatch, cache_factory):
    model = AscendK3DSparkModel.__new__(AscendK3DSparkModel)
    nn.Module.__init__(model)
    original_cache = cache_factory()
    prolog = MagicMock()
    fused_qkv_a_proj = MagicMock()
    route_gate = MagicMock(return_value=True)
    attn = SimpleNamespace(
        fused_qkv_a_proj=fused_qkv_a_proj,
        q_lora_rank=2,
        kv_cache=original_cache,
        impl=SimpleNamespace(
            kv_lora_rank=2,
            _cache_requires_prolog_v3_writer=route_gate,
            exec_context_kv_prolog_v3=prolog,
            exec_kv_prefill=MagicMock(),
        ),
    )
    model.layers = [SimpleNamespace(self_attn=attn)]
    context_states = torch.randn(4, 8)
    monkeypatch.setattr(
        "vllm_ascend.models.kimi_k3.kimi_k3_dspark.get_cos_and_sin_mla",
        lambda positions: (torch.ones(4, 1, 1, 1), torch.zeros(4, 1, 1, 1)),
    )

    model.precompute_and_store_context_kv(
        context_states=context_states,
        context_positions=torch.arange(4),
        context_slot_mapping=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    )

    normalized_cache = route_gate.call_args.args[0]
    assert isinstance(normalized_cache, tuple)
    if isinstance(original_cache, torch.Tensor):
        torch.testing.assert_close(normalized_cache[0], original_cache[..., :2])
        torch.testing.assert_close(normalized_cache[1], original_cache[..., 2:])
        assert normalized_cache[0].untyped_storage() is original_cache.untyped_storage()
        assert normalized_cache[1].untyped_storage() is original_cache.untyped_storage()
    assert prolog.call_count == 1
    assert prolog.call_args.args[0] is context_states
    assert prolog.call_args.args[3] is normalized_cache
    assert prolog.call_args.args[4].dtype is torch.int32
    assert fused_qkv_a_proj.call_count == 0
    attn.impl.exec_kv_prefill.assert_not_called()


@pytest.mark.parametrize("cache_factory", [_make_component_major_strided_cache, _make_token_fused_cache])
def test_k3_dspark_prolog_v3_context_writer_uses_pa_bsnd_and_strided_caches(monkeypatch, cache_factory):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.use_flashmla = False
    impl.use_mla_rope = True
    impl.fa_quant_layer = False
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 2
    impl.qk_rope_head_dim = 1
    impl.mlapo_W_UK_T = torch.empty(1, 2, 2)
    impl.q_a_layernorm = SimpleNamespace(
        weight=torch.ones(2),
        variance_epsilon=1e-5,
    )
    impl.kv_a_layernorm = SimpleNamespace(
        weight=torch.ones(2),
        variance_epsilon=1e-6,
    )
    impl._prepare_prolog_v3_weights = lambda: {
        "quant_type": None,
        "weight_dq": object(),
        "weight_dkv_kr": object(),
        "weight_uq_qr": object(),
        "weight_uk": object(),
    }
    cache = cache_factory()
    if isinstance(cache, torch.Tensor):
        cache = (cache[..., :2], cache[..., 2:])
    calls = []

    def fake_prolog(**kwargs):
        calls.append(kwargs)

    legacy = MagicMock()
    monkeypatch.setattr(mla_v1.torch_npu, "npu_mla_prolog_v3", fake_prolog)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_kv_rmsnorm_rope_cache", legacy)
    context_states = torch.randn(4, 8)
    cos = torch.ones(4, 1, 1, 1)
    sin = torch.zeros(4, 1, 1, 1)

    impl.exec_context_kv_prolog_v3(
        context_states,
        cos,
        sin,
        cache,
        torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    )

    assert len(calls) == 1
    legacy.assert_not_called()
    assert calls[0]["cache_mode"] == "PA_BSND"
    assert calls[0]["tile_size"] == 128
    assert calls[0]["kv_cache"] is cache[0]
    assert calls[0]["kr_cache"] is cache[1]
    assert calls[0]["cache_index"].dtype is torch.int64
    assert calls[0]["rope_cos"].shape == (4, 1)
    assert calls[0]["rope_sin"].shape == (4, 1)
    assert calls[0]["weight_quant_mode"] == 0
    assert calls[0]["kv_cache_quant_mode"] == 0


def test_k3_dspark_prolog_v3_prepares_native_weights_without_mutating_source(monkeypatch):
    impl = AscendMLAImpl.__new__(AscendMLAImpl)
    impl.q_lora_rank = 2
    impl.q_a_layernorm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-5)
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-6)
    fused = nn.Module()
    fused.quant_method = SimpleNamespace(quant_method=None)
    fused.weight = nn.Parameter(torch.arange(20, dtype=torch.float32).reshape(5, 4), False)
    q_proj = nn.Module()
    q_proj.quant_method = SimpleNamespace(quant_method=None)
    q_proj.weight = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2), False)
    impl.fused_qkv_a_proj = fused
    impl.q_proj = q_proj
    impl.mlapo_W_UK_T = torch.empty(1, 2, 2)
    monkeypatch.setattr(mla_v1.torch_npu, "npu_format_cast", lambda tensor, _: tensor)

    prepared = impl._prepare_prolog_v3_weights()

    assert prepared["quant_type"] is None
    assert prepared["weight_dq"].shape == (4, 2)
    assert prepared["weight_dkv_kr"].shape == (4, 3)
    assert prepared["weight_uq_qr"].shape == (2, 3)
    assert fused.weight.shape == (5, 4)
    assert q_proj.weight.shape == (3, 2)


def test_kimi_mixed_kda_gate_weights_use_upstream_packed_loader(monkeypatch):
    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        is_moe=False,
        is_linear_attn=True,
        dsa_config=None,
        linear_attn_config={},
        q_lora_rank=None,
        num_hidden_layers=1,
        num_nextn_predict_layers=0,
    )
    model.n_redundant_experts = 0
    loaded_calls = []

    def recorder(param_name, shard_id_positional):
        def weight_loader(param, loaded_weight, *args, **kwargs):
            shard_id = kwargs.pop("loaded_shard_id", None)
            if shard_id_positional and args:
                shard_id = args[0]
            loaded_calls.append((param_name, loaded_weight.flatten()[0].item(), shard_id))

        return weight_loader

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.fused_bfg_proj = nn.Module()
    packed_weight = nn.Parameter(torch.empty(6, 4))
    packed_weight.weight_loader = recorder("layers.0.self_attn.fused_bfg_proj.weight", True)
    layer.self_attn.fused_bfg_proj.register_parameter("weight", packed_weight)
    f_a_weight = nn.Parameter(torch.empty(1))
    f_a_weight.weight_loader = recorder("layers.0.self_attn.fused_bfg_proj.f_a_weight", False)
    layer.self_attn.fused_bfg_proj.register_parameter("f_a_weight", f_a_weight)
    f_b_weight = nn.Parameter(torch.empty(1))
    f_b_weight.weight_loader = recorder("layers.0.self_attn.fused_bfg_proj.f_b_weight", False)
    layer.self_attn.fused_bfg_proj.register_parameter("f_b_weight", f_b_weight)
    layer.router = nn.Linear(4, 1, bias=False)
    layer.router.weight.weight_loader = recorder("layers.0.router.weight", False)
    layer.self_attn.o_proj = nn.Module()
    o_proj_weight = nn.Parameter(torch.empty(1))
    o_proj_weight.weight_loader = recorder("layers.0.self_attn.o_proj.weight", False)
    layer.self_attn.o_proj.register_parameter("weight", o_proj_weight)
    model.layers = nn.ModuleList([layer])

    source_weights = [
        ("layers.0.router.weight", torch.full((1, 4), 0.5)),
        ("layers.0.self_attn.g_proj.weight", torch.full((1,), 1.0)),
        ("layers.0.self_attn.f_a_proj.weight", torch.full((1,), 2.0)),
        ("layers.0.self_attn.f_b_proj.weight", torch.full((1,), 3.0)),
        ("layers.0.self_attn.b_proj.weight", torch.full((1,), 4.0)),
        ("layers.0.self_attn.o_proj.weight", torch.full((1,), 5.0)),
    ]

    loaded = model.load_weights(iter(source_weights))

    assert [name for name, _, _ in loaded_calls] == [
        "layers.0.router.weight",
        "layers.0.self_attn.fused_bfg_proj.weight",
        "layers.0.self_attn.fused_bfg_proj.f_a_weight",
        "layers.0.self_attn.fused_bfg_proj.f_b_weight",
        "layers.0.self_attn.fused_bfg_proj.weight",
        "layers.0.self_attn.o_proj.weight",
    ]
    assert [loaded_weight for _, loaded_weight, _ in loaded_calls] == [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert [shard_id for _, _, shard_id in loaded_calls[1:5]] == [2, None, None, 0]
    assert loaded == {
        "layers.0.self_attn.fused_bfg_proj.weight",
        "layers.0.self_attn.fused_bfg_proj.f_a_weight",
        "layers.0.self_attn.fused_bfg_proj.f_b_weight",
        "layers.0.router.weight",
        "layers.0.self_attn.o_proj.weight",
    }


def test_kimi_model_declares_fused_bfg_checkpoint_mapping():
    assert AscendKimiLinearModel.packed_modules_mapping["fused_bfg_proj"] == [
        "b_proj",
        "f_a_proj",
        "g_proj",
    ]


def test_kimi_dense_mlp_gathers_and_scatters_sequence_shards(monkeypatch):
    mlp = kimi_k3.AscendKimiMLP.__new__(kimi_k3.AscendKimiMLP)
    nn.Module.__init__(mlp)
    mlp.use_sequence_parallel = True
    calls = []

    def fake_all_gather(hidden_states):
        calls.append(("gather", hidden_states.clone()))
        return torch.cat((hidden_states, hidden_states + 10), dim=0)

    def fake_mlp_forward(_self, hidden_states):
        calls.append(("mlp", hidden_states.clone()))
        return hidden_states + 1

    def fake_reduce_scatter(hidden_states):
        calls.append(("reduce_scatter", hidden_states.clone()))
        return hidden_states.chunk(2, dim=0)[0]

    monkeypatch.setattr(kimi_k3, "sp_all_gather", fake_all_gather)
    monkeypatch.setattr(kimi_k3, "sp_reduce_scatter", fake_reduce_scatter)
    monkeypatch.setattr(kimi_k3.KimiMLP, "forward", fake_mlp_forward)

    output = mlp(torch.tensor([[1.0], [2.0]]))

    assert [name for name, _ in calls] == ["gather", "mlp", "reduce_scatter"]
    torch.testing.assert_close(calls[1][1], torch.tensor([[1.0], [2.0], [11.0], [12.0]]))
    torch.testing.assert_close(output, torch.tensor([[2.0], [3.0]]))


@pytest.mark.parametrize(
    "localtp,prefills,decodes,mode,run_fused",
    [
        (False, 1, 0, CUDAGraphMode.NONE, True),
        (False, 0, 1, CUDAGraphMode.NONE, True),
        (False, 1, 1, CUDAGraphMode.NONE, False),
        (True, 0, 0, CUDAGraphMode.FULL, True),
        (True, 0, 0, CUDAGraphMode.PIECEWISE, False),
    ],
)
def test_kimi_o_proj_dispatch(monkeypatch, localtp, prefills, decodes, mode, run_fused):
    weight, activation, out = (torch.empty(1) for _ in range(3))
    native = MagicMock(return_value=out)
    context = SimpleNamespace(
        cudagraph_runtime_mode=mode,
        attn_metadata={
            "prefill": SimpleNamespace(num_prefills=prefills, num_decodes=0),
            "decode": SimpleNamespace(num_prefills=0, num_decodes=decodes),
        },
    )
    monkeypatch.setattr(torch.ops._C_ascend, "kimi_mm_reducescatter", native, raising=False)
    monkeypatch.setattr(kimi_k3, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(kimi_k3, "get_forward_context", lambda: context)

    result = kimi_k3._kimi_o_proj(
        SimpleNamespace(weight=weight), "hccl", activation, out, localtp=localtp, localtp_decode_graph=localtp
    )

    workspace_id = kimi_k3._KIMI_OPROJ_WORKSPACE_ID
    if run_fused:
        assert result is out
        native.assert_called_once_with(weight, "hccl", activation, out, workspace_id=workspace_id)
    else:
        assert result is None
        native.assert_called_once_with(weight, "hccl", workspace_id=workspace_id)


@pytest.mark.parametrize("localtp", [False, True], ids=["sp", "localtp"])
def test_kimi_o_proj_binds_the_layout_group(monkeypatch, localtp):
    def make_group(name, size):
        backend = SimpleNamespace(get_hccl_comm_name=MagicMock(return_value=name))
        return SimpleNamespace(
            world_size=size,
            rank_in_group=size - 1,
            device_group=SimpleNamespace(_get_backend=MagicMock(return_value=backend)),
        )

    tp_group, otp_group = make_group("tp", 4), make_group("otp", 8)
    get_tp_group = MagicMock(return_value=tp_group)
    monkeypatch.setattr(kimi_k3, "get_tp_group", get_tp_group)
    monkeypatch.setattr(kimi_k3, "is_950", lambda: True)
    projection = SimpleNamespace(
        custom_op=SimpleNamespace(requires_input_exchange=True, comm_group=otp_group) if localtp else None,
        quant_method=kimi_k3.UnquantizedLinearMethod(),
        skip_bias_add=False,
        return_bias=True,
        prefix="model.layers.0.self_attn.o_proj",
        input_is_parallel=True,
        reduce_results=True,
        input_size_per_partition=4,
    )
    decoder = SimpleNamespace(self_attn=SimpleNamespace(o_proj=projection), use_sequence_parallel=True)

    owns_sp_rs = kimi_k3.AscendKimiDecoderLayer._configure_o_proj(decoder, CUDAGraphMode.FULL_DECODE_ONLY)

    op = projection.custom_op
    assert owns_sp_rs == (not localtp)
    assert op.comm_group is (otp_group if localtp else tp_group)
    assert op.hcom == ("otp" if localtp else "tp")
    assert op.requires_input_exchange is localtp
    op.comm_group.device_group._get_backend.assert_called_once_with(torch.device("npu"))
    (tp_group if localtp else otp_group).device_group._get_backend.assert_not_called()


@pytest.mark.parametrize("fused_o_proj", [False, True])
@pytest.mark.parametrize("block_boundary", [False, True])
def test_kimi_attention_residual_stays_sequence_sharded(monkeypatch, fused_o_proj, block_boundary):
    class IdentityAttention(nn.Module):
        def forward(self, *, hidden_states, positions):
            del positions
            return hidden_states.chunk(2, dim=0)[0] if fused_o_proj else hidden_states

    layer = kimi_k3.AscendKimiDecoderLayer.__new__(kimi_k3.AscendKimiDecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = True
    layer.o_proj_owns_sp_rs = fused_o_proj
    layer.prev_valid_blocks = 0
    layer.is_block_write_layer = block_boundary
    layer.block_write_idx = 0
    # The main-contract fused path reads the norm/proj weights directly, so use
    # weight-bearing stand-ins rather than opaque sentinels.
    layer.input_layernorm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-5)
    layer.post_attention_layernorm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-5)
    layer.mlp = nn.Identity()
    layer.self_attention_res_proj = SimpleNamespace(weight=torch.ones(1, 2))
    layer.self_attention_res_norm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-5)
    layer.mlp_res_proj = SimpleNamespace(weight=torch.ones(1, 2))
    layer.mlp_res_norm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-5)
    layer.self_attn = IdentityAttention()

    collective_shapes = []

    def fake_all_gather(hidden_states):
        collective_shapes.append(("gather", hidden_states.shape))
        return torch.cat((hidden_states, hidden_states), dim=0)

    def fake_reduce_scatter(hidden_states):
        collective_shapes.append(("reduce_scatter", hidden_states.shape))
        return hidden_states.chunk(2, dim=0)[0]

    monkeypatch.setattr(kimi_k3, "sp_all_gather", fake_all_gather)
    monkeypatch.setattr(kimi_k3, "sp_reduce_scatter", fake_reduce_scatter)
    layer.prepare_attn_residual = MethodType(lambda self, prefix, bank, **kwargs: (prefix, prefix, prefix), layer)

    def fake_fused(prefix, addend, bank, *_args, **_kwargs):
        assert prefix.shape == (bank.shape[0], bank.shape[2])
        assert addend is None or addend.shape == prefix.shape
        raw = prefix if addend is None else prefix + addend
        return raw, raw, raw

    monkeypatch.setattr(torch.ops._C_ascend, "attn_res_fwd", fake_fused, raising=False)

    hidden_states = torch.arange(4, dtype=torch.float32).view(2, 2)
    block_residual = torch.zeros(2, 1, 2)
    _, returned_residual, output = layer.forward_attn_residual(
        positions=torch.arange(3),
        hidden_states=hidden_states,
        block_residual=block_residual,
        prefix_delta=None,
    )
    assert output.shape == torch.Size([2, 2])
    torch.testing.assert_close(output, hidden_states if block_boundary else hidden_states * 2)

    expected_collectives = [("gather", torch.Size([2, 2]))]
    if not fused_o_proj:
        expected_collectives.append(("reduce_scatter", torch.Size([3, 2])))
    assert collective_shapes == expected_collectives
    assert returned_residual.shape == torch.Size([2, 1, 2])


def test_kimi_model_allocates_attention_residual_after_sp_shard(monkeypatch):
    class RecordingLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.residual_shape = None

        def prepare_attn_residual(self, prefix, bank, addend=None, **kwargs):
            raw = prefix if addend is None else prefix + addend
            return raw, raw, raw

        def forward(self, *, positions, hidden_states, residual, **kwargs):
            self.residual_shape = residual.shape
            return hidden_states, residual, None

    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(attn_res_block_size=12)
    model.start_layer = 0
    model.end_layer = 1
    layer = RecordingLayer()
    model.layers = nn.ModuleList([layer])
    model.use_sequence_parallel = True
    model.aux_hidden_state_layers = set()
    model.output_attn_res_proj = SimpleNamespace(weight=torch.ones(1, 2))
    model.output_attn_res_norm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-5)
    model._maybe_add_hidden_state = MethodType(
        lambda self, states, *_args: states,
        model,
    )

    monkeypatch.setattr(
        kimi_k3,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        kimi_k3,
        "sp_shard",
        lambda hidden_states: torch.nn.functional.pad(hidden_states, (0, 0, 0, 1))[:2],
    )
    monkeypatch.setattr(
        kimi_k3,
        "sp_all_gather",
        lambda hidden_states: torch.cat((hidden_states, hidden_states), dim=0),
    )
    monkeypatch.setattr(kimi_k3, "_use_attn_res_prefill_cache", lambda: False)

    def fake_fused(prefix, addend, *_args, **_kwargs):
        raw = prefix if addend is None else prefix + addend
        return raw, raw, raw

    monkeypatch.setattr(torch.ops._C_ascend, "attn_res_fwd", fake_fused, raising=False)

    output = model(
        input_ids=None,
        positions=torch.arange(3),
        intermediate_tensors=None,
        inputs_embeds=torch.arange(6, dtype=torch.float32).view(3, 2),
    )

    assert layer.residual_shape == torch.Size([2, 1, 2])
    assert output.shape == torch.Size([3, 2])


@pytest.mark.parametrize(
    ("device_type", "use_sequence_parallel", "should_defer"),
    [
        (AscendDeviceType.A2, False, False),
        (AscendDeviceType.A3, True, True),
        (AscendDeviceType.A3, False, True),
        (AscendDeviceType.A5, False, True),
    ],
    ids=["a2-no-sp", "a3-sp", "a3-no-sp", "a5-no-sp"],
)
def test_kimi_model_passes_deferred_add_to_next_layer(monkeypatch, device_type, use_sequence_parallel, should_defer):
    class RecordingLayer(nn.Module):
        def __init__(self, *, is_first):
            super().__init__()
            self.is_first = is_first

        def forward(self, *, positions, hidden_states, residual, prefix_delta, defer_shared_add):
            if self.is_first:
                assert defer_shared_add is should_defer
                assert prefix_delta is None
                return hidden, residual, (shared, routed) if should_defer else shared + routed
            assert not defer_shared_add
            if should_defer:
                assert prefix_delta[0] is shared and prefix_delta[1] is routed
            else:
                torch.testing.assert_close(prefix_delta, shared + routed, rtol=0, atol=0)
            return hidden_states, residual, shared + routed

    hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
    shared, routed = torch.ones_like(hidden), torch.full_like(hidden, 2)
    npu_input = MagicMock(wraps=hidden, dtype=hidden.dtype, device=SimpleNamespace(type="npu"))
    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(attn_res_block_size=1)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = nn.ModuleList([RecordingLayer(is_first=True), RecordingLayer(is_first=False)])
    model.use_sequence_parallel = use_sequence_parallel
    model.aux_hidden_state_layers = set()
    model.dspark_aux_capture_materialized = False
    model.output_attn_res_proj = SimpleNamespace(weight=torch.ones(1, 4))
    model.output_attn_res_norm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-5)
    model._maybe_add_hidden_state = lambda states, *_args: states

    monkeypatch.setattr(kimi_k3, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(
        kimi_k3,
        "get_ascend_config",
        lambda: MagicMock(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
    )
    monkeypatch.setattr(kimi_k3, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(kimi_k3, "sp_shard", lambda hidden_states: hidden_states)
    monkeypatch.setattr(kimi_k3, "sp_all_gather", lambda hidden_states: hidden_states)
    monkeypatch.setattr(torch.ops._C_ascend, "attn_res_fwd_with_expert_add", MagicMock(), raising=False)
    monkeypatch.setattr(
        torch.ops._C_ascend, "attn_res_fwd", lambda prefix, delta, *_args: (prefix + delta, None, None), raising=False
    )

    output = model(input_ids=None, positions=torch.arange(2), intermediate_tensors=None, inputs_embeds=npu_input)

    torch.testing.assert_close(output, hidden + (shared + routed), rtol=0, atol=0)


def test_kimi_model_selects_materialized_or_raw_dspark_aux_stream(monkeypatch):
    class RecordingLayer(nn.Module):  # type: ignore[no-redef]
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.prev_valid_blocks = layer_idx
            self.self_attention_res_proj = SimpleNamespace(weight=torch.ones(1, 1))
            self.self_attention_res_norm = SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-5)

        def forward(self, *, positions, hidden_states, residual, prefix_delta=None, **kwargs):
            del positions
            return hidden_states + 10, residual, torch.full_like(hidden_states, 5)

    expected_materialized = torch.tensor([[1016.0]])
    expected_raw = torch.tensor([[16.0]])

    monkeypatch.setattr(kimi_k3, "_use_attn_res_prefill_cache", lambda: False)

    def fake_fused(prefix, addend, *_args, **kwargs):
        raw = prefix if addend is None else prefix + addend
        if kwargs.get("return_materialized"):
            # A distinct marker keeps the materialized tap distinguishable from
            # the raw prefix tap selected by the other mode.
            return raw, raw, raw + 1000
        return raw, raw, raw

    monkeypatch.setattr(torch.ops._C_ascend, "attn_res_fwd", fake_fused, raising=False)
    monkeypatch.setattr(
        kimi_k3,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(attn_res_block_size=1)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = nn.ModuleList([RecordingLayer(0), RecordingLayer(1)])
    model.use_sequence_parallel = False
    model.output_attn_res_proj = SimpleNamespace(weight=torch.ones(1, 1))
    model.output_attn_res_norm = SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-5)
    model._set_aux_hidden_state_layers((1,))

    model.dspark_aux_capture_materialized = True
    _, materialized_aux = model(
        input_ids=None,
        positions=torch.tensor([0]),
        intermediate_tensors=None,
        inputs_embeds=torch.tensor([[1.0]]),
    )
    torch.testing.assert_close(materialized_aux[0], expected_materialized)

    model.dspark_aux_capture_materialized = False
    _, raw_aux = model(
        input_ids=None,
        positions=torch.tensor([0]),
        intermediate_tensors=None,
        inputs_embeds=torch.tensor([[1.0]]),
    )
    torch.testing.assert_close(raw_aux[0], expected_raw)


def test_projector_applies_optional_modelslim_rotation():
    class ScaleLinear(nn.Module):
        def forward(self, hidden_states):
            return hidden_states * 2, None

    projector = AscendKimiK3MultiModalProjector.__new__(AscendKimiK3MultiModalProjector)
    nn.Module.__init__(projector)
    image_features = torch.tensor([[1.0, 2.0]])

    with patch.object(
        kimi_k3.KimiK25MultiModalProjector,
        "forward",
        lambda self, hidden_states: hidden_states,
    ):
        projector.rot_proj = ScaleLinear()
        torch.testing.assert_close(
            projector(image_features),
            image_features * 2,
        )
        projector.rot_proj = None
        torch.testing.assert_close(projector(image_features), image_features)


@pytest.mark.parametrize("lmhead_tp", [False, True])
def test_k3_dspark_post_process_rotates_projection_and_target_boundaries(tmp_path, monkeypatch, lmhead_tp):
    monkeypatch.setattr(quarot_utils, "lmhead_tp_enable", lambda: lmhead_tp)
    model = AscendK3DSparkForCausalLM.__new__(AscendK3DSparkForCausalLM)
    nn.Module.__init__(model)
    model._owns_embed_tokens = False
    model.model = nn.Module()
    model.model.context_proj = nn.Linear(4, 2, bias=False)
    model.model.context_norm = nn.LayerNorm(2)
    model.model.embed_tokens = nn.Linear(2, 3, bias=False)
    model.lm_head = nn.Linear(2, 3, bias=False)
    model.rotation_path = tmp_path / "rotation.safetensors"
    model.target_model_path = tmp_path

    # A non-symmetric rotation distinguishes projection R from vocabulary R.T.
    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    embed_weight = torch.arange(6, dtype=torch.float32).view(3, 2)
    head_weight = embed_weight + 10
    save_file({"global_rotation": rotation}, model.rotation_path)
    save_file(
        {
            "language_model.model.embed_tokens.weight": embed_weight,
            "language_model.lm_head.weight": head_weight,
        },
        tmp_path / "model.safetensors",
    )
    projection = torch.arange(8, dtype=torch.float32).view(2, 4)
    norm_weight = torch.tensor([2.0, 3.0])

    # Draft loading stays unrotated; post-processing uses the target configuration.
    model.load_weights(
        iter(
            [
                ("context_proj.weight", projection),
                ("context_norm.weight", norm_weight),
            ]
        )
    )

    torch.testing.assert_close(model.model.context_proj.weight, projection)

    prefixes = []

    def vocab_layer(vocab_size, hidden_size, params_dtype, *, prefix):
        prefixes.append(prefix)
        layer = nn.Linear(hidden_size, vocab_size, bias=False, dtype=params_dtype)
        layer.quant_method = SimpleNamespace(process_weights_after_loading=lambda layer: None)
        return layer

    monkeypatch.setattr("vllm_ascend.models.quarot_utils.VocabParallelEmbedding", vocab_layer)
    monkeypatch.setattr("vllm_ascend.models.quarot_utils.ParallelLMHead", vocab_layer)
    config = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path), hf_text_config=SimpleNamespace(vocab_size=3, hidden_size=2)),
        quant_config=SimpleNamespace(
            quant_description={"optional": {"quarot": {"rotation_map": {"global_rotation": "rotation.safetensors"}}}}
        ),
    )
    model.post_process(config)
    assert prefixes == ["", "lm_head" if lmhead_tp else ""]

    torch.testing.assert_close(
        model.model.context_proj.weight,
        projection @ torch.block_diag(rotation, rotation),
    )
    torch.testing.assert_close(model.model.context_norm.weight, norm_weight)
    torch.testing.assert_close(model.model.embed_tokens.weight, embed_weight @ rotation.T)
    torch.testing.assert_close(model.lm_head.weight, head_weight @ rotation.T)
    assert model.has_own_embed_tokens
    assert model.has_own_lm_head


def test_k3_dspark_embed_input_ids_merges_multimodal_embeddings():
    model = AscendK3DSparkForCausalLM.__new__(AscendK3DSparkForCausalLM)
    nn.Module.__init__(model)
    model.model = SimpleNamespace(
        embed_input_ids=nn.Embedding.from_pretrained(torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]])),
    )
    input_ids = torch.tensor([1, 999, 2])
    is_multimodal = torch.tensor([False, True, False])
    image_embedding = torch.tensor([[9.0, 10.0]])

    output = model.embed_input_ids(
        input_ids,
        multimodal_embeddings=(image_embedding,),
        is_multimodal=is_multimodal,
    )

    torch.testing.assert_close(
        output,
        torch.tensor(
            [
                [1.0, 2.0],
                [9.0, 10.0],
                [3.0, 4.0],
            ]
        ),
    )


def test_k3_dspark_pp_mapper_keeps_frozen_embed_but_drops_heads(monkeypatch):
    from vllm.models.kimi_k3.nvidia.dspark_mla import K3DSparkForCausalLM as UpstreamK3DSpark

    loader = MagicMock()
    monkeypatch.setattr(kimi_k3_dspark, "AutoWeightsLoader", lambda model: loader)
    model = AscendK3DSparkForCausalLM.__new__(AscendK3DSparkForCausalLM)
    nn.Module.__init__(model)
    model._owns_embed_tokens = True
    model.load_weights([])
    pp_mapper = loader.load_weights.call_args.kwargs["mapper"]
    upstream_mapper = UpstreamK3DSpark.hf_to_vllm_mapper

    # The frozen embedding copy must survive on PP stages that cannot alias
    # the target's stage-0 embedding.
    assert pp_mapper._map_name("embed_tokens.weight") == "model.embed_tokens.weight"
    assert upstream_mapper._map_name("embed_tokens.weight") is None

    # Everything else matches upstream: heads stay dropped, layers keep the
    # model. prefix and the stacked projections map identically.
    for name in ("lm_head.weight", "confidence_head.weight"):
        assert pp_mapper._map_name(name) is None
        assert upstream_mapper._map_name(name) is None
    for name in (
        "layers.0.self_attn.q_a_proj.weight",
        "layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "layers.0.mlp.gate_proj.weight",
        "context_proj.weight",
    ):
        assert pp_mapper._map_name(name) == upstream_mapper._map_name(name)


def test_kimi_lm_initializes_specialized_decode(monkeypatch):
    from vllm.models.kimi_k3.amd.specialized_decode import runtime

    sentinel = object()
    seen = {}

    def fake_specialized_decode_config(vllm_config):
        seen["vllm_config"] = vllm_config
        return sentinel

    class DummyKimiLinearModel:
        layers: list = []

        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(runtime, "specialized_decode_config", fake_specialized_decode_config)
    monkeypatch.setattr(kimi_k3, "AscendKimiLinearModel", DummyKimiLinearModel)
    monkeypatch.setattr(kimi_k3, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False))
    monkeypatch.setattr(kimi_k3, "LogitsProcessor", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(
        kimi_k3.AscendKimiLinearForCausalLM,
        "set_moe_parameters",
        lambda self: None,
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(vocab_size=16, hidden_size=8, logit_scale=1.0)),
        quant_config=None,
    )
    model = kimi_k3.AscendKimiLinearForCausalLM(vllm_config=vllm_config)

    # The inherited forward/compute_logits read these hooks, so they must exist.
    assert seen["vllm_config"] is vllm_config
    assert model.specialized_decode_config is sentinel
    assert model.specialized_decode is None


def test_kimi_lm_uses_ascend_hybrid_model_state():
    from vllm_ascend.models.kimi_k3.model_state import AscendKimiModelState

    model = kimi_k3.AscendKimiLinearForCausalLM.__new__(kimi_k3.AscendKimiLinearForCausalLM)

    # Upstream points at the ROCm state, whose attention metadata is invalid on NPU.
    assert model.get_model_state_cls() is AscendKimiModelState


def test_kimi_model_forwards_specialized_decode_step(monkeypatch):
    seen = {}
    step = object()

    def fake_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None, step=None, **kwargs):
        seen["step"] = step
        return inputs_embeds

    monkeypatch.setattr(kimi_k3.UpstreamKimiLinearModel, "forward", fake_forward)

    model = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(attn_res_block_size=None)

    inputs_embeds = torch.zeros(1, 2)
    # Upstream passes step as the fifth positional argument.
    output = model(None, torch.tensor([0]), None, inputs_embeds, step)

    assert seen["step"] is step
    assert output is inputs_embeds


def test_kimi_mla_attention_kv_cache_is_assignable():
    attn = kimi_k3.AscendKimiMLAAttention.__new__(kimi_k3.AscendKimiMLAAttention)
    nn.Module.__init__(attn)
    inner = SimpleNamespace(kv_cache=torch.zeros(3))
    attn.mla_attn = SimpleNamespace(mla_attn=inner)

    replacement = torch.tensor([])
    # Upstream clear_layer_kv_caches() detaches the cache by assignment.
    attn.kv_cache = replacement

    assert inner.kv_cache is replacement
