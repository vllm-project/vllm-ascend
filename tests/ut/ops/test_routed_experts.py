# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router import router_factory
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
from vllm.model_executor.models.gpt_oss import GptOssRoutedExperts
from vllm.model_executor.models.transformers.moe import TransformersMoERunner, TransformersMoEState

import vllm_ascend.ops.fused_moe.routed_experts as routed_experts_module
from vllm_ascend import utils as ascend_utils
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops.fused_moe import fused_moe as fused_moe_module
from vllm_ascend.ops.fused_moe import prepare_finalize as pf
from vllm_ascend.ops.fused_moe.pluggable import AscendGptOssRoutedExperts, AscendTransformersMoERunner
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, EplbExpertTensorList
from vllm_ascend.ops.fused_moe.router import eplb_router
from vllm_ascend.ops.fused_moe.router import fused_topk_router as routers
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.ops.fused_moe.router.pluggable import (
    AscendBiasRouter,
    AscendCustomRouter,
    AscendGroupedRouter,
    AscendTopKRouter,
    AscendZeroExpertRouter,
)
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import empty_like_preserving_npu_format


class _FakeNpuTensor:
    """Minimal NPU tensor stub for CPU-only unit tests."""

    def __init__(
        self,
        shape,
        npu_format,
        *,
        dtype=torch.float16,
        storage_offset=0,
        stride=None,
    ):
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.layout = torch.strided
        self.device = torch.device("npu")
        self.npu_format = npu_format
        self._storage_offset = storage_offset
        self._stride = stride or torch.empty(shape).stride()

    def size(self):
        return self.shape

    def storage_offset(self):
        return self._storage_offset

    def stride(self):
        return self._stride


def _routed_experts(weight_views):
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    routed_experts.local_num_experts = 2
    routed_experts.quant_method = SimpleNamespace(
        get_eplb_weight_views=lambda layer: weight_views,
    )
    return routed_experts


def test_get_expert_weights_flattens_layout_aware_views():
    weights = [torch.randn(2, 3, 4), torch.randn(2, 5)]

    views = list(_routed_experts(weights).get_expert_weights())

    assert [view.shape for view in views] == [torch.Size([2, 12]), torch.Size([2, 5])]
    assert views[0].untyped_storage().data_ptr() == weights[0].untyped_storage().data_ptr()


def test_get_expert_weights_preserves_independent_expert_tensors():
    expert_tensors = [torch.randn(3, 4), torch.randn(3, 4)]

    views = list(_routed_experts([expert_tensors]).get_expert_weights())

    assert len(views) == 1
    assert isinstance(views[0], EplbExpertTensorList)
    assert views[0].shape == torch.Size([2, 3, 4])
    assert all(actual is expected for actual, expected in zip(views[0], expert_tensors))

    buffer = torch.empty_like(views[0])
    assert isinstance(buffer, EplbExpertTensorList)
    assert buffer.shape == views[0].shape
    assert all(tensor.storage_offset() == 0 for tensor in buffer)


def test_eplb_expert_tensor_list_supports_upstream_uint8_contract():
    # vLLM main registers expert weights via
    # `w.view(torch.uint8) if w.element_size() == 1 else w` (interfaces.py,
    # #61786); the per-expert container must satisfy that contract.
    expert_tensors = [
        torch.ones(3, 4, dtype=torch.int8),
        torch.ones(3, 4, dtype=torch.int8),
    ]
    weights = EplbExpertTensorList(expert_tensors)

    assert weights.element_size() == 1

    viewed = weights.view(torch.uint8)
    assert isinstance(viewed, EplbExpertTensorList)
    assert all(tensor.dtype == torch.uint8 for tensor in viewed)
    assert all(
        actual.untyped_storage().data_ptr() == expected.untyped_storage().data_ptr()
        for actual, expected in zip(viewed, expert_tensors)
    )

    registered = [w.view(torch.uint8) if w.element_size() == 1 else w for w in [weights, torch.randn(2, 5)]]
    assert isinstance(registered[0], EplbExpertTensorList)
    assert all(tensor.dtype == torch.uint8 for tensor in registered[0])
    assert registered[1].dtype == torch.float32

    buffer = torch.empty_like(registered[0])
    assert isinstance(buffer, EplbExpertTensorList)
    assert all(tensor.dtype == torch.uint8 for tensor in buffer)


def test_expert_weight_views_keep_the_cast_they_were_built_with():
    """FRACTAL_NZ is not one layout, so a view carries the cast behind it.

    Whatever rebuilds these weights elsewhere has to repeat that cast, and the
    Gloo receive buffers inherit it from here.
    """
    spec = NzCastSpec(customize_dtype=torch.float8_e4m3fn)
    expert_tensors = [torch.ones(3, 4, dtype=torch.int8), torch.ones(3, 4, dtype=torch.int8)]
    declared = EplbExpertTensorList(expert_tensors, spec)

    views = list(_routed_experts([declared, torch.randn(2, 5)]).get_expert_weights())

    assert views[0].nz_cast_spec is spec
    # The uint8 reinterpretation upstream registers weights through, and the
    # buffer allocation, both have to keep it.
    assert views[0].view(torch.uint8).nz_cast_spec is spec
    assert torch.empty_like(views[0]).nz_cast_spec is spec
    # A stacked view declares no cast.
    assert not hasattr(views[1], "nz_cast_spec")


def test_undeclared_expert_tensor_lists_still_become_eplb_containers():
    """Most quant methods cast without parameters and declare nothing."""
    expert_tensors = [torch.ones(3, 4, dtype=torch.int8), torch.ones(3, 4, dtype=torch.int8)]

    views = list(_routed_experts([expert_tensors]).get_expert_weights())

    assert isinstance(views[0], EplbExpertTensorList)
    assert views[0].nz_cast_spec is None


@pytest.mark.parametrize(
    "dtype,npu_formats",
    [
        pytest.param(torch.float16, (29, 50), id="nz-float-weight"),
        pytest.param(torch.float16, (2, 2), id="nd-float-weight"),
        pytest.param(torch.int8, (29, 50), id="nz-int8-weight"),
        pytest.param(torch.int32, (29, 50), id="nz-packed-weight"),
        pytest.param(torch.int64, (2, 2), id="nd-integer-scale"),
    ],
)
def test_eplb_expert_buffers_preserve_each_source_npu_format(monkeypatch, dtype, npu_formats):
    sources = EplbExpertTensorList(_FakeNpuTensor((3, 4), fmt, dtype=dtype) for fmt in npu_formats)
    format_queries = []
    allocations = []

    def fake_get_npu_format(tensor):
        format_queries.append(tensor)
        return tensor.npu_format

    def fake_empty_with_format(**kwargs):
        allocations.append(kwargs)
        # The CPU tensor stands in for the allocated NPU tensor.
        return torch.empty(kwargs["size"], dtype=kwargs["dtype"])

    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "get_npu_format",
        fake_get_npu_format,
        raising=False,
    )
    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "empty_with_format",
        fake_empty_with_format,
        raising=False,
    )

    buffers = torch.empty_like(sources)

    assert isinstance(buffers, EplbExpertTensorList)
    assert [buffer.shape for buffer in buffers] == [
        torch.Size((3, 4)),
        torch.Size((3, 4)),
    ]
    assert all(buffer.dtype == dtype and not buffer.requires_grad for buffer in buffers)
    assert format_queries == list(sources)
    assert allocations == [
        {
            "size": torch.Size((3, 4)),
            "dtype": dtype,
            "layout": torch.strided,
            "device": torch.device("npu"),
            "acl_format": fmt,
        }
        for fmt in npu_formats
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"dtype": torch.float32}, id="changed-dtype"),
        pytest.param({"device": 0}, id="changed-device"),
        pytest.param(
            {"memory_format": torch.contiguous_format},
            id="changed-memory-format",
        ),
        pytest.param({"requires_grad": True}, id="requires-grad"),
    ],
)
def test_eplb_expert_buffer_rejects_property_overrides(kwargs):
    sources = EplbExpertTensorList([_FakeNpuTensor((3, 4), 50)])

    with pytest.raises(TypeError):
        torch.empty_like(sources, **kwargs)


def test_eplb_expert_buffer_rejects_nonzero_storage_offset(monkeypatch):
    source = _FakeNpuTensor((3, 4), 50, storage_offset=1)

    def fail_empty_with_format(**kwargs):
        raise AssertionError("empty_with_format must not be called")

    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "empty_with_format",
        fail_empty_with_format,
        raising=False,
    )

    with pytest.raises(AssertionError, match="storage_offset=1"):
        empty_like_preserving_npu_format(
            source,
        )


def test_eplb_expert_buffer_rejects_stride_mismatch(monkeypatch):
    source = _FakeNpuTensor((3, 4), 50)

    def fake_get_npu_format(tensor):
        return tensor.npu_format

    def fake_empty_with_format(**kwargs):
        del kwargs
        return torch.empty((4, 3)).t()

    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "get_npu_format",
        fake_get_npu_format,
        raising=False,
    )
    monkeypatch.setattr(
        routed_experts_module.torch_npu,
        "empty_with_format",
        fake_empty_with_format,
        raising=False,
    )

    with pytest.raises(AssertionError, match="source=.*buffer="):
        empty_like_preserving_npu_format(
            source,
        )


def test_get_expert_weights_rejects_unsupported_quantization():
    with pytest.raises(NotImplementedError, match="weight views are not defined"):
        list(_routed_experts([]).get_expert_weights())


def test_get_expert_weights_rejects_missing_weight_view_contract():
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    routed_experts.local_num_experts = 2
    routed_experts.quant_method = SimpleNamespace()

    with pytest.raises(NotImplementedError, match="must implement get_eplb_weight_views"):
        list(routed_experts.get_expert_weights())


def test_get_expert_weights_rejects_non_expert_first_dimension():
    with pytest.raises(ValueError, match="first dimension"):
        list(_routed_experts([torch.randn(3, 4)]).get_expert_weights())


def test_get_expert_weights_rejects_wrong_expert_tensor_list_length():
    with pytest.raises(ValueError, match="must contain local_num_experts"):
        list(_routed_experts([[torch.randn(3, 4)]]).get_expert_weights())


def test_get_expert_weights_rejects_non_contiguous_view():
    with pytest.raises(ValueError, match="flattenable without a copy"):
        list(_routed_experts([torch.randn(2, 3, 4).transpose(1, 2)]).get_expert_weights())


def test_ascend_expert_map_uses_upstream_placement():
    routed_experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    upstream_map = torch.tensor([0, 1], dtype=torch.int32)
    routed_experts.quant_method = SimpleNamespace(moe_kernel=None)
    object.__setattr__(routed_experts, "_expert_map", upstream_map)

    assert routed_experts.ascend_expert_map is upstream_map


def _make_owner_routed_layer(monkeypatch, *, num_experts=8, top_k=1, max_tokens=2, apply_weight_on_input=False):
    layer = AscendRoutedExperts.__new__(AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.quant_method = SimpleNamespace(
        quant_method=SimpleNamespace(quant_type=QuantType.W4A8),
        apply=lambda **kw: SimpleNamespace(routed_out=kw["x"]),
    )
    layer.moe_config = SimpleNamespace(is_sequence_parallel=False, num_experts=num_experts)
    layer.router = routers.AscendFusedTopKRouter(
        top_k=top_k, global_num_experts=num_experts, scoring_func="sqrtsoftplus"
    )
    layer.apply_router_weight_on_input = apply_weight_on_input
    layer.enable_npugraph_ex_static_kernel = layer.mix_placement = layer.return_with_event = False
    prepare = pf.PrepareAndFinalizeWithAllGather.__new__(pf.PrepareAndFinalizeWithAllGather)
    monkeypatch.setattr(prepare, "can_use_flat_ep", lambda: True)
    method = routed_experts_module.AllGatherCommImpl.__new__(routed_experts_module.AllGatherCommImpl)
    method.prepare_finalize = prepare
    method.finalize = lambda **kw: kw["hidden_states"]
    monkeypatch.setattr(
        routed_experts_module,
        "_EXTRA_CTX",
        SimpleNamespace(
            moe_comm_type=MoECommType.ALLGATHER,
            in_profile_run=False,
            is_draft_model=False,
            max_tokens_across_dp=max_tokens,
        ),
    )
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))
    return layer, method


@pytest.mark.parametrize(
    "max_tokens,force_lb,apply_w,expected",
    [(777, False, False, True), (0, False, False, False), (777, True, False, False), (777, False, True, False)],
)
def test_owner_routing_guards(monkeypatch, max_tokens, force_lb, apply_w, expected):
    layer, method = _make_owner_routed_layer(
        monkeypatch, num_experts=384, top_k=6, max_tokens=max_tokens, apply_weight_on_input=apply_w
    )
    assert layer._can_route_on_owner(method, force_lb) == expected


def test_owner_native_routes_skip_global_id_gather(monkeypatch):
    router = routers.AscendFusedTopKRouter(
        top_k=2,
        global_num_experts=8,
        scoring_func="sqrtsoftplus",
        tid2eid=torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32),
        bias_vl=torch.arange(8, dtype=torch.float32),
    )
    prepare_ids = Mock(side_effect=AssertionError("unexpected ID gather"))
    monkeypatch.setattr(router, "_prepare_routing_input_ids", prepare_ids)
    monkeypatch.setattr(routers, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: False))
    logits, ids = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 10, torch.tensor([1, -1, 2], dtype=torch.int32)
    expected = routers.select_deepseek_v4_vision_experts(
        logits, ids.long().clamp_min(0), router.tid2eid, router.bias_vl, None, 2, True
    )
    weights, selected = router._compute_native_routing(
        torch.empty(3, 5120), logits, torch.int32, input_ids=ids, input_ids_are_local=True
    )
    assert torch.equal(weights, expected[0]) and torch.equal(selected, expected[1].int())
    prepare_ids.assert_not_called()


def test_owner_producer_refreshes_shared_routing_ids(monkeypatch):
    layer, method = _make_owner_routed_layer(monkeypatch)
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace())
    monkeypatch.setattr(routed_experts_module, "get_moe_comm_method", lambda *a: method)
    monkeypatch.setattr(
        method.prepare_finalize,
        "prepare_owner_routes",
        lambda x, w, i: (x.repeat(8, 1), w.repeat(8, 1), i.repeat(8, 1), torch.ones(16)),
    )
    layer.router.routing_input_ids_buffer = torch.zeros(16, dtype=torch.int64)
    layer.router.is_routing_input_ids_producer = True
    monkeypatch.setattr(
        layer.router,
        "_compute_native_routing",
        lambda *a, **kw: (torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32)),
    )
    refresh_ids = Mock()
    monkeypatch.setattr(layer.router, "_prepare_routing_input_ids", refresh_ids)
    ids = torch.tensor([3, 4])
    layer.forward_impl(hidden_states=torch.ones(2, 64), router_logits=torch.zeros(2, 8), input_ids=ids)
    refresh_ids.assert_called_once_with(ids, 16)


@pytest.fixture
def _oot_moe_config(monkeypatch):
    saved_registry = op_registry_oot.copy()
    try:
        op_registry_oot.clear()
        monkeypatch.setattr(ascend_utils, "_ASCEND_CUSTOMOP_IS_REIGISTERED", False)
        monkeypatch.setattr(router_factory, "current_platform", SimpleNamespace(is_cpu=lambda: False))
        monkeypatch.setattr("vllm_ascend.logger.configure_ascend_file_logging", lambda *_args, **_kwargs: None)
        monkeypatch.setattr("vllm_ascend.logger.configure_ascend_logging", lambda *_args, **_kwargs: None)
        config = VllmConfig()
        with set_current_vllm_config(config):
            ascend_utils.register_ascend_customop(config)
            yield config
    finally:
        op_registry_oot.clear()
        op_registry_oot.update(saved_registry)


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, AscendTopKRouter),
        ({"use_grouped_topk": True, "num_expert_group": 2, "topk_group": 1}, AscendGroupedRouter),
        ({"e_score_correction_bias": torch.zeros(8)}, AscendBiasRouter),
        (
            {"custom_routing_function": lambda **_: (torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.int32))},
            AscendCustomRouter,
        ),
        (
            {
                "zero_expert_type": "identity",
                "num_logical_experts": 8,
                "e_score_correction_bias": torch.zeros(8),
            },
            AscendZeroExpertRouter,
        ),
    ],
)
def test_upstream_factory_selects_ascend_routers(_oot_moe_config, kwargs, expected):
    assert issubclass(FusedMoERouter, PluggableLayer)
    assert FusedMoEFactory.__module__ == "vllm.model_executor.layers.fused_moe.layer"
    router = router_factory.create_fused_moe_router(top_k=2, global_num_experts=8, **kwargs)
    assert type(router) is expected
    assert router.top_k == 2
    assert router.global_num_experts == 8
    assert router.routing_method_type == router.kernel_routing_method_type


def test_bias_dtype_conversion_keeps_gate_parameter(_oot_moe_config, monkeypatch):
    bias = torch.nn.Parameter(torch.arange(8, dtype=torch.float32), requires_grad=False)
    router = FusedTopKBiasRouter(top_k=2, global_num_experts=8, e_score_correction_bias=bias)
    calls = []

    def gating(logits, **kwargs):
        calls.append(kwargs)
        return torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int32), None

    monkeypatch.setattr(routers.torch_npu, "npu_moe_gating_top_k", gating, raising=False)
    router._compute_routing(torch.zeros(2, 128), torch.zeros(2, 8, dtype=torch.bfloat16), None)
    assert router.e_score_correction_bias is bias
    assert bias.dtype == torch.float32
    torch.testing.assert_close(calls[0]["bias"], bias.to(torch.bfloat16))


@pytest.mark.parametrize("scoring_func,renormalize", [("softmax", True), ("sigmoid", False)])
def test_routing_fallback_preserves_scores(_oot_moe_config, monkeypatch, scoring_func, renormalize):
    router = FusedTopKRouter(top_k=2, global_num_experts=8, scoring_func=scoring_func, renormalize=renormalize)
    logits = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 7
    if scoring_func == "sigmoid" and not renormalize:
        assert not router.is_fused_supported(logits)
    else:
        monkeypatch.setattr(router, "is_fused_supported", lambda _: False)
    weights, ids = router.select_experts(torch.zeros(3, 128), logits)
    scores = logits.softmax(-1) if scoring_func == "softmax" else logits.sigmoid()
    expected_weights, expected_ids = scores.topk(2, dim=-1)
    if renormalize:
        expected_weights /= expected_weights.sum(-1, keepdim=True)
    torch.testing.assert_close(ids.long(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


def _sigmoid_fallback(logits, bias, *, renormalize=False, scale=1.0):
    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=logits.shape[-1],
        scoring_func="sigmoid",
        renormalize=renormalize,
        routed_scaling_factor=scale,
        e_score_correction_bias=bias,
    )
    return router.select_experts(torch.zeros_like(logits), logits)


@pytest.mark.parametrize(
    ("logits_dtype", "bias_dtype", "renormalize", "routed_scaling_factor"),
    [
        pytest.param(torch.float32, torch.float32, False, 2.5, id="fp32-raw-scaled"),
        pytest.param(torch.float16, torch.float32, False, 1.0, id="fp16-fp32-raw"),
        pytest.param(torch.bfloat16, torch.float32, True, 2.5, id="bf16-fp32-renorm-scaled"),
        pytest.param(torch.float16, torch.float16, False, 2.5, id="fp16-raw-scaled"),
        pytest.param(torch.bfloat16, torch.bfloat16, True, 1.0, id="bf16-renorm"),
    ],
)
def test_non_grouped_sigmoid_router_uses_unbiased_weights(logits_dtype, bias_dtype, renormalize, routed_scaling_factor):
    logits = torch.tensor([[2.0, 0.0, -1.0, -2.0], [3.0, 4.0, -5.0, -2.0]], dtype=logits_dtype)
    bias = torch.tensor([-0.05, 0.0, 0.8, 0.1], dtype=bias_dtype)
    weights, ids = _sigmoid_fallback(logits, bias, renormalize=renormalize, scale=routed_scaling_factor)

    # Bias moves expert 2 into the first token's top-k only.
    torch.testing.assert_close(ids, torch.tensor([[2, 0], [1, 0]], dtype=torch.int32))
    expected = torch.tensor([[-1.0, 2.0], [4.0, 3.0]]).sigmoid()
    if renormalize:
        expected /= expected.sum(dim=-1, keepdim=True)
    expected = (expected * routed_scaling_factor).to(torch.promote_types(logits_dtype, bias_dtype))
    torch.testing.assert_close(weights, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_non_grouped_sigmoid_router_ranks_before_rounding(dtype):
    # All four sigmoid scores round to 1 in the input dtype, reversing the ranking.
    logits = torch.tensor([[10.0, 11.0, 12.0, 13.0]], dtype=dtype)
    _, ids = _sigmoid_fallback(logits, torch.tensor([1e-5, 2e-6, 1e-6, 0.0]))
    torch.testing.assert_close(ids, torch.tensor([[3, 2]], dtype=torch.int32))


@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_non_grouped_sigmoid_router_handles_small_and_zero_weights(dtype, renormalize):
    logits = torch.tensor([[-20.0, -19.0, -18.0, -17.0], [-1000.0] * 4], dtype=dtype)
    weights, ids = _sigmoid_fallback(logits, torch.tensor([0.3, 0.2, 0.1, 0.0]), renormalize=renormalize)
    expected = torch.tensor([-20.0, -19.0]).sigmoid()
    if renormalize:
        expected /= expected.sum()
    torch.testing.assert_close(ids, torch.tensor([[0, 1], [0, 1]], dtype=torch.int32))
    torch.testing.assert_close(weights[0], expected, atol=0, rtol=1e-6)
    torch.testing.assert_close(weights[1], torch.zeros(2), atol=0, rtol=0)


@pytest.mark.parametrize("grouped,scoring_func", [(True, "sigmoid"), (False, "softmax")])
def test_other_biased_routes_preserve_unbiased_weights_and_dtype(grouped, scoring_func):
    logits = torch.tensor([[2.0, 0.0, -1.0, -2.0]], dtype=torch.bfloat16)
    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        use_grouped_topk=grouped,
        num_expert_group=2 if grouped else None,
        topk_group=1 if grouped else None,
        scoring_func=scoring_func,
        e_score_correction_bias=torch.tensor([-0.05, 0.0, 0.8, 0.1]),
    )
    weights, ids = router.select_experts(torch.zeros_like(logits), logits)
    sorted_ids, order = ids.sort(dim=-1)
    torch.testing.assert_close(sorted_ids, torch.tensor([[2, 3] if grouped else [0, 2]], dtype=torch.int32))
    expected = logits[:, 2:].sigmoid() if grouped else logits.softmax(-1)[:, [0, 2]]
    torch.testing.assert_close(weights.gather(1, order), expected / expected.sum(dim=-1, keepdim=True))


@pytest.mark.parametrize("path", ["310p", "fused", "eplb"])
def test_router_uses_bias_staged_by_weight_offloader(_oot_moe_config, monkeypatch, path):
    from vllm_ascend._310p.fused_moe.pluggable_router import AscendBiasRouter310

    def gating(x, *, k, bias, **kwargs):
        assert bias.dtype == x.dtype
        weights, ids = (x.sigmoid() + bias).topk(k, dim=-1)
        return weights, ids, None

    router_cls = AscendBiasRouter310 if path == "310p" else FusedTopKBiasRouter
    kernel = Mock(side_effect=gating)
    if path == "eplb":
        monkeypatch.setattr(AscendBiasRouter, "_can_fuse_gating_map", lambda self: True)
        monkeypatch.setattr(AscendBiasRouter, "_get_gating_map_table", lambda self: None)
        monkeypatch.setattr(torch.ops._C_ascend, "moe_gating_top_k_hash", kernel, raising=False)
    else:
        monkeypatch.setattr(routers.torch_npu, "npu_moe_gating_top_k", kernel, raising=False)

    class MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]))
            self.router = router_cls(top_k=1, global_num_experts=4, e_score_correction_bias=self.bias)

        def forward(self, logits):
            return self.router.select_experts(torch.zeros_like(logits), logits)[1]

    moe = MoE()
    logits = torch.zeros(1, 4, dtype=torch.float16)
    # Offload stages the parameter for one forward, then restores the original bias.
    staged = {"bias": torch.tensor([0.0, 1.0, 0.0, 0.0])}
    assert torch.func.functional_call(moe, staged, (logits,)).item() == 1
    assert kernel.called == (path != "310p")
    assert moe.router.e_score_correction_bias is moe.bias
    assert moe(logits).item() == 0


@pytest.mark.parametrize("use_310", [False, True])
def test_bias_router_fallback_uses_unbiased_scores(_oot_moe_config, use_310):
    from vllm_ascend._310p.fused_moe.pluggable_router import AscendBiasRouter310

    bias = torch.tensor([0.2, 0.0, 0.0, 0.0], dtype=torch.float32)
    if use_310:
        op_registry_oot.pop(FusedTopKBiasRouter.__name__)
        FusedTopKBiasRouter.register_oot(AscendBiasRouter310)
    router = router_factory.create_fused_moe_router(
        top_k=1,
        global_num_experts=4,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        renormalize=False,
        scoring_func="sigmoid",
        e_score_correction_bias=bias,
    )
    assert type(router) is (AscendBiasRouter310 if use_310 else AscendBiasRouter)
    assert router.image_sentinel_lo == 0
    weights, ids = router.select_experts(torch.zeros(1, 16), torch.zeros(1, 4))
    assert ids.tolist() == [[0]]
    torch.testing.assert_close(weights, torch.tensor([[0.5]]), rtol=0, atol=0)


@pytest.mark.parametrize("assign_after_init", [False, True])
def test_eplb_router_wraps_state_and_skips_fused_map(_oot_moe_config, monkeypatch, assign_after_init):
    monkeypatch.setattr(
        "vllm_ascend.distributed.eplb.eplb_state.get_ep_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    state = EplbLayerState()
    state.expert_load_view = torch.zeros(8, dtype=torch.int32)
    state.logical_to_physical_map = torch.arange(8, dtype=torch.int64).reshape(8, 1)
    state.logical_replica_count = torch.ones(8, dtype=torch.int64)
    state.should_record_tensor = torch.tensor(True)
    state.num_unpadded_tokens_tensors = [torch.tensor(2)]
    if assign_after_init:
        router = FusedTopKRouter(top_k=2, global_num_experts=8)
        router.eplb_state = state
    else:
        router = FusedTopKRouter(top_k=2, global_num_experts=8, eplb_state=state)
    assert isinstance(router.eplb_state, AscendEplbLayerState)
    assert router.eplb_state.expert_load_view is state.expert_load_view
    ids = torch.tensor([[1, 3]], dtype=torch.int32)
    with pytest.raises((ValueError, RuntimeError)):
        router._apply_eplb_mapping(ids)

    table = torch.arange(8, dtype=torch.int32).reshape(1, 8)
    router.eplb_state.expert_replica_routing_table = table
    monkeypatch.setattr(eplb_router, "use_allgather_eplb", lambda: False)
    expected = torch.tensor([[4, 6]], dtype=torch.int32)
    with patch.object(torch.ops.vllm, "ascend_eplb_map_to_physical", return_value=expected) as mapping:
        assert router._apply_eplb_mapping(ids) is expected
    mapping.assert_called_once_with(ids, table)

    router._use_gating_top_k_with_map = True
    with patch.object(
        torch.ops.vllm,
        "ascend_eplb_map_to_physical",
        side_effect=AssertionError("Physical IDs must not be mapped twice"),
    ):
        assert router._apply_eplb_mapping(ids) is ids


def test_factory_builds_ascend_components_and_model_overrides(_oot_moe_config, monkeypatch, tmp_path):
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(1, 0, f"file://{tmp_path}/distributed", 0, "gloo")
    initialize_model_parallel(1, 1, backend="gloo")
    ascend_config = SimpleNamespace(
        mix_placement=False,
        enable_fused_mc2=False,
        enable_force_eplb=False,
        ascend_compilation_config=SimpleNamespace(
            enable_static_kernel=False,
            enable_super_kernel=False,
            fuse_muls_add=False,
        ),
        eplb_config=SimpleNamespace(dynamic_eplb=False),
    )
    monkeypatch.setattr(routed_experts_module, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(fused_moe_module, "get_ascend_config", lambda: ascend_config)
    monkeypatch.setattr(
        fused_moe_module,
        "setup_moe_comm_method",
        lambda moe_config, *_, **__: setattr(moe_config, "deepgemm_mega_moe", False),
    )
    monkeypatch.setattr(fused_moe_module, "get_moe_comm_method", lambda *_: None)

    layer_idx = 0

    def make_moe(**kwargs):
        nonlocal layer_idx
        layer_idx += 1
        return FusedMoEFactory(
            num_experts=8,
            top_k=2,
            hidden_size=128,
            intermediate_size=128,
            params_dtype=torch.bfloat16,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            prefix=f"migration_{layer_idx}",
            **kwargs,
        )

    try:
        from vllm_ascend._310p.fused_moe.pluggable_router import AscendTopKRouter310

        runner = make_moe(enable_eplb=True, num_redundant_experts=2)
        assert isinstance(runner, fused_moe_module.AscendMoERunner)
        assert isinstance(runner.routed_experts, AscendRoutedExperts)
        assert type(runner.router) is AscendTopKRouter
        assert runner.router.num_logical_experts == 8
        assert runner.router.image_sentinel_lo == 0
        assert isinstance(runner.eplb_state, AscendEplbLayerState)
        assert runner.routed_experts.w13_weight.shape[0] == 10

        scaled_router_runner = make_moe(routed_scaling_factor=2.0, routed_scale_mode=RoutedScaleMode.ROUTER)
        assert type(scaled_router_runner.router) is AscendTopKRouter
        assert scaled_router_runner.router.routed_scaling_factor == 2.0
        assert scaled_router_runner._router_routed_scaling_factor == 2.0
        assert scaled_router_runner.routed_scaling_factor == 1.0

        scaled_output_runner = make_moe(routed_scaling_factor=2.0, routed_scale_mode=RoutedScaleMode.OUTPUT)
        assert scaled_output_runner.router.routed_scaling_factor == 1.0
        assert scaled_output_runner._router_routed_scaling_factor == 1.0
        assert scaled_output_runner.routed_scaling_factor == 2.0

        scaled_310_runner = make_moe(
            router=AscendTopKRouter310(top_k=2, global_num_experts=8),
            routed_scaling_factor=2.0,
            routed_scale_mode=RoutedScaleMode.ROUTER,
        )
        assert scaled_310_runner.router.routed_scaling_factor == 2.0
        assert scaled_310_runner._router_routed_scaling_factor == 2.0
        assert scaled_310_runner.routed_scaling_factor == 1.0

        assert runner.routed_experts.n_shared_experts == 0
        shared_runner = make_moe(routed_experts_args={"n_shared_experts": 1})
        assert shared_runner.routed_experts.n_shared_experts == 1

        state = TransformersMoEState()
        explicit_router = FusedTopKRouter(top_k=2, global_num_experts=8)
        model_runner = make_moe(
            routed_experts_cls=GptOssRoutedExperts,
            runner_cls=TransformersMoERunner,
            runner_args={"moe_state": state},
            router=explicit_router,
            enable_eplb=True,
            num_redundant_experts=2,
        )
        assert type(model_runner) is AscendTransformersMoERunner
        assert type(model_runner.routed_experts) is AscendGptOssRoutedExperts
        assert model_runner.router is explicit_router
        assert isinstance(explicit_router.eplb_state, AscendEplbLayerState)
        assert model_runner._moe_state is state
        weight = model_runner.routed_experts.w13_weight
        checkpoint = torch.arange(weight[0].numel(), dtype=torch.float32).to(weight.dtype)
        checkpoint = checkpoint.reshape(weight.shape[2], weight.shape[1])
        model_runner.routed_experts.weight_loader(weight, checkpoint, "w13_weight", "gpt_oss_w13", 0)
        torch.testing.assert_close(weight[0], checkpoint.t(), rtol=0, atol=0)

        table = torch.tensor([[0, 3], [2, 1]], dtype=torch.int32)
        bias = torch.nn.Parameter(torch.arange(8, dtype=torch.float32), requires_grad=False)
        vision_bias = torch.nn.Parameter(-bias.detach(), requires_grad=False)
        vision_runner = make_moe(
            hash_indices_table=table,
            scoring_func="sqrtsoftplus",
            e_score_correction_bias=bias,
            bias_vl=vision_bias,
            image_sentinel_lo=129257,
        )
        assert vision_runner.router.tid2eid is table
        assert vision_runner.router.e_score_correction_bias is bias
        assert vision_runner.router.bias_vl is vision_bias
        assert vision_runner.router.image_sentinel_lo == 129257
        assert dict(vision_runner.router.named_parameters())["e_score_correction_bias"] is bias
        assert vision_runner.routed_experts.hash_indices_table is table
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("scheme", ["plain", "grouped", "bias"])
def test_310_router_replacements_initialize_contract(_oot_moe_config, scheme):
    from vllm_ascend._310p.fused_moe.pluggable_router import (
        AscendBiasRouter310,
        AscendGroupedRouter310,
        AscendTopKRouter310,
    )

    selected, replacement, kwargs = {
        "plain": (FusedTopKRouter, AscendTopKRouter310, {}),
        "grouped": (GroupedTopKRouter, AscendGroupedRouter310, {"num_expert_group": 2, "topk_group": 1}),
        "bias": (FusedTopKBiasRouter, AscendBiasRouter310, {"e_score_correction_bias": torch.zeros(8)}),
    }[scheme]
    op_registry_oot.pop(selected.__name__)
    selected.register_oot(replacement)
    router = selected(top_k=2, global_num_experts=8, **kwargs)
    assert type(router) is replacement
    assert isinstance(router, selected)
    assert router.use_grouped_topk == (scheme == "grouped")


def test_pluggable_routers_keep_routed_experts_fast_paths(_oot_moe_config):
    from vllm_ascend._310p.fused_moe.pluggable_router import AscendTopKRouter310

    class _CustomSubRouter(AscendTopKRouter):
        pass

    for router in (
        FusedTopKRouter(top_k=2, global_num_experts=8),
        GroupedTopKRouter(top_k=2, global_num_experts=8, num_expert_group=2, topk_group=1),
        FusedTopKBiasRouter(top_k=2, global_num_experts=8, e_score_correction_bias=torch.zeros(8)),
        routers.AscendFusedTopKRouter(top_k=2, global_num_experts=8),
    ):
        assert routed_experts_module._is_native_fused_router(router)
        assert type(router) in routed_experts_module._ASCEND_BUILTIN_ROUTERS

    grouped = AscendGroupedTopKRouter(top_k=2, global_num_experts=8)
    assert not routed_experts_module._is_native_fused_router(grouped)
    assert type(grouped) in routed_experts_module._ASCEND_BUILTIN_ROUTERS

    for router in (
        CustomRoutingRouter(top_k=2, global_num_experts=8, custom_routing_function=lambda **_: None),
        AscendTopKRouter310(top_k=2, global_num_experts=8),
        _CustomSubRouter(top_k=2, global_num_experts=8),
    ):
        assert not routed_experts_module._is_native_fused_router(router)
        assert type(router) not in routed_experts_module._ASCEND_BUILTIN_ROUTERS
