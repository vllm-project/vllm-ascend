# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_ascend.ops.fused_moe.routed_experts as routed_experts_module
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe import prepare_finalize as pf
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, EplbExpertTensorList
from vllm_ascend.ops.fused_moe.router import fused_topk_router as routers
from vllm_ascend.quantization.nz import NzCastSpec
from vllm_ascend.quantization.quant_type import QuantType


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
        routed_experts_module._empty_like_preserving_npu_format(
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
        routed_experts_module._empty_like_preserving_npu_format(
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


def test_owner_routing_rejects_negative_padding(monkeypatch):
    layer, method = _make_owner_routed_layer(monkeypatch, max_tokens=3)
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace())
    monkeypatch.setattr(routed_experts_module, "get_moe_comm_method", lambda *a: method)
    compute_routing = Mock(side_effect=AssertionError("routing should not run on negative padding"))
    prepare_routes = Mock(side_effect=AssertionError("collective should not run on negative padding"))
    monkeypatch.setattr(layer.router, "_compute_native_routing", compute_routing)
    monkeypatch.setattr(method.prepare_finalize, "prepare_owner_routes", prepare_routes)
    with pytest.raises(ValueError, match="max_tokens_across_dp=3, local_tokens=4"):
        layer.forward_impl(
            hidden_states=torch.ones(4, 64),
            router_logits=torch.zeros(4, 8),
            input_ids=torch.arange(4, dtype=torch.int32),
        )
    compute_routing.assert_not_called()
    prepare_routes.assert_not_called()


@pytest.mark.parametrize("local_rows,stride", [(4, 4), (3, 4), (0, 4)])
def test_owner_routing_pads_logits_and_ids_for_valid_local_counts(monkeypatch, local_rows, stride):
    layer, method = _make_owner_routed_layer(monkeypatch, max_tokens=stride)
    monkeypatch.setattr(routed_experts_module, "get_forward_context", lambda: SimpleNamespace())
    monkeypatch.setattr(routed_experts_module, "get_moe_comm_method", lambda *a: method)
    seen = []

    def compute_routing(hidden, logits, indices_type, *, input_ids=None, input_ids_are_local=False):
        seen.append((hidden.shape[0], logits, input_ids, input_ids_are_local))
        return torch.ones(stride, 1), torch.zeros(stride, 1, dtype=torch.int32)

    monkeypatch.setattr(layer.router, "_compute_native_routing", compute_routing)
    monkeypatch.setattr(
        method.prepare_finalize,
        "prepare_owner_routes",
        lambda x, w, i: (
            torch.nn.functional.pad(x, (0, 0, 0, stride - local_rows)).repeat(8, 1),
            w.repeat(8, 1),
            i.repeat(8, 1),
            torch.ones(stride * 8),
        ),
    )
    hidden = torch.ones(local_rows, 64)
    logits = torch.arange(local_rows * 8, dtype=torch.float32).reshape(local_rows, 8)
    ids = torch.arange(local_rows, dtype=torch.int32) + 1
    layer.forward_impl(hidden_states=hidden, router_logits=logits, input_ids=ids)
    assert len(seen) == 1
    seen_rows, seen_logits, seen_ids, seen_local = seen[0]
    assert seen_rows == local_rows and seen_local is True
    assert torch.equal(seen_logits, torch.nn.functional.pad(logits, (0, 0, 0, stride - local_rows)))
    assert torch.equal(seen_ids, torch.nn.functional.pad(ids, (0, stride - local_rows)))
