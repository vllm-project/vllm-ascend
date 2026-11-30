# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

import vllm_ascend.ops.fused_moe.routed_experts as routed_experts_module
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.dataclass.prepare_finalize import MoEPrepareOutput
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts, EplbExpertTensorList
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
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


class _CustomTopKRouter(AscendFusedTopKRouter):
    pass


@contextmanager
def _pcp_routed_experts(router: AscendGroupedTopKRouter | None, **cfg: Any):
    moe_config = SimpleNamespace(
        dp_size=cfg.get("dp", 1), pcp_size=2, ep_size=2, num_experts=8, is_sequence_parallel=False
    )
    applied: dict[str, torch.Tensor] = {}

    def _apply(*, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, **_kw) -> FusedExpertsResult:
        applied.update(topk_weights=topk_weights, topk_ids=topk_ids)
        return FusedExpertsResult(routed_out=torch.zeros_like(x))

    experts = AscendRoutedExperts.__new__(AscendRoutedExperts)
    q_method = SimpleNamespace(quant_method=SimpleNamespace(quant_type=cfg.get("quant", QuantType.NONE)), apply=_apply)
    experts.moe_config = moe_config
    # Bypass nn.Module.__setattr__ because AscendRoutedExperts.__init__ is skipped.
    object.__setattr__(experts, "router", router)
    experts.quant_method = q_method
    experts.enable_npugraph_ex_static_kernel = False
    experts.return_with_event = False
    experts.apply_router_weight_on_input = cfg.get("weight_on_input", False)
    experts._ascend_moe_lora_context = cfg.get("lora")
    experts.global_redundant_expert_num = 0
    experts.n_shared_experts = cfg.get("shared", 0)
    experts.mix_placement = cfg.get("mix", False)

    comm = AllGatherCommImpl.__new__(AllGatherCommImpl)
    comm.moe_config = moe_config
    comm.prepare_finalize = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    max_tokens = cfg.get("max_tokens", 2)
    extra_ctx = SimpleNamespace(
        in_profile_run=cfg.get("profile", False),
        max_tokens_across_pcp=max_tokens,
        moe_comm_type=MoECommType.ALLGATHER,
        moe_comm_method=comm,
    )

    def _prepare(*, hidden_states: torch.Tensor, router_logits: torch.Tensor, **_kw: object) -> MoEPrepareOutput:
        if cfg.get("passthrough"):
            return MoEPrepareOutput(hidden_states, router_logits, None, None, None)
        rows = 2 * max(max_tokens, hidden_states.shape[0])
        h_out = torch.ones((rows, hidden_states.shape[1]), dtype=hidden_states.dtype)
        return MoEPrepareOutput(h_out, torch.cat((router_logits, router_logits), dim=0), None, None, None)

    def _prepare_pcp_pre_routed(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        **_kw: object,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        rows = 2 * max(max_tokens, hidden_states.shape[0])
        h_out = torch.ones((rows, hidden_states.shape[1]), dtype=hidden_states.dtype)
        return (
            h_out,
            torch.cat((topk_weights, topk_weights), dim=0),
            torch.cat((topk_ids, topk_ids), dim=0),
            None,
        )

    m = routed_experts_module
    with ExitStack() as stack:
        for attr, rv in (
            ("get_forward_context", SimpleNamespace(all_moe_layers=[])),
            ("get_moe_comm_method", comm),
            ("get_ascend_config", SimpleNamespace(enable_force_eplb=cfg.get("force_eplb", False))),
            ("get_moe_num_logical_experts", 8),
            ("use_allgather_eplb", False),
            ("sync_lora_context", None),
        ):
            stack.enter_context(patch.object(m, attr, return_value=rv))
        stack.enter_context(patch.object(m, "_EXTRA_CTX", extra_ctx))
        stack.enter_context(patch.object(comm, "finalize", side_effect=lambda hidden_states, **_kw: hidden_states))
        force_eplb = stack.enter_context(patch.object(m, "get_force_eplb_topk", return_value=cfg.get("forced_ids")))
        prepare_mock = stack.enter_context(patch.object(comm, "prepare", side_effect=_prepare))
        pre_routed_mock = stack.enter_context(
            patch.object(comm.prepare_finalize, "prepare_pcp_pre_routed", side_effect=_prepare_pcp_pre_routed)
        )
        yield experts, prepare_mock, pre_routed_mock, force_eplb, applied


@pytest.mark.parametrize(
    "kind,num_local,max_tokens,w_dtype,id_dtype,hook",
    [
        pytest.param("tid2eid", 2, 4, torch.float32, torch.int32, "mix", id="fused-padded-tid2eid-mix"),
        pytest.param("bias_vl", 0, 3, torch.float32, torch.int32, "eplb", id="fused-empty-bias-vl-eplb"),
        pytest.param("grouped", 2, 3, torch.bfloat16, torch.int64, "balance", id="grouped-bf16-i64-balance"),
    ],
)
def test_pcp_pre_route_local_topk_and_postprocess(
    kind: str, num_local: int, max_tokens: int, w_dtype: torch.dtype, id_dtype: torch.dtype, hook: str
):
    router: AscendGroupedTopKRouter = (
        AscendGroupedTopKRouter(top_k=2, global_num_experts=8, num_expert_group=None, topk_group=None)
        if kind == "grouped"
        else AscendFusedTopKRouter(
            top_k=2,
            global_num_experts=8,
            tid2eid=torch.zeros(16, 2, dtype=torch.int32) if kind == "tid2eid" else None,
            bias_vl=torch.ones(8) if kind == "bias_vl" else None,
        )
    )
    captured_ids: list[torch.Tensor] = []
    if hook != "eplb":
        router.set_capture_fn(lambda ids: captured_ids.append(ids.clone()))
    input_ids = torch.arange(1, num_local + 1, dtype=torch.int32) if kind != "grouped" else None
    local_w = torch.linspace(0.25, 0.75, max_tokens * 2, dtype=w_dtype).reshape(max_tokens, 2)
    local_ids = torch.arange(max_tokens * 2, dtype=id_dtype).reshape(max_tokens, 2) % 8
    forced_ids = torch.full((2 * max_tokens, 2), 7, dtype=id_dtype)
    exp_w, exp_ids = torch.cat((local_w, local_w), dim=0), torch.cat((local_ids, local_ids), dim=0)
    cfg = dict(
        max_tokens=max_tokens,
        quant=QuantType.W4A8MXFP if kind == "grouped" else QuantType.NONE,
        profile=hook == "balance",
        force_eplb=hook == "eplb",
        shared=2 if hook == "mix" else None,
        mix=hook == "mix",
        forced_ids=forced_ids,
    )
    with (
        _pcp_routed_experts(router, **cfg) as (experts, prepare_mock, pre_routed_mock, force_eplb, applied),
        patch.object(router, "_compute_routing", return_value=(local_w, local_ids)) as compute_routing,
        patch.object(router, "_select_experts") as router_select,
    ):
        experts.forward_impl(
            hidden_states=torch.ones((num_local, 16), dtype=torch.bfloat16),
            router_logits=torch.zeros((num_local, 8)),
            input_ids=input_ids,
        )
    router_select.assert_not_called()
    prepare_mock.assert_not_called()
    pre_routed_mock.assert_called_once()
    assert compute_routing.call_args.args[1].shape == (max_tokens, 8)
    if kind != "grouped":
        assert input_ids is not None and compute_routing.call_args.kwargs["prepare_input_ids"] is False
        exp_in = torch.nn.functional.pad(input_ids, (0, max_tokens - num_local))
        assert torch.equal(compute_routing.call_args.kwargs["input_ids"], exp_in)
    assert pre_routed_mock.call_args.kwargs["topk_weights"] is local_w
    assert pre_routed_mock.call_args.kwargs["topk_ids"] is local_ids
    assert pre_routed_mock.call_args.kwargs["quant_type"] == cfg["quant"]
    assert pre_routed_mock.call_args.kwargs["pad_size"] == max_tokens - num_local
    assert applied["topk_weights"].dtype == w_dtype and applied["topk_ids"].dtype == id_dtype
    if hook == "mix":
        assert torch.equal(captured_ids[0], exp_ids) and torch.equal(applied["topk_weights"][:, :2], exp_w)
        assert torch.equal(applied["topk_ids"][:, 2:], torch.tensor([[8, 9]] * (2 * max_tokens), dtype=id_dtype))
    elif hook == "eplb":
        force_eplb.assert_called_once()
        assert torch.equal(force_eplb.call_args.args[0], exp_ids) and torch.equal(applied["topk_ids"], forced_ids)
    else:
        assert torch.equal(captured_ids[0], exp_ids) and torch.equal(applied["topk_weights"], exp_w)
        assert applied["topk_ids"].shape == (2 * max_tokens, 2)


@pytest.mark.parametrize(
    "cfg,router_case",
    [
        pytest.param({"dp": 2}, "grouped", id="dp-gt-1"),
        pytest.param({"max_tokens": 0}, "grouped", id="max-tokens-zero"),
        pytest.param({}, "eplb", id="eplb-enabled"),
        pytest.param({}, "subclass", id="router-subclass"),
    ],
)
def test_pcp_pre_route_guard_fallbacks(cfg: dict[str, Any], router_case: str):
    from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState

    eplb = AscendEplbLayerState() if router_case == "eplb" else None
    router: AscendGroupedTopKRouter = (
        _CustomTopKRouter(top_k=2, global_num_experts=8)
        if router_case == "subclass"
        else AscendGroupedTopKRouter(
            top_k=2, global_num_experts=8, num_expert_group=None, topk_group=None, eplb_state=eplb
        )
    )
    hidden, logits = torch.ones((2, 16)), torch.zeros((2, 8))
    fallback = (torch.ones((2, 2)), torch.zeros((2, 2), dtype=torch.int32))
    with (
        _pcp_routed_experts(router, passthrough=True, **cfg) as (experts, prepare_mock, pre_routed_mock, _, _),
        patch.object(router, "_select_experts", return_value=fallback) as router_select,
        ExitStack() as stack,
    ):
        if eplb is not None:
            stack.enter_context(patch.object(eplb, "record_load"))
        assert not experts._can_pre_route_pcp(router)
        experts.forward_impl(hidden_states=hidden, router_logits=logits)
    pre_routed_mock.assert_not_called()
    assert prepare_mock.call_args.kwargs["router_logits"] is logits
    router_select.assert_called_once()


def test_forward_impl_requires_router():
    with (
        _pcp_routed_experts(None) as (experts, prepare_mock, pre_routed_mock, _, _),
        pytest.raises(RuntimeError, match="requires a router"),
    ):
        experts.forward_impl(hidden_states=torch.ones((2, 16)), router_logits=torch.zeros((2, 8)))
    prepare_mock.assert_not_called()
    pre_routed_mock.assert_not_called()


@pytest.mark.parametrize(
    "router_cls,cfg,expected",
    [
        pytest.param(AscendFusedTopKRouter, {}, QuantType.W4A8MXFP, id="eligible"),
        pytest.param(AscendFusedTopKRouter, {"weight_on_input": True}, QuantType.NONE, id="weight-on-input"),
        pytest.param(AscendFusedTopKRouter, {"lora": object()}, QuantType.NONE, id="lora-active"),
        pytest.param(_CustomTopKRouter, {}, QuantType.NONE, id="router-subclass"),
    ],
)
def test_pcp_w4a8mxfp_prepare_quant_type_guards(
    router_cls: type[AscendFusedTopKRouter], cfg: dict[str, Any], expected: QuantType
):
    router = router_cls(top_k=2, global_num_experts=8)
    fallback = (torch.ones((2, 2)), torch.zeros((2, 2), dtype=torch.int32))
    with (
        _pcp_routed_experts(router, max_tokens=0, quant=QuantType.W4A8MXFP, passthrough=True, **cfg) as ctx,
        patch.object(router, "_select_experts", return_value=fallback),
    ):
        ctx[0].forward_impl(hidden_states=torch.ones((2, 64), dtype=torch.bfloat16), router_logits=torch.zeros((2, 8)))
    assert ctx[1].call_args.kwargs["quant_type"] == expected
