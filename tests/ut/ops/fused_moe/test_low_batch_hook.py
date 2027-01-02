# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.low_batch_hook import (
    MoELayerGeometry,
    discover_ascend_routed_experts,
    infer_ascend_moe_geometry,
    install_ascend_routed_experts_hook,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import (
    AllGatherCommImpl,
    AlltoAllCommImpl,
    DeepGemmFusedMC2CommImpl,
    FusedExpertsResult,
    FusedMC2CommImpl,
    MC2CommImpl,
)


class _IntQuantType(Enum):
    """Mirrors ``vllm_ascend.quantization.quant_type.QuantType`` int-valued Enum."""

    NONE = 0
    W8A8 = 1
    W8A8MXFP = 3


class _FakeRoutedExperts(torch.nn.Module):
    """Minimal stand-in mirroring ``AscendRoutedExperts`` attributes and contract."""

    def __init__(
        self,
        *,
        num_local_experts: int = 8,
        hidden_size: int = 32,
        intermediate_size: int = 16,
        top_k: int = 2,
        layout: str = "ekn",
        expert_map: torch.Tensor | None = None,
        is_act_and_mul: bool = True,
        meta_weights: bool = False,
        quant_type: object = _IntQuantType.NONE,
        ep_size: int = 1,
        dp_size: int = 1,
        pcp_size: int = 1,
        ep_rank: int = 0,
        use_ep: bool = False,
        num_experts: int | None = None,
    ) -> None:
        super().__init__()
        self.local_num_experts = num_local_experts
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size
        self.top_k = top_k
        self.params_dtype = torch.bfloat16
        self.quant_type = quant_type
        self.moe_config = SimpleNamespace(
            ep_rank=ep_rank,
            ep_size=ep_size,
            dp_size=dp_size,
            pcp_size=pcp_size,
            use_ep=use_ep,
            num_experts=num_experts if num_experts is not None else num_local_experts * ep_size,
            is_act_and_mul=is_act_and_mul,
        )
        self._expert_map = expert_map
        self.router = SimpleNamespace(eplb_state=None, capture_fn=None)
        self._ascend_moe_lora_context = None
        self.apply_router_weight_on_input = False
        self.return_with_event = False
        self.mix_placement = False
        self.native_calls = 0

        dev = "meta" if meta_weights else "cpu"
        if layout == "ekn":
            self.w13_weight = torch.empty((num_local_experts, hidden_size, 2 * intermediate_size), device=dev)
            self.w2_weight = torch.empty((num_local_experts, intermediate_size, hidden_size), device=dev)
        else:
            self.w13_weight = torch.empty((num_local_experts, 2 * intermediate_size, hidden_size), device=dev)
            self.w2_weight = torch.empty((num_local_experts, hidden_size, intermediate_size), device=dev)

    @property
    def ascend_expert_map(self) -> torch.Tensor | None:
        return self._expert_map

    def apply_routed_experts(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        *,
        pertoken_scale: torch.Tensor | None = None,
        mc2_mask: torch.Tensor | None = None,
        mega_gate: torch.nn.Module | None = None,
        prequantized_mx: tuple[torch.Tensor, ...] | None = None,
        image_token_mask: torch.Tensor | None = None,
    ) -> FusedExpertsResult:
        self.native_calls += 1
        return FusedExpertsResult(routed_out=hidden_states * 2.0)


class _DummyLowBatchBackend:
    """Deterministic low-batch backend implementing ``LowBatchMoEBackend``."""

    def __init__(
        self,
        *,
        max_m: int = 8,
        scale: float = 3.0,
        mutate_inputs: bool = False,
        supported_layouts: tuple[str, ...] = ("auto", "enk", "ekn"),
    ) -> None:
        self._max_m = max_m
        self._scale = scale
        self._mutate_inputs = mutate_inputs
        self._supported_layouts = supported_layouts
        self.prepare_calls = 0
        self.last_prepared_geom: MoELayerGeometry | None = None

    @property
    def name(self) -> str:
        return "dummy_low_batch"

    @property
    def max_supported_tokens(self) -> int:
        return self._max_m

    def supports_layer(self, geom: MoELayerGeometry) -> bool:
        return geom.quant_scheme == "none" and geom.weight_layout in self._supported_layouts

    def prepare_layer_weights(self, layer_module, geom: MoELayerGeometry):
        self.prepare_calls += 1
        self.last_prepared_geom = geom
        return {"scale": self._scale, "version": self.prepare_calls, "layout": geom.weight_layout}

    def forward(self, hidden_states, topk_ids, topk_weights, prepared_weights, *, out=None):
        if self._mutate_inputs:
            topk_ids.fill_(-99)
            topk_weights.zero_()
        res = hidden_states * prepared_weights["scale"]
        if out is not None:
            out.copy_(res)
            return out
        return res


def test_geometry_inference_layouts_ep_maps_and_rejections(monkeypatch):
    ekn = _FakeRoutedExperts(layout="ekn", expert_map=torch.tensor([-1, -1, 0, 1, 2, 3, 4, 5, 6, 7]))
    geom = infer_ascend_moe_geometry("layers.0.moe", ekn)
    assert geom is not None
    assert (geom.weight_layout, geom.ep_start, geom.ep_end) == ("ekn", 2, 10)

    enk = _FakeRoutedExperts(layout="enk")
    geom_enk = infer_ascend_moe_geometry("layers.1.moe", enk)
    assert geom_enk is not None and geom_enk.weight_layout == "enk"

    # Rejects bool mask, non-contiguous EPLB map, split weight lists, and non-gated activation.
    assert infer_ascend_moe_geometry("bool_map", _FakeRoutedExperts(expert_map=torch.ones(8, dtype=torch.bool))) is None
    assert (
        infer_ascend_moe_geometry("eplb_gap", _FakeRoutedExperts(expert_map=torch.tensor([0, -1, 1, 2, 3, 4, 5, 6, 7])))
        is None
    )
    assert infer_ascend_moe_geometry("non_gated", _FakeRoutedExperts(is_act_and_mul=False)) is None

    split_mod = _FakeRoutedExperts()
    split_mod.w13_weight_list = [torch.empty(32, 32)]
    assert infer_ascend_moe_geometry("split", split_mod) is None

    # Rejects non-ND NPU storage (e.g. FRACTAL_NZ == 29) and fails closed if format probe raises.
    fake_npu_weight = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        shape=(8, 32, 32),
        dtype=torch.bfloat16,
    )
    npu_mod = _FakeRoutedExperts()
    npu_mod.w13_weight = fake_npu_weight  # type: ignore[assignment]
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=MagicMock(return_value=29)))
    assert infer_ascend_moe_geometry("nz_npu", npu_mod) is None
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(get_npu_format=MagicMock(side_effect=RuntimeError("probe failed"))),
    )
    assert infer_ascend_moe_geometry("probe_err_npu", npu_mod) is None

    # Rejects explicit invalid weight_layout.
    bad_layout_mod = _FakeRoutedExperts()
    bad_layout_mod.weight_layout = "invalid"
    assert infer_ascend_moe_geometry("bad_layout", bad_layout_mod) is None

    wrapper = torch.nn.Module()
    wrapper.add_module("moe0", ekn)
    wrapper.add_module("linear", torch.nn.Linear(4, 4))
    discovered = discover_ascend_routed_experts(wrapper)
    assert [name for name, _, _ in discovered] == ["moe0"]


def test_post_routing_dispatch_r3_preservation_and_out_contract():
    mod = _FakeRoutedExperts()
    mod.router.capture_fn = lambda ids: ids
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None

    backend = _DummyLowBatchBackend(max_m=8, scale=3.0, mutate_inputs=True)
    handle = install_ascend_routed_experts_hook(mod, geom, backend, protect_routing_inputs=True)

    x_low = torch.ones(4, 32)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=torch.int32)
    weights = torch.full((4, 2), 0.5)
    ids_before = ids.clone()
    weights_before = weights.clone()

    out_buf = torch.empty_like(x_low)
    res_low = mod.apply_routed_experts(x_low, weights, ids, out=out_buf)
    assert isinstance(res_low, FusedExpertsResult)
    assert res_low.routed_out is out_buf
    assert torch.equal(out_buf, x_low * 3.0)
    # R3 routing tensors are untouched even with an adversarial mutating backend.
    assert torch.equal(ids, ids_before)
    assert torch.equal(weights, weights_before)
    assert handle.stats.backend_hits == 1 and handle.stats.r3_captured_calls == 1

    # Bulk batch (M=16 > max_m=8) falls back natively.
    x_bulk = torch.ones(16, 32)
    res_bulk = mod.apply_routed_experts(x_bulk, torch.ones(16, 2), torch.zeros(16, 2, dtype=torch.int32))
    assert torch.equal(res_bulk.routed_out, x_bulk * 2.0)
    assert mod.native_calls == 1 and handle.stats.native_fallbacks == 1


@pytest.mark.parametrize(
    ("mutator", "call_kwargs", "x_shape"),
    [
        (lambda m: setattr(m, "_ascend_moe_lora_context", object()), {}, (4, 32)),
        (lambda m: setattr(m.router, "eplb_state", object()), {}, (4, 32)),
        (lambda m: setattr(m, "apply_router_weight_on_input", True), {}, (4, 32)),
        (lambda m: setattr(m, "return_with_event", True), {}, (4, 32)),
        (lambda m: setattr(m, "mix_placement", True), {}, (4, 32)),
        (lambda m: setattr(m, "post_gemm2_hook", lambda *a: None), {}, (4, 32)),
        (lambda m: setattr(m, "_expert_offload_binding", object()), {}, (4, 32)),
        (lambda m: setattr(m, "global_redundant_expert_num", 2), {}, (4, 32)),
        (lambda m: None, {"mega_gate": torch.nn.Linear(32, 8)}, (4, 32)),
        (lambda m: None, {"pertoken_scale": torch.ones(4)}, (4, 32)),
        (lambda m: None, {"mc2_mask": torch.ones(4, dtype=torch.int32)}, (4, 32)),
        (lambda m: None, {"prequantized_mx": (torch.ones(4),)}, (4, 32)),
        (lambda m: None, {"image_token_mask": torch.ones(4, dtype=torch.bool)}, (4, 32)),
        (lambda m: None, {"force_native": True}, (4, 32)),
        (lambda m: None, {}, (2, 2, 32)),
    ],
)
def test_fail_closed_guards_route_to_native(mutator, call_kwargs, x_shape):
    mod = _FakeRoutedExperts()
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None
    handle = install_ascend_routed_experts_hook(mod, geom, _DummyLowBatchBackend(max_m=8))
    mutator(mod)

    x = torch.ones(*x_shape)
    ids = torch.zeros(x_shape[0], 2, dtype=torch.int32)
    weights = torch.ones(x_shape[0], 2)
    res = mod.apply_routed_experts(x, weights, ids, **call_kwargs)
    assert torch.equal(res.routed_out, x * 2.0)
    assert mod.native_calls == 1 and handle.stats.backend_hits == 0 and handle.stats.native_fallbacks == 1


def test_fail_closed_on_mismatched_topk_hidden_size_and_unknown_none_kwarg():
    mod = _FakeRoutedExperts(hidden_size=32, top_k=2)
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None
    handle = install_ascend_routed_experts_hook(mod, geom, _DummyLowBatchBackend(max_m=8))

    # Mismatched runtime top_k (3 != geom.top_k == 2) falls back natively.
    x = torch.ones(4, 32)
    res_topk = mod.apply_routed_experts(x, torch.ones(4, 3), torch.zeros(4, 3, dtype=torch.int32))
    assert torch.equal(res_topk.routed_out, x * 2.0)

    # Mismatched hidden_size (16 != geom.k1 == 32) falls back natively.
    x_bad = torch.ones(4, 16)
    res_h = mod.apply_routed_experts(x_bad, torch.ones(4, 2), torch.zeros(4, 2, dtype=torch.int32))
    assert torch.equal(res_h.routed_out, x_bad * 2.0)
    assert handle.stats.backend_hits == 0 and handle.stats.native_fallbacks == 2

    # Unrecognized kwarg with value None delegates to native apply_routed_experts (raising TypeError).
    with pytest.raises(TypeError, match="unexpected_kwarg"):
        mod.apply_routed_experts(x, torch.ones(4, 2), torch.zeros(4, 2, dtype=torch.int32), unexpected_kwarg=None)
    assert handle.stats.backend_hits == 0 and handle.stats.native_fallbacks == 3


def test_deferred_dummy_load_refit_lifecycle_and_uninstall_safety():
    # Discovery on meta tensors records ENK (w2: (8, 32, 16)), while unquantized
    # process_weights_after_loading() later transposes materialized ND weights to EKN (w2: (8, 16, 32)).
    mod = _FakeRoutedExperts(layout="enk", meta_weights=True)
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None and geom.weight_layout == "enk"
    backend = _DummyLowBatchBackend(max_m=8, scale=5.0)
    handle = install_ascend_routed_experts_hook(mod, geom, backend, defer_weight_prepare=True)

    # Meta/deferred layer starts inactive and falls back safely.
    assert handle.prepared_weights is None and backend.prepare_calls == 0
    x = torch.ones(2, 32)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    w = torch.ones(2, 2)
    assert torch.equal(mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    assert handle.refresh_weights() is False  # Still meta weights.

    # Materialize weights transposed to EKN (w2 switches from (8, 32, 16) -> (8, 16, 32)).
    mod.w13_weight = torch.empty((8, 32, 32), dtype=torch.bfloat16)
    mod.w2_weight = torch.empty((8, 16, 32), dtype=torch.bfloat16)

    # Staging resolves the updated EKN geometry without mutating handle.geom before commit.
    staged = handle.stage_weights()
    assert staged is not None
    assert backend.last_prepared_geom is not None and backend.last_prepared_geom.weight_layout == "ekn"
    assert handle.geom.weight_layout == "enk"
    assert handle.commit_staged_weights(staged) is True
    assert handle.geom.weight_layout == "ekn"
    assert torch.equal(mod.apply_routed_experts(x, w, ids).routed_out, x * 5.0)

    # Fail-closed reset clears prepared weights back to native path.
    handle.clear_prepared_weights()
    assert torch.equal(mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)

    # Rejects double-hooking and external overwrite before uninstall.
    with pytest.raises(RuntimeError, match="already has an active"):
        install_ascend_routed_experts_hook(mod, geom, backend)
    orig_wrapped = mod.apply_routed_experts
    mod.apply_routed_experts = lambda *a, **kw: None  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="replaced externally"):
        handle.uninstall()
    mod.apply_routed_experts = orig_wrapped
    handle.uninstall()
    assert not handle.enabled and mod.apply_routed_experts is not orig_wrapped


def test_post_discovery_layout_transition_rejects_enk_only_backend_and_shape_mismatches():
    """ENK-only backend must fail closed if materialized weights transpose ENK -> EKN."""
    mod = _FakeRoutedExperts(layout="enk", meta_weights=True)
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None and geom.weight_layout == "enk" and geom.quant_scheme == "none"
    enk_only = _DummyLowBatchBackend(max_m=8, scale=5.0, supported_layouts=("enk",))
    handle = install_ascend_routed_experts_hook(mod, geom, enk_only, defer_weight_prepare=True)

    # Materialize weights transposed to EKN (w2 switches from (8, 32, 16) to (8, 16, 32)).
    mod.w13_weight = torch.empty((8, 32, 32), dtype=torch.bfloat16)
    mod.w2_weight = torch.empty((8, 16, 32), dtype=torch.bfloat16)
    assert handle.refresh_weights() is False
    assert handle.prepared_weights is None and enk_only.prepare_calls == 0

    x = torch.ones(2, 32)
    res = mod.apply_routed_experts(x, torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int32))
    assert torch.equal(res.routed_out, x * 2.0)
    assert mod.native_calls == 1 and handle.stats.backend_hits == 0

    # Swapping back to ENK allows the ENK-only backend to activate cleanly.
    mod.w2_weight = torch.empty((8, 32, 16), dtype=torch.bfloat16)
    assert handle.refresh_weights() is True
    assert handle.geom.weight_layout == "enk" and enk_only.prepare_calls == 1

    # Post-load int-Enum quant_type transition (NONE -> W8A8MXFP) must fail closed for none-only backend.
    mod.quant_type = _IntQuantType.W8A8MXFP
    assert handle.refresh_weights() is False and handle.prepared_weights is None

    # quant_type=None must preserve base_geom.quant_scheme (never fail open from "w8a8" to "none").
    handle.uninstall()
    mod_q = _FakeRoutedExperts(layout="ekn", quant_type=_IntQuantType.W8A8)
    geom_q = infer_ascend_moe_geometry("layers.1.moe", mod_q)
    assert geom_q is not None and geom_q.quant_scheme == "w8a8"
    mod_q.quant_type = None
    none_only = _DummyLowBatchBackend(max_m=8, scale=5.0)
    h_q = install_ascend_routed_experts_hook(mod_q, geom_q, none_only, defer_weight_prepare=True)
    assert h_q.refresh_weights() is False and none_only.prepare_calls == 0

    # Fail closed on mismatched w13/w2 dtypes, unexpected shapes, non-int/bool shape dims;
    # direct commit_staged_weights(raw_obj) remains backward-compatible for external callers.
    any_layout = _DummyLowBatchBackend(max_m=8, scale=5.0)
    mod.quant_type = _IntQuantType.NONE
    handle2 = install_ascend_routed_experts_hook(mod, geom, any_layout, defer_weight_prepare=True)
    mod.w13_weight = torch.empty((8, 32, 32), dtype=torch.bfloat16)
    mod.w2_weight = torch.empty((8, 16, 32), dtype=torch.float16)
    assert handle2.refresh_weights() is False and any_layout.prepare_calls == 0

    mod.w2_weight = torch.empty((8, 24, 32), dtype=torch.bfloat16)
    assert handle2.refresh_weights() is False and any_layout.prepare_calls == 0

    mod.w2_weight = SimpleNamespace(shape=(8, True, 32), dtype=torch.bfloat16, is_meta=False)  # type: ignore[assignment]
    assert handle2.refresh_weights() is False and any_layout.prepare_calls == 0

    raw_payload = {"scale": 7.0, "version": 99}
    assert handle2.commit_staged_weights(raw_payload) is True
    assert handle2.prepared_weights is raw_payload


def test_post_discovery_fractal_nz_and_split_weight_list_fail_closed(monkeypatch):
    """Post-load conversion to FRACTAL_NZ or w13_weight_list must fail closed during refresh_weights()."""
    mod = _FakeRoutedExperts(meta_weights=True)
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None
    backend = _DummyLowBatchBackend(max_m=8, scale=5.0)
    handle = install_ascend_routed_experts_hook(mod, geom, backend, defer_weight_prepare=True)

    # Case 1: process_weights_after_loading casts materialized NPU weights to FRACTAL_NZ (format 29).
    mod.w13_weight = SimpleNamespace(  # type: ignore[assignment]
        device=SimpleNamespace(type="npu"), shape=(8, 32, 32), dtype=torch.bfloat16, is_meta=False
    )
    mod.w2_weight = SimpleNamespace(  # type: ignore[assignment]
        device=SimpleNamespace(type="npu"), shape=(8, 16, 32), dtype=torch.bfloat16, is_meta=False
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=MagicMock(return_value=29)))
    assert handle.refresh_weights() is False
    assert handle.prepared_weights is None and backend.prepare_calls == 0

    # Case 2: process_weights_after_loading deletes w13_weight/w2_weight and builds w13_weight_list.
    del mod.w13_weight
    del mod.w2_weight
    mod.w13_weight_list = [torch.empty(32, 32)]
    mod.w2_weight_list = [torch.empty(16, 32)]
    assert handle.refresh_weights() is False
    assert handle.prepared_weights is None and backend.prepare_calls == 0

    x = torch.ones(2, 32)
    res = mod.apply_routed_experts(x, torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int32))
    assert torch.equal(res.routed_out, x * 2.0)
    assert mod.native_calls == 1 and handle.stats.backend_hits == 0


def _patch_active_comm_context(monkeypatch, *, comm_method, comm_type, draft_routes=None):
    """Install a lightweight active forward context exposing ``moe_comm_method`` and ``moe_comm_type``."""
    import vllm.forward_context as fc_mod

    import vllm_ascend.ascend_forward_context as afc_mod

    fake_extra = SimpleNamespace(
        moe_comm_method=comm_method,
        moe_comm_type=comm_type,
        draft_moe_comm_types=draft_routes,
    )
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(afc_mod, "_EXTRA_CTX", fake_extra)


@pytest.mark.parametrize(
    ("comm_cls", "comm_type"),
    [
        (AlltoAllCommImpl, MoECommType.ALLTOALL),
        (MC2CommImpl, MoECommType.MC2),
        (FusedMC2CommImpl, MoECommType.FUSED_MC2),
        (DeepGemmFusedMC2CommImpl, MoECommType.FUSED_MC2),
        (AlltoAllCommImpl, None),
        (AllGatherCommImpl, MoECommType.ALLTOALL),
    ],
)
def test_non_allgather_comm_methods_fail_closed_even_without_mc2_mask(monkeypatch, comm_cls, comm_type):
    """AllToAll/MC2/FusedMC2 must fail closed even when mc2_mask=None and pertoken_scale=None."""
    mod = _FakeRoutedExperts(
        ep_size=4,
        ep_rank=1,
        use_ep=True,
        expert_map=torch.tensor([-1] * 8 + list(range(8)) + [-1] * 16),
    )
    geom = infer_ascend_moe_geometry("layers.0.moe", mod)
    assert geom is not None and (geom.ep_start, geom.ep_end) == (8, 16)
    handle = install_ascend_routed_experts_hook(mod, geom, _DummyLowBatchBackend(max_m=8, scale=3.0))

    _patch_active_comm_context(monkeypatch, comm_method=object.__new__(comm_cls), comm_type=comm_type)
    x = torch.ones(4, 32)
    res = mod.apply_routed_experts(
        x,
        torch.ones(4, 2),
        torch.zeros(4, 2, dtype=torch.int32),
        mc2_mask=None,
        pertoken_scale=None,
    )
    assert torch.equal(res.routed_out, x * 2.0)
    assert mod.native_calls == 1 and handle.stats.backend_hits == 0 and handle.stats.native_fallbacks == 1


def test_ep_dp_pcp_comm_coordination_gates_and_allgather_dispatch(monkeypatch):
    """Multi-rank EP/DP/PCP layers require verified AllGatherCommImpl and reject uncoordinated calls."""
    import vllm.forward_context as fc_mod

    x = torch.ones(4, 32)
    w = torch.ones(4, 2)
    ids = torch.zeros(4, 2, dtype=torch.int32)

    # 1. Without an active forward context, EP>1, DP>1, PCP>1, SP, use_ep, group ws>1,
    # sharded expert_map, or stale mod.moe_comm_method=AllGatherCommImpl must fail closed.
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: False)
    group_dp_mod = _FakeRoutedExperts()
    group_dp_mod.moe_config.dp_group = SimpleNamespace(world_size=2)
    group_mc2_mod = _FakeRoutedExperts()
    group_mc2_mod.moe_config.mc2_group = SimpleNamespace(world_size=2)
    sp_mod = _FakeRoutedExperts()
    sp_mod.moe_config.is_sequence_parallel = True
    stale_mod_comm = _FakeRoutedExperts(ep_size=4, dp_size=2, use_ep=True)
    stale_mod_comm.moe_comm_method = object.__new__(AllGatherCommImpl)
    for mod in (
        _FakeRoutedExperts(ep_size=2, ep_rank=0, use_ep=True),
        _FakeRoutedExperts(dp_size=2),
        _FakeRoutedExperts(pcp_size=2),
        group_dp_mod,
        group_mc2_mod,
        sp_mod,
        stale_mod_comm,
        _FakeRoutedExperts(expert_map=torch.tensor([-1, -1, 0, 1, 2, 3, 4, 5, 6, 7])),
        _FakeRoutedExperts(expert_map=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, -1, -1])),
    ):
        geom = infer_ascend_moe_geometry("layers.0.moe", mod)
        assert geom is not None
        h = install_ascend_routed_experts_hook(mod, geom, _DummyLowBatchBackend(max_m=8, scale=3.0))
        res = mod.apply_routed_experts(x, w, ids)
        assert torch.equal(res.routed_out, x * 2.0)
        assert mod.native_calls == 1 and h.stats.backend_hits == 0

    # 2. Under verified AllGatherCommImpl (+ MoECommType.ALLGATHER), EP>1 / DP>1 dispatches cleanly
    # because prepare() already gathered identical global tokens and finalize() reduces across ranks.
    ep_dp_mod = _FakeRoutedExperts(
        ep_size=4,
        dp_size=2,
        ep_rank=1,
        use_ep=True,
        expert_map=torch.tensor([-1] * 8 + list(range(8)) + [-1] * 16),
    )
    ep_dp_mod.layer_name = "layers.0.moe"
    geom_ep = infer_ascend_moe_geometry("layers.0.moe", ep_dp_mod)
    assert geom_ep is not None
    h_ep = install_ascend_routed_experts_hook(ep_dp_mod, geom_ep, _DummyLowBatchBackend(max_m=8, scale=3.0))

    allgather_comm = object.__new__(AllGatherCommImpl)
    _patch_active_comm_context(monkeypatch, comm_method=allgather_comm, comm_type=MoECommType.ALLGATHER)
    res_ag = ep_dp_mod.apply_routed_experts(x, w, ids)
    assert torch.equal(res_ag.routed_out, x * 3.0)
    assert ep_dp_mod.native_calls == 0 and h_ep.stats.backend_hits == 1

    # 3. Active AllGatherCommImpl with comm_type=None or draft_moe_comm_types[layer]=None fails closed on EP>1.
    _patch_active_comm_context(monkeypatch, comm_method=allgather_comm, comm_type=None)
    assert torch.equal(ep_dp_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    _patch_active_comm_context(
        monkeypatch,
        comm_method=allgather_comm,
        comm_type=MoECommType.ALLGATHER,
        draft_routes={"layers.0.moe": None},
    )
    assert torch.equal(ep_dp_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    assert ep_dp_mod.native_calls == 2 and h_ep.stats.backend_hits == 1

    # 4. Per-layer draft_moe_comm_types override fails closed for matching layer_name, explicit layer_name=None,
    # and mismatched module.layer_name vs handle.geom.layer_name.
    _patch_active_comm_context(
        monkeypatch,
        comm_method=allgather_comm,
        comm_type=MoECommType.ALLGATHER,
        draft_routes={"layers.0.moe": MoECommType.ALLTOALL},
    )
    assert torch.equal(ep_dp_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    ep_dp_mod.layer_name = None
    assert torch.equal(ep_dp_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    ep_dp_mod.layer_name = "layers.0.experts"
    assert torch.equal(ep_dp_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    ep_dp_mod.layer_name = "layers.0.moe"
    assert ep_dp_mod.native_calls == 5 and h_ep.stats.backend_hits == 1

    # 5. Active forward context with moe_comm_method=None on EP>1 still fails closed even if module.moe_comm_method
    # holds an AllGatherCommImpl instance.
    ep_dp_mod.moe_comm_method = allgather_comm
    _patch_active_comm_context(monkeypatch, comm_method=None, comm_type=MoECommType.ALLGATHER)
    assert torch.equal(ep_dp_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    assert ep_dp_mod.native_calls == 6 and h_ep.stats.backend_hits == 1

    # 6. Single-rank (ep_size=1, dp_size=1, pcp_size=1) fails closed if a non-AllGather comm is active
    # or topology metadata is corrupted/conflicting, and dispatches cleanly under AllGatherCommImpl or standalone.
    single_mod = _FakeRoutedExperts(ep_size=1, dp_size=1, pcp_size=1)
    geom_s = infer_ascend_moe_geometry("layers.1.moe", single_mod)
    assert geom_s is not None
    h_s = install_ascend_routed_experts_hook(single_mod, geom_s, _DummyLowBatchBackend(max_m=8, scale=3.0))

    _patch_active_comm_context(
        monkeypatch,
        comm_method=object.__new__(AlltoAllCommImpl),
        comm_type=MoECommType.ALLTOALL,
    )
    assert torch.equal(single_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    assert single_mod.native_calls == 1 and h_s.stats.backend_hits == 0

    _patch_active_comm_context(monkeypatch, comm_method=allgather_comm, comm_type=MoECommType.ALLGATHER)
    assert torch.equal(single_mod.apply_routed_experts(x, w, ids).routed_out, x * 3.0)
    assert h_s.stats.backend_hits == 1

    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: False)
    assert torch.equal(single_mod.apply_routed_experts(x, w, ids).routed_out, x * 3.0)
    assert h_s.stats.backend_hits == 2

    # Conflicting or corrupted topology metadata (module.ep_size != moe_config.ep_size, or bool ep_size) fails closed.
    single_mod.ep_size = 4
    assert torch.equal(single_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    single_mod.ep_size = 1
    single_mod.moe_config.ep_size = True
    assert torch.equal(single_mod.apply_routed_experts(x, w, ids).routed_out, x * 2.0)
    assert single_mod.native_calls == 3 and h_s.stats.backend_hits == 2
