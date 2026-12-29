# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
import weakref
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import (
    DEEPEP_MEGA_MOE_BACKEND,
    DEEPEP_MEGA_MOE_OPT_BACKEND,
    DEEPGEMM_MEGA_MOE_BACKEND,
    DEEPGEMM_MEGA_MOE_OPT_BACKEND,
    MEGA_MOE_BACKENDS,
    get_requested_mega_moe_backend,
    is_activation_4bit_mega_moe_requested,
    is_deepep_mega_moe_requested,
    is_deepgemm_mega_moe_requested,
    is_fused_mega_moe_requested,
    is_optimized_deepgemm_mega_moe_requested,
)
from vllm_ascend.device import device_config
from vllm_ascend.ops.fused_moe import deepep_mega_moe, deepgemm_mega_moe, moe_comm_method
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts, DeepGemmPackedWeights
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFP4DynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


class FakeSymmBuffer:
    def __init__(
        self,
        group,
        num_experts,
        num_max_tokens_per_rank,
        topk,
        hidden,
        intermediate,
        *,
        num_shared_experts=0,
        mma_type="fp8xfp4",
        ranks_per_node=0,
        route_weight_before_quant=False,
        variable_token_counts=False,
        base=None,
        uses_ll=False,
    ):
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.topk = topk
        self.hidden = hidden
        self.intermediate = intermediate
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.ranks_per_node = ranks_per_node
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.base = base
        self.uses_ll = uses_ll
        self.x = torch.empty((num_max_tokens_per_rank, hidden), dtype=torch.float8_e4m3fn)
        self.x_sf = torch.empty((num_max_tokens_per_rank, hidden // 32), dtype=torch.uint8)
        self.x_fp4 = torch.empty((num_max_tokens_per_rank, hidden // 2), dtype=torch.uint8)
        self.x_fp4_sf = torch.empty((num_max_tokens_per_rank, hidden // 32), dtype=torch.uint8)
        self.topk_idx = torch.empty((num_max_tokens_per_rank, topk), dtype=torch.int32)
        self.topk_weights = torch.empty((num_max_tokens_per_rank, topk), dtype=torch.float32)

    def mhc_outputs(self, count, *, use_a4=False):
        out = {
            "y_fp8": self.x[:count],
            "y_fp8_routed_sf": self.x_sf[:count].view(torch.uint8).view(torch.int16),
        }
        if use_a4:
            out["y_fp4"] = self.x_fp4[:count]
            out["y_routed_sf"] = self.x_fp4_sf[:count].view(torch.uint8).view(torch.int16)
        return out


def _make_config(
    *,
    max_tokens=16,
    use_a4=False,
    enable_eplb=False,
    eplb_mode=None,
):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            expert_placement_strategy="linear",
            use_ubatching=False,
            enable_eplb=enable_eplb,
        ),
        lora_config=None,
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
    )
    ascend = SimpleNamespace(
        rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False),
        eplb_config=SimpleNamespace(mode=eplb_mode),
        enable_force_eplb=False,
        force_eplb_peak_to_mean=1.0,
    )
    return config, ascend, use_a4


def _make_layer(
    *,
    num_experts=8,
    num_local_experts=4,
    num_logical_experts=8,
    topk=2,
    hidden=128,
    intermediate=64,
    num_shared_experts=1,
    mma_type="fp8xfp4",
    with_eplb=False,
):
    shared_mod = None
    if num_shared_experts:
        gate_up = SimpleNamespace(
            weight=torch.nn.Parameter(
                torch.zeros((2 * intermediate * num_shared_experts, hidden), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            weight_scale=torch.nn.Parameter(
                torch.full((2 * intermediate * num_shared_experts, hidden // 32), 127, dtype=torch.uint8),
                requires_grad=False,
            ),
        )
        down = SimpleNamespace(
            weight=torch.nn.Parameter(
                torch.zeros((hidden, intermediate * num_shared_experts), dtype=torch.float8_e4m3fn),
                requires_grad=False,
            ),
            weight_scale=torch.nn.Parameter(
                torch.full((hidden, intermediate * num_shared_experts // 32), 127, dtype=torch.uint8),
                requires_grad=False,
            ),
        )
        shared_mod = SimpleNamespace(layer=SimpleNamespace(gate_up_proj=gate_up, down_proj=down))

    eplb_state = SimpleNamespace(expert_replica_routing_table=torch.arange(num_logical_experts)) if with_eplb else None
    router = SimpleNamespace(
        eplb_state=eplb_state,
        bias_vl=None,
        routed_scaling_factor=2.5,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        use_grouped_topk=False,
        custom_routing_function=None,
        tid2eid=None,
        capture_fn=None,
    )
    moe_config = SimpleNamespace(
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        num_logical_experts=num_logical_experts,
        experts_per_token=topk,
        swiglu_limit=None,
        activation="silu",
        deepgemm_packed_weights=DeepGemmPackedWeights(num_shared_experts=num_shared_experts, mma_type=mma_type),
    )
    layer = SimpleNamespace(
        moe_config=moe_config,
        apply_router_weight_on_input=False,
        router=router,
        w13_weight=torch.nn.Parameter(
            torch.zeros((num_local_experts, 2 * intermediate, hidden // 2), dtype=torch.uint8), requires_grad=False
        ),
        w13_weight_scale=torch.nn.Parameter(
            torch.full((num_local_experts, 2 * intermediate, hidden // 32), 127, dtype=torch.uint8), requires_grad=False
        ),
        w2_weight=torch.nn.Parameter(
            torch.zeros((num_local_experts, hidden, intermediate // 2), dtype=torch.uint8), requires_grad=False
        ),
        w2_weight_scale=torch.nn.Parameter(
            torch.full((num_local_experts, hidden, intermediate // 32), 127, dtype=torch.uint8), requires_grad=False
        ),
        _deepgemm_mega_moe_shared_experts=weakref.ref(shared_mod) if shared_mod is not None else None,
        _shared_holder=shared_mod,
    )
    return layer


def _make_fake_mm(*, uses_ll=False, symm_cls=None, transform_side_effect=None, call_backend="mte"):
    calls = []

    def transform(first, second, *, shared=False, layout="auto", **options):
        calls.append((shared, layout, options))
        if transform_side_effect is not None:
            transform_side_effect(shared, layout, options)
        return first, second

    class BoundSymmBuffer(FakeSymmBuffer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("uses_ll", uses_ll)
            super().__init__(*args, **kwargs)

    mm: Any = ModuleType("deep_ep_experimental.megamoe")
    mm.SymmBuffer = symm_cls or BoundSymmBuffer
    mm.transform_weights_for_mega_moe = transform
    mm.fp8_fp4_mega_moe = MagicMock()
    mm.fp4_fp4_mega_moe = MagicMock()

    backend_mod: Any = ModuleType("deep_ep_experimental.megamoe.backend")
    backend_mod.select_call_backend = lambda buf, tokens: call_backend

    pkg: Any = ModuleType("deep_ep_experimental")
    pkg.megamoe = mm
    modules: dict[str, Any] = {
        "deep_ep_experimental": pkg,
        "deep_ep_experimental.megamoe": mm,
        "deep_ep_experimental.megamoe.backend": backend_mod,
    }
    return mm, calls, modules


@pytest.mark.parametrize(
    ("props", "expected_cores", "expected_28"),
    [
        (SimpleNamespace(cube_core_num=28), 28, True),
        (SimpleNamespace(cube_core_num=32), 32, False),
        (SimpleNamespace(cube_core_num=0), 0, False),
        (SimpleNamespace(cube_core_num=True), None, False),
        (SimpleNamespace(), None, False),
        (RuntimeError("no npu"), None, False),
    ],
)
def test_device_config_cube_core_num(props, expected_cores, expected_28):
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        if isinstance(props, Exception):
            npu.get_device_properties.side_effect = props
        else:
            npu.get_device_properties.return_value = props
        assert device_config.get_npu_cube_core_num() == expected_cores
        assert device_config.is_28_cube_core_device() is expected_28


def test_npu_platform_registers_peer_deepep_moe_backends():
    backends = NPUPlatform.get_moe_backends()
    assert backends[DEEPGEMM_MEGA_MOE_OPT_BACKEND] is DeepGemmExperts
    assert backends[DEEPEP_MEGA_MOE_BACKEND] is deepep_mega_moe.DeepEpMegaMoEExperts
    assert backends[DEEPEP_MEGA_MOE_OPT_BACKEND] is deepep_mega_moe.DeepEpMegaMoEExperts

    cases = [
        (DEEPGEMM_MEGA_MOE_BACKEND, "deepgemm", False, True, False, False, False),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, "deepgemm", True, True, False, True, True),
        (DEEPEP_MEGA_MOE_BACKEND, "deepep", False, True, True, False, False),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, "deepep", True, True, True, True, False),
        ("auto", None, False, False, False, False, False),
    ]
    for name, provider, a4, fused, is_deepep, is_a4, is_opt_dg in cases:
        cfg: Any = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=name))
        spec = get_requested_mega_moe_backend(cfg)
        if provider is None:
            assert spec is None
        else:
            assert spec == MEGA_MOE_BACKENDS[name]
            assert spec.provider == provider
            assert spec.use_activation_4bit is a4
        assert is_fused_mega_moe_requested(cfg) is fused
        assert is_deepgemm_mega_moe_requested(cfg) is fused
        assert is_deepep_mega_moe_requested(cfg) is is_deepep
        assert is_activation_4bit_mega_moe_requested(cfg) is is_a4
        assert is_optimized_deepgemm_mega_moe_requested(cfg) is is_opt_dg


@pytest.mark.parametrize(
    ("backend_name", "counts", "supports_hw", "expected_cls", "err_match"),
    [
        (DEEPGEMM_MEGA_MOE_BACKEND, (32, 32), True, DeepGemmExperts, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, (36, 36), True, DeepGemmExperts, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, (28, 28), True, None, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, (24, 24), True, None, None),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, (32, 32), True, DeepGemmExperts, None),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, (28, 28), True, None, None),
        (DEEPEP_MEGA_MOE_BACKEND, (28, 28), True, deepep_mega_moe.DeepEpMegaMoEExperts, None),
        (DEEPEP_MEGA_MOE_BACKEND, (32, 32), True, deepep_mega_moe.DeepEpMegaMoEExperts, None),
        (DEEPEP_MEGA_MOE_BACKEND, (36, 36), True, deepep_mega_moe.DeepEpMegaMoEExperts, None),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, (32, 32), True, deepep_mega_moe.DeepEpMegaMoEExperts, None),
        (DEEPEP_MEGA_MOE_BACKEND, (None, None), True, deepep_mega_moe.DeepEpMegaMoEExperts, None),
        (DEEPEP_MEGA_MOE_BACKEND, (24, 24), True, None, None),
        (DEEPEP_MEGA_MOE_BACKEND, (28, 28), False, None, None),
        (DEEPEP_MEGA_MOE_BACKEND, (28, 32), True, None, "homogeneous Ascend 950"),
    ],
)
def test_resolve_mega_moe_experts_cls(backend_name, counts, supports_hw, expected_cls, err_match):
    group = SimpleNamespace(world_size=len(counts), rank_in_group=0, cpu_group=object())
    spec = MEGA_MOE_BACKENDS[backend_name]
    with (
        patch.object(moe_comm_method, "get_current_hardware_profile") as profile,
        patch.object(deepgemm_mega_moe, "ep_cube_counts", return_value=counts),
        patch.object(moe_comm_method, "ep_cube_counts", return_value=counts),
        patch.object(deepep_mega_moe, "require_deepep_mega_moe") as req,
    ):
        profile.return_value.supports.return_value = supports_hw
        if err_match is not None:
            with pytest.raises(RuntimeError, match=err_match):
                moe_comm_method.resolve_mega_moe_experts_cls(group, spec)
            req.assert_not_called()
        else:
            resolved = moe_comm_method.resolve_mega_moe_experts_cls(group, spec)
            assert resolved is expected_cls
            assert moe_comm_method.resolve_mega_moe_experts_cls(group, spec) is expected_cls
            assert req.call_count == (1 if expected_cls is deepep_mega_moe.DeepEpMegaMoEExperts else 0)


@pytest.mark.parametrize(
    ("backend_name", "quant_type", "mma_type", "counts", "expected_cls", "expect_probe"),
    [
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", (28, 28), None, False),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", (32, 32), None, False),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", (32, 32), None, False),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", (28, 28), deepep_mega_moe.DeepEpMegaMoEExperts, True),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", (32, 32), deepep_mega_moe.DeepEpMegaMoEExperts, True),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", (36, 36), deepep_mega_moe.DeepEpMegaMoEExperts, True),
        (
            DEEPEP_MEGA_MOE_OPT_BACKEND,
            QuantType.W4A8MXFP,
            "fp8xfp4",
            (32, 32),
            deepep_mega_moe.DeepEpMegaMoEExperts,
            True,
        ),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", (32, 32), DeepGemmExperts, False),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", (28, 28), None, False),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", (32, 32), DeepGemmExperts, False),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", (28, 28), None, False),
    ],
)
def test_setup_moe_comm_method_sets_explicit_backend_and_coexists_with_w8a8(
    backend_name, quant_type, mma_type, counts, expected_cls, expect_probe
):
    group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
    moe_config: Any = SimpleNamespace(ep_size=2, ep_group=group, num_experts=384, num_local_experts=192)
    packed = DeepGemmPackedWeights(num_shared_experts=1, mma_type=mma_type)
    spec = MEGA_MOE_BACKENDS[backend_name]
    with (
        patch.object(moe_comm_method, "_MoECommMethods", {}),
        patch.object(moe_comm_method, "_effective_mega_moe_backend", return_value=spec),
        patch.object(moe_comm_method, "get_current_hardware_profile") as profile,
        patch.object(deepgemm_mega_moe, "ep_cube_counts", return_value=counts),
        patch.object(moe_comm_method, "ep_cube_counts", return_value=counts),
        patch.object(deepep_mega_moe, "require_deepep_mega_moe") as req,
        patch.object(moe_comm_method, "AlltoAllCommImpl", side_effect=lambda cfg: SimpleNamespace(moe_config=cfg)),
        patch.object(moe_comm_method, "AllGatherCommImpl", side_effect=lambda cfg: SimpleNamespace(moe_config=cfg)),
        patch.object(moe_comm_method, "MC2CommImpl", side_effect=lambda cfg: SimpleNamespace(moe_config=cfg)),
        patch.object(moe_comm_method, "FusedMC2CommImpl", side_effect=lambda cfg: SimpleNamespace(moe_config=cfg)),
        patch.object(
            moe_comm_method, "DeepGemmFusedMC2CommImpl", side_effect=lambda cfg: SimpleNamespace(moe_config=cfg)
        ),
    ):
        profile.return_value.supports.return_value = True
        moe_comm_method.setup_moe_comm_method(moe_config, quant_type, packed_weights=packed)
        assert moe_config.deepgemm_mega_moe is (expected_cls is not None)
        assert moe_config.mega_moe_experts_cls is expected_cls
        assert moe_config.mega_moe_backend is (spec if expected_cls is not None else None)
        assert not hasattr(group, "_mega_moe_experts_cls")
        assert req.call_count == (1 if expect_probe else 0)


def test_resolve_mega_moe_experts_cls_handles_slot_only_group():
    with (
        patch.object(moe_comm_method, "get_current_hardware_profile") as profile,
        patch.object(moe_comm_method, "deepgemm_device_supported", return_value=True),
    ):
        profile.return_value.supports.return_value = True
        spec = MEGA_MOE_BACKENDS[DEEPGEMM_MEGA_MOE_BACKEND]
        assert moe_comm_method.resolve_mega_moe_experts_cls(object(), spec) is DeepGemmExperts


def test_backend_guards_reject_28core_deepgemm_and_w8a8_deepep():
    config, ascend, _ = _make_config()
    group = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object(), _megamoe_cube_counts=(28, 28))
    layer_a8w4 = _make_layer(mma_type="fp8xfp4")
    layer_w8a8 = _make_layer(mma_type="fp8xfp8")
    with (
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=ascend),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "is_activation_4bit_mega_moe_requested", return_value=False),
        patch.object(deepgemm_mega_moe, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
    ):
        with pytest.raises(RuntimeError, match="deepep_mega_moe"):
            DeepGemmExperts(layer_a8w4)
        with pytest.raises(ValueError, match="MXFP4"):
            deepep_mega_moe.DeepEpMegaMoEExperts(layer_w8a8)


@pytest.mark.parametrize(
    "reports",
    [
        [("fp8_fp4_mega_moe", 16), ("fp8_fp4_mega_moe", 32)],
        [("fp8_fp4_mega_moe", 16), "ModuleNotFoundError: missing deep_ep_experimental"],
    ],
    ids=["capacity-mismatch", "peer-import-error"],
)
def test_require_deepep_mega_moe_rejects_inconsistent_ranks(reports):
    group = SimpleNamespace(world_size=2, cpu_group=object())

    def gather(dst, obj, group):
        dst[:] = reports

    with (
        patch.object(deepep_mega_moe, "_deepep_runtime_capabilities", return_value=reports[0]),
        patch.object(torch.distributed, "all_gather_object", side_effect=gather),
        pytest.raises(RuntimeError, match="unavailable or inconsistent"),
    ):
        deepep_mega_moe.require_deepep_mega_moe(group)


@pytest.mark.parametrize(
    ("uses_ll", "use_a4", "call_backend", "ll_error", "enable_eplb", "eplb_mode", "expected_layouts", "expect_err"),
    [
        (True, False, "mte", None, True, "dynamic", ["a8w4_ll", "ll"], None),
        (True, True, "mte", None, True, "dynamic", ["a4w4_ll", "ll"], None),
        (
            True,
            False,
            "mte",
            ValueError("unsupported layout"),
            True,
            "dynamic",
            ["a8w4_ll", "tiled", "auto"],
            "_ll_panels",
        ),
        (True, False, "mte", ValueError("unsupported layout"), True, "static", ["a8w4_ll", "tiled", "auto"], None),
        (False, False, "urma", None, False, None, ["legacy", "auto"], None),
        (False, False, "mte", None, False, None, ["tiled", "auto"], None),
        (False, True, "mte", None, False, None, ["a4w4_nd", "a4w4_nd"], None),
    ],
    ids=[
        "ll-a8w4",
        "ll-a4w4",
        "ll-fallback-reject-dyn-eplb",
        "ll-fallback-static-eplb",
        "wave-urma",
        "wave-mte",
        "wave-a4w4",
    ],
)
def test_deepep_weight_packing_and_ll_eplb_guard(
    uses_ll, use_a4, call_backend, ll_error, enable_eplb, eplb_mode, expected_layouts, expect_err
):
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    config, ascend, _ = _make_config(max_tokens=16, use_a4=use_a4, enable_eplb=enable_eplb, eplb_mode=eplb_mode)
    group = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object())
    layer = _make_layer(with_eplb=enable_eplb)

    def fail_on_ll(shared, layout, options):
        if ll_error is not None and layout.endswith("ll"):
            raise ll_error

    _, calls, modules = _make_fake_mm(uses_ll=uses_ll, transform_side_effect=fail_on_ll, call_backend=call_backend)
    modules["deep_gemm_pod"] = None  # Verify 28-core A4W4 never imports deep_gemm_pod.
    with (
        patch.dict(sys.modules, modules),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=ascend),
        patch.object(deepep_mega_moe, "get_ascend_config", return_value=ascend),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "is_activation_4bit_mega_moe_requested", return_value=use_a4),
        patch.object(deepgemm_mega_moe, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=MagicMock()),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        if expect_err is not None:
            with pytest.raises(ValueError, match=expect_err):
                deepep_mega_moe.DeepEpMegaMoEExperts(layer)
        else:
            experts = deepep_mega_moe.DeepEpMegaMoEExperts(layer)
            assert experts.buffer.variable_token_counts is True
            assert experts.buffer.route_weight_before_quant is True
            assert layer._shared_holder.megamoe_shared_weights_ready is True
    assert [layout for _, layout, _ in calls] == expected_layouts


def test_deepep_symm_buffer_base_reuse_and_missing_base_error():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    config, ascend, _ = _make_config(max_tokens=2048)
    group = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object())
    target_layer = _make_layer(num_experts=8, topk=2)
    draft_layer = _make_layer(num_experts=4, topk=1)

    _, _, modules = _make_fake_mm()
    with (
        patch.dict(sys.modules, modules),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=ascend),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "is_activation_4bit_mega_moe_requested", return_value=False),
        patch.object(deepgemm_mega_moe, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=MagicMock()),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        target = deepep_mega_moe.DeepEpMegaMoEExperts(target_layer)
        draft = deepep_mega_moe.DeepEpMegaMoEExperts(draft_layer)
        assert target.buffer.base is None
        assert target.buffer.route_weight_before_quant is False
        assert draft.buffer.base is target.buffer

    class LegacySymmBuffer(FakeSymmBuffer):
        def __init__(self, group, num_experts, max_tokens, topk, hidden, intermediate, **kwargs):
            super().__init__(group, num_experts, max_tokens, topk, hidden, intermediate)

    assert deepep_mega_moe._supports_symm_buffer_base(LegacySymmBuffer) is True

    class NoBaseSymmBuffer(FakeSymmBuffer):
        def __init__(
            self,
            group,
            num_experts,
            max_tokens,
            topk,
            hidden,
            intermediate,
            num_shared_experts=0,
            mma_type="fp8xfp4",
            ranks_per_node=0,
            route_weight_before_quant=False,
            variable_token_counts=False,
        ):
            super().__init__(group, num_experts, max_tokens, topk, hidden, intermediate)

    group2 = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object())
    _, _, modules2 = _make_fake_mm(symm_cls=NoBaseSymmBuffer)
    with (
        patch.dict(sys.modules, modules2),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=ascend),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group2),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "is_activation_4bit_mega_moe_requested", return_value=False),
        patch.object(deepgemm_mega_moe, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=MagicMock()),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        deepep_mega_moe.DeepEpMegaMoEExperts(_make_layer(num_experts=8, topk=2))
        with pytest.raises(RuntimeError, match="base="):
            deepep_mega_moe.DeepEpMegaMoEExperts(_make_layer(num_experts=4, topk=1))


def test_deepep_apply_zero_copy_int32_routing_and_zero_token_masked_row():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    config, ascend, _ = _make_config(max_tokens=16)
    group = SimpleNamespace(world_size=2, device_group=object(), cpu_group=object())
    layer = _make_layer(num_experts=128, num_local_experts=4, num_logical_experts=128, topk=3, with_eplb=True)
    mm, _, modules = _make_fake_mm()

    def fake_gate(x, weight, topk, *args, out, **kwargs):
        gate_ids, routed_weights = out
        assert gate_ids.dtype == torch.int64
        gate_ids.copy_(torch.tensor([[1, 3, 5], [2, 0, 4]], dtype=torch.int64))
        routed_weights.fill_(0.5)

    with (
        patch.dict(sys.modules, modules),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=config),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=ascend),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "is_activation_4bit_mega_moe_requested", return_value=False),
        patch.object(deepgemm_mega_moe, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=fake_gate),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
        patch.object(deepgemm_mega_moe, "map_to_physical_for_ascend", side_effect=lambda ids, table: ids + 1),
        patch.object(deepgemm_mega_moe.torch_npu, "npu_dynamic_mx_quant", create=True) as quant,
    ):
        experts = deepep_mega_moe.DeepEpMegaMoEExperts(layer)
        x = torch.zeros((2, 128), dtype=torch.bfloat16)
        preq = experts.mx_activation_output(x)
        gate = SimpleNamespace(weight=torch.zeros((128, 128), dtype=torch.bfloat16), e_score_correction_bias=None)
        res = experts.apply(layer, x, None, None, gate=gate, prequantized_mx=preq)
        quant.assert_not_called()
        assert res.routed_out.shape == (2, 128)
        assert experts.buffer.topk_idx.dtype == torch.int32
        torch.testing.assert_close(experts.buffer.topk_idx[:2], torch.tensor([[2, 4, 6], [3, 1, 5]], dtype=torch.int32))

        empty_res = experts.apply(layer, torch.zeros((0, 128), dtype=torch.bfloat16), None, None)
        assert empty_res.routed_out.shape == (0, 128)
        assert mm.fp8_fp4_mega_moe.call_args.args[0].shape == (1, 128)
        assert (experts.buffer.topk_idx[:1] == -1).all()
        assert (experts.buffer.x_sf[:1] == 127).all()


def test_w4a8_mxfp4_process_weights_uses_resolved_experts_cls():
    sentinel = object()
    custom_cls = MagicMock(return_value=sentinel)
    layer = SimpleNamespace(
        _mxfp4_transformed=False,
        moe_config=SimpleNamespace(
            deepgemm_mega_moe=True,
            mega_moe_experts_cls=custom_cls,
            ep_group=SimpleNamespace(),
        ),
    )
    method = AscendW4A8MXFP4DynamicFusedMoEMethod.__new__(AscendW4A8MXFP4DynamicFusedMoEMethod)
    method.process_weights_after_loading(layer)
    custom_cls.assert_called_once_with(layer)
    assert layer._deepgemm_mega_moe is sentinel
    assert layer._mxfp4_transformed is True

    fallback_sentinel = object()
    fallback_layer = SimpleNamespace(
        _mxfp4_transformed=False,
        moe_config=SimpleNamespace(deepgemm_mega_moe=True, ep_group=SimpleNamespace()),
    )
    with patch.object(deepgemm_mega_moe, "DeepGemmExperts", return_value=fallback_sentinel) as dg_cls:
        method.process_weights_after_loading(fallback_layer)
    dg_cls.assert_called_once_with(fallback_layer)
    assert fallback_layer._deepgemm_mega_moe is fallback_sentinel
    assert fallback_layer._mxfp4_transformed is True
