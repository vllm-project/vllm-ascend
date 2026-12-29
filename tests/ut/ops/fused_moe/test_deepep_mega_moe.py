# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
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
    is_activation_4bit_mega_moe_requested,
    is_deepep_mega_moe_requested,
    is_deepgemm_mega_moe_requested,
    is_optimized_deepgemm_mega_moe_requested,
)
from vllm_ascend.ops.fused_moe import deepep_mega_moe, deepgemm_mega_moe, moe_comm_method
from vllm_ascend.ops.fused_moe.deepep_mega_moe import DeepEpMegaMoEExperts
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts, DeepGemmPackedWeights
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


class FakeSymmBuffer:
    instances: list["FakeSymmBuffer"] = []

    def __init__(
        self,
        device_group,
        num_experts,
        num_max_tokens_per_rank,
        topk,
        hidden,
        intermediate,
        *,
        num_shared_experts=0,
        mma_type="fp8xfp4",
        ranks_per_node=1,
        route_weight_before_quant=False,
        variable_token_counts=False,
        base=None,
        uses_ll=False,
    ):
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.mma_type = mma_type
        self.ranks_per_node = ranks_per_node
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.base = base
        self.uses_ll = uses_ll
        self.x = torch.zeros((num_max_tokens_per_rank, hidden), dtype=torch.float8_e4m3fn)
        self.x_sf = torch.zeros((num_max_tokens_per_rank, hidden // 32), dtype=torch.uint8)
        self.x_fp4 = torch.zeros((num_max_tokens_per_rank, hidden // 2), dtype=torch.uint8)
        self.x_fp4_sf = torch.zeros((num_max_tokens_per_rank, hidden // 32), dtype=torch.uint8)
        self.topk_idx = torch.zeros((num_max_tokens_per_rank, topk), dtype=torch.int32)
        self.topk_weights = torch.zeros((num_max_tokens_per_rank, topk), dtype=torch.float32)
        FakeSymmBuffer.instances.append(self)

    def mhc_outputs(self, count: int, *, use_a4: bool = False) -> dict[str, torch.Tensor]:
        return {
            "y_fp8": self.x[:count],
            "y_fp8_routed_sf": self.x_sf[:count].view(torch.int16),
            "y_fp4": self.x_fp4[:count].view(torch.int8),
            "y_routed_sf": self.x_fp4_sf[:count].view(torch.int16),
        }


def _make_config(*, moe_backend=DEEPEP_MEGA_MOE_BACKEND, enable_eplb=False, max_tokens=16):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        parallel_config=SimpleNamespace(
            expert_placement_strategy="linear",
            use_ubatching=False,
            enable_eplb=enable_eplb,
        ),
        lora_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
    )


def _make_ascend_config(*, eplb_mode="dynamic"):
    return SimpleNamespace(
        rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False),
        eplb_config=SimpleNamespace(mode=eplb_mode),
        enable_force_eplb=False,
        force_eplb_peak_to_mean=1.0,
    )


def _make_layer(
    *,
    num_experts=8,
    num_local_experts=4,
    num_shared_experts=1,
    hidden=128,
    intermediate=64,
    topk=2,
    mma_type="fp8xfp4",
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

    router = SimpleNamespace(
        eplb_state=None,
        bias_vl=None,
        routed_scaling_factor=1.0,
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
        num_logical_experts=num_experts,
        experts_per_token=topk,
        swiglu_limit=None,
        activation="silu",
        deepgemm_packed_weights=DeepGemmPackedWeights(num_shared_experts=num_shared_experts, mma_type=mma_type),
    )
    return SimpleNamespace(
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
        _deepgemm_mega_moe_shared_experts=(lambda: shared_mod) if shared_mod is not None else None,
    )


def _make_fake_mm(*, uses_ll=False, call_backend="mte", transform_side_effect=None):
    calls: list[tuple[bool, str, dict[str, Any]]] = []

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
    mm.SymmBuffer = BoundSymmBuffer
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


def test_platform_registers_deepep_backends_and_config_predicates():
    backends = NPUPlatform.get_moe_backends()
    assert backends[DEEPGEMM_MEGA_MOE_OPT_BACKEND] is DeepGemmExperts
    assert backends[DEEPEP_MEGA_MOE_BACKEND] is DeepEpMegaMoEExperts
    assert backends[DEEPEP_MEGA_MOE_OPT_BACKEND] is DeepEpMegaMoEExperts

    cases = [
        (DEEPEP_MEGA_MOE_BACKEND, True, True, False, False),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, True, True, True, False),
        (DEEPGEMM_MEGA_MOE_BACKEND, True, False, False, False),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, True, False, True, True),
        ("auto", False, False, False, False),
    ]
    with patch("vllm.platforms.current_platform", NPUPlatform):
        for name, fused, is_deepep, is_a4, is_opt_dg in cases:
            cfg = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=name))
            assert is_deepgemm_mega_moe_requested(cfg) is fused
            assert is_deepep_mega_moe_requested(cfg) is is_deepep
            assert is_activation_4bit_mega_moe_requested(cfg) is is_a4
            assert is_optimized_deepgemm_mega_moe_requested(cfg) is is_opt_dg


@pytest.mark.parametrize(
    ("backend_name", "quant_type", "mma_type", "dg_supported", "expected_cls"),
    [
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", False, DeepEpMegaMoEExperts),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", True, DeepEpMegaMoEExperts),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", True, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", True, DeepGemmExperts),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", False, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", True, DeepGemmExperts),
    ],
)
def test_setup_moe_comm_method_peer_routing_and_w8a8_coexistence(
    backend_name, quant_type, mma_type, dg_supported, expected_cls
):
    cfg = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=backend_name))
    moe_config = SimpleNamespace(
        ep_size=4,
        ep_group=SimpleNamespace(world_size=4, rank_in_group=0, cpu_group="cpu"),
        num_experts=8,
        num_local_experts=2,
        deepgemm_mega_moe=False,
    )
    packed = DeepGemmPackedWeights(num_shared_experts=1, mma_type=mma_type)
    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=cfg),
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(moe_comm_method, "get_current_hardware_profile") as profile,
        patch.object(moe_comm_method, "deepgemm_device_supported", return_value=dg_supported),
        patch.object(moe_comm_method, "AlltoAllCommImpl", side_effect=lambda c: ("a2a", c)),
        patch.object(moe_comm_method, "AllGatherCommImpl", side_effect=lambda c: ("ag", c)),
        patch.object(moe_comm_method, "MC2CommImpl", side_effect=lambda c: ("mc2", c)),
        patch.object(moe_comm_method, "FusedMC2CommImpl", side_effect=lambda c: ("fmc2", c)),
        patch.object(moe_comm_method, "DeepGemmFusedMC2CommImpl", side_effect=lambda c: ("dg_fmc2", c)),
        patch.dict(moe_comm_method._MoECommMethods, {}, clear=True),
    ):
        profile.return_value.supports.return_value = True
        moe_comm_method.setup_moe_comm_method(moe_config, quant_type=quant_type, packed_weights=packed)

    assert moe_config.mega_moe_experts_cls is expected_cls
    assert moe_config.deepgemm_mega_moe is (expected_cls is not None)


@pytest.mark.parametrize(
    ("uses_ll", "backend_name", "call_backend", "ll_err", "enable_eplb", "eplb_mode", "expected_layouts", "expect_err"),
    [
        (False, DEEPEP_MEGA_MOE_BACKEND, "mte", False, False, "dynamic", ["tiled", "auto"], False),
        (False, DEEPEP_MEGA_MOE_BACKEND, "urma", False, False, "dynamic", ["legacy", "auto"], False),
        (False, DEEPEP_MEGA_MOE_OPT_BACKEND, "mte", False, False, "dynamic", ["a4w4_nd", "a4w4_nd"], False),
        (True, DEEPEP_MEGA_MOE_BACKEND, "mte", False, True, "dynamic", ["a8w4_ll", "ll"], False),
        (True, DEEPEP_MEGA_MOE_BACKEND, "mte", True, True, "dynamic", ["a8w4_ll", "tiled", "auto"], True),
        (True, DEEPEP_MEGA_MOE_BACKEND, "mte", True, True, "static", ["a8w4_ll", "tiled", "auto"], False),
    ],
)
def test_deepep_weight_packing_and_ll_eplb_guard(
    uses_ll, backend_name, call_backend, ll_err, enable_eplb, eplb_mode, expected_layouts, expect_err
):
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    FakeSymmBuffer.instances.clear()

    def maybe_fail(shared, layout, options):
        if ll_err and layout.endswith("_ll"):
            raise ValueError("unsupported layout")

    _, calls, modules = _make_fake_mm(uses_ll=uses_ll, call_backend=call_backend, transform_side_effect=maybe_fail)
    group = SimpleNamespace(world_size=4, device_group="dev", cpu_group="cpu")
    cfg = _make_config(moe_backend=backend_name, enable_eplb=enable_eplb)
    with (
        patch.dict(sys.modules, modules),
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=_make_ascend_config(eplb_mode=eplb_mode)),
        patch.object(deepep_mega_moe, "get_ascend_config", return_value=_make_ascend_config(eplb_mode=eplb_mode)),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=MagicMock()),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        if expect_err:
            with pytest.raises(ValueError, match="dynamic EPLB"):
                DeepEpMegaMoEExperts(_make_layer())
        else:
            DeepEpMegaMoEExperts(_make_layer())
    assert [layout for _, layout, _ in calls] == expected_layouts


def test_deepep_symm_buffer_base_reuse_and_apply():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    FakeSymmBuffer.instances.clear()
    mm, _, modules = _make_fake_mm()
    group = SimpleNamespace(world_size=4, device_group="dev", cpu_group="cpu")
    cfg = _make_config(moe_backend=DEEPEP_MEGA_MOE_BACKEND)
    with (
        patch.dict(sys.modules, {**modules, "deep_gemm_pod": None}),
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=_make_ascend_config()),
        patch.object(deepep_mega_moe, "get_ascend_config", return_value=_make_ascend_config()),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=MagicMock()),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        target1 = DeepEpMegaMoEExperts(_make_layer(num_experts=8, topk=2))
        target2 = DeepEpMegaMoEExperts(_make_layer(num_experts=8, topk=2))
        draft = DeepEpMegaMoEExperts(_make_layer(num_experts=4, num_local_experts=2, topk=1))

        assert target1.buffer is target2.buffer
        assert draft.buffer is not target1.buffer
        assert draft.buffer.base is target1.buffer
        assert target1.buffer.variable_token_counts is True

        # Zero-token masked row path
        empty_x = torch.empty((0, 128), dtype=torch.bfloat16)
        res = target1.apply(
            _make_layer(),
            empty_x,
            torch.empty((0, 2), dtype=torch.float32),
            torch.empty((0, 2), dtype=torch.int32),
        )
        assert res.routed_out.shape == (0, 128)
        assert target1.buffer.topk_idx[0].tolist() == [-1, -1]
        assert mm.fp8_fp4_mega_moe.call_args.args[0].shape == (1, 128)


def test_deepep_opt_a4_mx_activation_output_and_masked_row():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    FakeSymmBuffer.instances.clear()
    mm, _, modules = _make_fake_mm()
    group = SimpleNamespace(world_size=4, device_group="dev", cpu_group="cpu")
    cfg = _make_config(moe_backend=DEEPEP_MEGA_MOE_OPT_BACKEND)
    with (
        patch.dict(sys.modules, {**modules, "deep_gemm_pod": None}),
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(deepgemm_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepgemm_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepgemm_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepgemm_mega_moe, "get_ascend_config", return_value=_make_ascend_config()),
        patch.object(deepep_mega_moe, "get_ascend_config", return_value=_make_ascend_config()),
        patch.object(deepep_mega_moe, "load_deepgemm_mega_gate", return_value=MagicMock()),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        experts = DeepEpMegaMoEExperts(_make_layer(num_experts=8, topk=2))
        x = torch.zeros((4, 128), dtype=torch.bfloat16)
        mx = experts.mx_activation_output(x)
        assert mx is not None and len(mx) == 4
        assert mx[0].dtype == torch.float8_e4m3fn
        assert mx[1].dtype == torch.int16
        assert mx[2].dtype == torch.int8
        assert mx[3].dtype == torch.int16

        res = experts.apply(
            _make_layer(num_experts=8, topk=2),
            torch.empty((0, 128), dtype=torch.bfloat16),
            torch.empty((0, 2), dtype=torch.float32),
            torch.empty((0, 2), dtype=torch.int32),
        )
        assert res.routed_out.shape == (0, 128)
        assert experts.buffer.x_fp4[0].sum().item() == 0
        assert experts.buffer.x_fp4_sf[0].view(torch.uint8).tolist() == [127] * 4
        mm.fp4_fp4_mega_moe.assert_called_once()


def test_w4a8_mxfp4_process_weights_uses_resolved_experts_cls():
    custom_cls = MagicMock(return_value="custom-experts")
    layer = SimpleNamespace(
        _mxfp4_transformed=False,
        moe_config=SimpleNamespace(deepgemm_mega_moe=True, mega_moe_experts_cls=custom_cls),
    )
    AscendW4A8MXFPDynamicFusedMoEMethod.process_weights_after_loading(MagicMock(), layer)
    custom_cls.assert_called_once_with(layer)
    assert layer._deepgemm_mega_moe == "custom-experts"
    assert layer._mxfp4_transformed is True
