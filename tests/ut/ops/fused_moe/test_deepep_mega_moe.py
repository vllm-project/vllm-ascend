# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.ascend_config import (
    DEEPEP_MEGA_MOE_BACKEND,
    DEEPEP_MEGA_MOE_OPT_BACKEND,
    DEEPGEMM_MEGA_MOE_BACKEND,
    DEEPGEMM_MEGA_MOE_OPT_BACKEND,
    is_deepep_mega_moe_requested,
    is_deepgemm_mega_moe_requested,
    is_fused_mega_moe_requested,
    is_optimized_deepep_mega_moe_requested,
    is_optimized_deepgemm_mega_moe_requested,
)
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, MoECommPolicy
from vllm_ascend.ops.fused_moe import deepep_mega_moe, moe_comm_method
from vllm_ascend.ops.fused_moe.deepep_mega_moe import DeepEpMegaMoEExperts, DeepEpPackedWeights
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts, DeepGemmPackedWeights
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


class FakeSymmBuffer:
    def __init__(
        self,
        _group,
        _experts,
        cap,
        topk,
        hidden,
        _inter,
        *,
        mma_type="fp8xfp4",
        variable_token_counts=False,
        base=None,
        uses_ll=False,
        **_kwargs,
    ):
        self.num_max_tokens_per_rank = cap
        self.mma_type = mma_type
        self.variable_token_counts = variable_token_counts
        self.route_weight_before_quant = _kwargs.get("route_weight_before_quant")
        self.base = base
        self.uses_ll = uses_ll
        self.x = torch.zeros((cap, hidden), dtype=torch.float8_e4m3fn)
        self.x_sf = torch.zeros((cap, hidden // 32), dtype=torch.uint8)
        self.x_fp4 = torch.zeros((cap, hidden // 2), dtype=torch.uint8)
        self.x_fp4_sf = torch.zeros((cap, hidden // 32), dtype=torch.uint8)
        self.topk_idx = torch.zeros((cap, topk), dtype=torch.int32)
        self.topk_weights = torch.zeros((cap, topk), dtype=torch.float32)

    def mhc_outputs(self, count: int, *, use_a4: bool = False) -> dict[str, torch.Tensor]:
        return {
            "y_fp8": self.x[:count],
            "y_fp8_routed_sf": self.x_sf[:count].view(torch.int16),
            "y_fp4": self.x_fp4[:count].view(torch.int8),
            "y_routed_sf": self.x_fp4_sf[:count].view(torch.int16),
        }


def _param(shape: tuple[int, ...], dtype: torch.dtype, fill: int = 0) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.full(shape, fill, dtype=dtype) if fill else torch.zeros(shape, dtype=dtype), False)


def _make_layer(*, num_experts=8, num_local_experts=4, hidden=128, intermediate=64, topk=2):
    shared = SimpleNamespace(
        layer=SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=_param((2 * intermediate, hidden), torch.float8_e4m3fn),
                weight_scale=_param((2 * intermediate, hidden // 32), torch.uint8, 127),
            ),
            down_proj=SimpleNamespace(
                weight=_param((hidden, intermediate), torch.float8_e4m3fn),
                weight_scale=_param((hidden, intermediate // 32), torch.uint8, 127),
            ),
        )
    )
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            num_logical_experts=num_experts,
            experts_per_token=topk,
            swiglu_limit=None,
            activation="silu",
            deepep_packed_weights=DeepEpPackedWeights(num_shared_experts=1, mma_type="fp8xfp4"),
        ),
        apply_router_weight_on_input=False,
        router=None,
        w13_weight=_param((num_local_experts, 2 * intermediate, hidden // 2), torch.uint8),
        w13_weight_scale=_param((num_local_experts, 2 * intermediate, hidden // 32), torch.uint8, 127),
        w2_weight=_param((num_local_experts, hidden, intermediate // 2), torch.uint8),
        w2_weight_scale=_param((num_local_experts, hidden, intermediate // 32), torch.uint8, 127),
        _deepep_mega_moe_shared_experts=lambda: shared,
    )


@contextmanager
def _deepep_env(*, moe_backend=DEEPEP_MEGA_MOE_BACKEND, uses_ll=False, call_backend="mte"):
    layouts: list[str] = []

    def transform(first, second, *, shared=False, layout="auto", **options):
        layouts.append(layout)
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

    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        parallel_config=SimpleNamespace(expert_placement_strategy="linear", use_ubatching=False, enable_eplb=False),
        lora_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
    )
    ascend_cfg = SimpleNamespace(
        rl_config=SimpleNamespace(enabled=False, sleep_mode_extra_cleanup=False),
        enable_force_eplb=False,
        force_eplb_peak_to_mean=1.0,
    )
    group = SimpleNamespace(world_size=4, device_group="dev", cpu_group="cpu", _deepep_supported=True)
    modules: dict[str, Any] = {
        "deep_ep_experimental": pkg,
        "deep_ep_experimental.megamoe": mm,
        "deep_ep_experimental.megamoe.backend": backend_mod,
    }
    with (
        patch.dict(sys.modules, modules),
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(deepep_mega_moe, "get_current_vllm_config", return_value=cfg),
        patch.object(deepep_mega_moe, "get_ep_group", return_value=group),
        patch.object(deepep_mega_moe, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(deepep_mega_moe, "get_ascend_config", return_value=ascend_cfg),
        patch.object(
            deepep_mega_moe, "load_deepgemm_for_flashmla", return_value=SimpleNamespace(bf16_mega_gate=MagicMock())
        ),
        patch.object(deepep_mega_moe, "get_node_count", return_value=1),
    ):
        yield mm, layouts


def test_platform_registers_deepep_backends_and_config_predicates():
    backends = NPUPlatform.get_moe_backends()
    assert backends[DEEPGEMM_MEGA_MOE_BACKEND] is DeepGemmExperts
    assert backends[DEEPGEMM_MEGA_MOE_OPT_BACKEND] is DeepGemmExperts
    assert backends[DEEPEP_MEGA_MOE_BACKEND] is DeepEpMegaMoEExperts
    assert backends[DEEPEP_MEGA_MOE_OPT_BACKEND] is DeepEpMegaMoEExperts

    cases = [
        (DEEPEP_MEGA_MOE_BACKEND, True, False, False, True, False),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, True, False, False, True, True),
        (DEEPGEMM_MEGA_MOE_BACKEND, True, True, False, False, False),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, True, True, True, False, False),
        ("auto", False, False, False, False, False),
    ]
    with patch("vllm.platforms.current_platform", NPUPlatform):
        for name, fused, is_deepgemm, is_opt_dg, is_deepep, is_opt_de in cases:
            cfg = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=name))
            assert is_fused_mega_moe_requested(cfg) is fused
            assert is_deepgemm_mega_moe_requested(cfg) is is_deepgemm
            assert is_optimized_deepgemm_mega_moe_requested(cfg) is is_opt_dg
            assert is_deepep_mega_moe_requested(cfg) is is_deepep
            assert is_optimized_deepep_mega_moe_requested(cfg) is is_opt_de


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([28, 28, 28, 28], True),
        ([32, 32, 32, 32], True),
        ([36, 36, 36, 36], True),
        ([28, 32, 28, 32], False),
        ([32, 36], False),
        ([None, None], False),
        ([28, None], False),
        ([0, 0], False),
        ([-1, -1], False),
        ([24, 24], False),
    ],
)
def test_deepep_device_supported(counts, expected):
    group = SimpleNamespace(world_size=len(counts), cpu_group="cpu")

    def fake_all_gather(output, _obj, group=None):
        output[:] = counts

    with (
        patch.object(deepep_mega_moe, "get_npu_cube_core_num", return_value=counts[0]),
        patch("torch.distributed.all_gather_object", side_effect=fake_all_gather) as gather_mock,
    ):
        assert deepep_mega_moe.deepep_device_supported(group) is expected
        assert deepep_mega_moe.deepep_device_supported(group) is expected
        assert gather_mock.call_count == 1


def test_deepep_experts_rejects_unsupported_cube_cores():
    with (
        _deepep_env() as (mm, _),
        patch.object(deepep_mega_moe, "deepep_device_supported", return_value=False),
    ):
        mm.SymmBuffer = MagicMock()
        with pytest.raises(RuntimeError, match="homogeneous EP ranks"):
            DeepEpMegaMoEExperts(_make_layer())
        mm.SymmBuffer.assert_not_called()


@pytest.mark.parametrize(
    (
        "backend_name",
        "quant_type",
        "mma_type",
        "dg_supported",
        "deepep_supported",
        "expected_deepgemm",
        "expected_deepep",
        "expected_comm_tag",
    ),
    [
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", False, True, False, True, "de_fmc2"),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", True, False, False, False, "fmc2"),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", True, True, False, True, "de_fmc2"),
        (DEEPEP_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", True, True, False, False, "fmc2"),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", True, False, True, False, "dg_fmc2"),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W4A8MXFP, "fp8xfp4", False, True, False, False, "fmc2"),
        (DEEPGEMM_MEGA_MOE_BACKEND, QuantType.W8A8MXFP, "fp8xfp8", True, False, True, False, "dg_fmc2"),
    ],
)
def test_setup_moe_comm_method_peer_routing(
    backend_name,
    quant_type,
    mma_type,
    dg_supported,
    deepep_supported,
    expected_deepgemm,
    expected_deepep,
    expected_comm_tag,
):
    cfg = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=backend_name))
    moe_config = SimpleNamespace(
        ep_size=4,
        ep_group=SimpleNamespace(world_size=4, rank_in_group=0, cpu_group="cpu"),
        num_experts=8,
        num_local_experts=2,
        deepgemm_mega_moe=False,
        deepep_mega_moe=False,
    )
    dg_packed = DeepGemmPackedWeights(num_shared_experts=1, mma_type=mma_type)
    de_packed = DeepEpPackedWeights(num_shared_experts=1, mma_type=mma_type)
    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=cfg),
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(moe_comm_method, "get_current_hardware_profile") as profile,
        patch.object(moe_comm_method, "deepgemm_device_supported", return_value=dg_supported),
        patch.object(moe_comm_method, "deepep_device_supported", return_value=deepep_supported),
        patch.object(moe_comm_method, "AlltoAllCommImpl", side_effect=lambda c: ("a2a", c)),
        patch.object(moe_comm_method, "AllGatherCommImpl", side_effect=lambda c: ("ag", c)),
        patch.object(moe_comm_method, "MC2CommImpl", side_effect=lambda c: ("mc2", c)),
        patch.object(moe_comm_method, "FusedMC2CommImpl", side_effect=lambda c: ("fmc2", c)),
        patch.object(moe_comm_method, "DeepGemmFusedMC2CommImpl", side_effect=lambda c: ("dg_fmc2", c)),
        patch.object(moe_comm_method, "DeepEpFusedMC2CommImpl", side_effect=lambda c: ("de_fmc2", c)),
        patch.dict(moe_comm_method._MoECommMethods, {}, clear=True),
    ):
        profile.return_value.supports.side_effect = lambda cap: (
            cap is HardwareCapability.DEEPEP_MEGA_MOE
            if backend_name in (DEEPEP_MEGA_MOE_BACKEND, DEEPEP_MEGA_MOE_OPT_BACKEND)
            else cap is HardwareCapability.DEEPGEMM_MEGA_MOE
        )
        moe_comm_method.setup_moe_comm_method(
            moe_config,
            quant_type=quant_type,
            packed_weights=dg_packed,
            deepep_packed_weights=de_packed,
        )
        selected = moe_comm_method.get_moe_comm_method(MoECommType.FUSED_MC2, moe_config)

    assert moe_config.deepgemm_mega_moe is expected_deepgemm
    assert moe_config.deepep_mega_moe is expected_deepep
    assert selected is not None and selected[0] == expected_comm_tag


def test_deepep_comm_impl_dispatches_to_deepep_experts():
    comm = object.__new__(moe_comm_method.DeepEpFusedMC2CommImpl)
    experts = MagicMock()
    experts.apply.return_value = "result"
    layer = SimpleNamespace(_deepep_mega_moe=experts)
    fused_input = SimpleNamespace(layer=layer, hidden_states="x", topk_weights="w", topk_ids="i")
    assert comm.fused_experts(fused_input) == "result"
    experts.apply.assert_called_once_with(layer, "x", "w", "i")


def test_record_deepep_moe_layer_and_route_selection():
    model_config = SimpleNamespace()
    draft_model_config = SimpleNamespace(
        draft_moe_quant_types={"d0": QuantType.W4A8MXFP, "d1": QuantType.NONE},
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=SimpleNamespace(draft_model_config=draft_model_config),
        kernel_config=SimpleNamespace(moe_backend=DEEPEP_MEGA_MOE_BACKEND),
        parallel_config=SimpleNamespace(enable_expert_parallel=True, tensor_parallel_size=1),
        lora_config=None,
    )
    draft_ctx_cfg = SimpleNamespace(
        model_config=draft_model_config,
        kernel_config=SimpleNamespace(moe_backend=DEEPEP_MEGA_MOE_BACKEND),
    )
    profile = SimpleNamespace(
        moe_comm_policy=MoECommPolicy.CAPACITY_AND_WORLD_SIZE,
        supports=lambda cap: cap is HardwareCapability.CANN_MEGAMOE_MXFP,
    )
    with (
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(afc, "get_current_vllm_config_or_none", return_value=vllm_config),
        patch.object(afc, "get_current_hardware_profile", return_value=profile),
        patch.object(afc, "get_ep_group", return_value=SimpleNamespace(world_size=4)),
        patch.object(afc, "get_standard_mc2_capacity", return_value=128),
        patch.object(afc, "is_moe_model", return_value=True),
        patch.object(afc, "is_drafter_moe_model", return_value=True),
        patch.object(afc, "requires_per_route_post_gemm2", return_value=False),
        patch.dict(
            afc._MOE_COMM_SELECTORS,
            {MoECommPolicy.CAPACITY_AND_WORLD_SIZE: lambda *args: MoECommType.ALLTOALL},
        ),
    ):
        afc.record_deepep_moe_layer("layer0", True)
        assert "deepgemm_moe_layers" not in model_config.__dict__
        assert model_config.__dict__["deepep_moe_layers"] == {"layer0": True}
        assert afc.select_moe_comm_method(256, vllm_config) is MoECommType.FUSED_MC2

        afc.record_deepep_moe_layer("layer1", False)
        default_route, overrides = afc.select_target_moe_comm_routes(256, vllm_config)
        assert default_route is MoECommType.ALLTOALL
        assert overrides == {"layer0": MoECommType.FUSED_MC2}

        with afc.mrv2_draft_routing_context(draft_ctx_cfg):
            afc.record_deepep_moe_layer("d0", True)
            afc.record_deepep_moe_layer("d1", False)
        assert "deepgemm_moe_layers" not in draft_model_config.__dict__
        draft_default, draft_overrides = afc.select_draft_moe_comm_routes(256, vllm_config)
        assert draft_default is MoECommType.ALLTOALL
        assert draft_overrides == {"d0": MoECommType.FUSED_MC2, "d1": MoECommType.ALLTOALL}


@pytest.mark.parametrize(
    ("uses_ll", "backend_name", "call_backend", "expected_layouts"),
    [
        (False, DEEPEP_MEGA_MOE_BACKEND, "mte", ["tiled", "auto"]),
        (False, DEEPEP_MEGA_MOE_BACKEND, "urma", ["legacy", "auto"]),
        (False, DEEPEP_MEGA_MOE_OPT_BACKEND, "mte", ["a4w4_nd", "a4w4_nd"]),
        (True, DEEPEP_MEGA_MOE_BACKEND, "mte", ["a8w4_ll", "ll"]),
        (True, DEEPEP_MEGA_MOE_OPT_BACKEND, "mte", ["a4w4_ll", "ll"]),
    ],
)
def test_deepep_weight_packing_layouts(uses_ll, backend_name, call_backend, expected_layouts):
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    with _deepep_env(moe_backend=backend_name, uses_ll=uses_ll, call_backend=call_backend) as (_, layouts):
        DeepEpMegaMoEExperts(_make_layer())
    assert layouts == expected_layouts


@pytest.mark.parametrize(
    ("backend_name", "kernel_name", "expected_mx_len"),
    [
        (DEEPEP_MEGA_MOE_BACKEND, "fp8_fp4_mega_moe", 2),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, "fp4_fp4_mega_moe", 4),
    ],
)
def test_deepep_buffer_base_reuse_and_masked_apply(backend_name, kernel_name, expected_mx_len):
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    with _deepep_env(moe_backend=backend_name) as (mm, _):
        target1 = DeepEpMegaMoEExperts(_make_layer(num_experts=8, topk=2))
        target2 = DeepEpMegaMoEExperts(_make_layer(num_experts=8, topk=2))
        draft = DeepEpMegaMoEExperts(_make_layer(num_experts=4, num_local_experts=2, topk=1))

        assert target1.buffer is target2.buffer
        assert draft.buffer.base is target1.buffer
        assert target1.buffer.variable_token_counts is True
        assert target1.buffer.route_weight_before_quant is None

        mx = target1.mx_activation_output(torch.zeros((4, 128), dtype=torch.bfloat16))
        assert mx is not None and len(mx) == expected_mx_len

        res = target1.apply(
            _make_layer(),
            torch.empty((0, 128), dtype=torch.bfloat16),
            torch.empty((0, 2), dtype=torch.float32),
            torch.empty((0, 2), dtype=torch.int32),
        )
        assert res.routed_out.shape == (0, 128)
        assert target1.buffer.topk_idx[0].tolist() == [-1, -1]
        assert getattr(mm, kernel_name).call_args.args[0].shape == (1, 128)


def test_w4a8_mxfp4_process_weights_selects_deepep_experts():
    layer = SimpleNamespace(
        _mxfp4_transformed=False,
        moe_config=SimpleNamespace(deepep_mega_moe=True, deepgemm_mega_moe=False),
        w13_weight="w13",
        w2_weight="w2",
        w13_weight_scale="s13",
        w2_weight_scale="s2",
    )
    with patch.object(deepep_mega_moe, "DeepEpMegaMoEExperts", return_value="deepep-experts") as experts_cls:
        AscendW4A8MXFPDynamicFusedMoEMethod.process_weights_after_loading(MagicMock(), layer)
    experts_cls.assert_called_once_with(layer)
    assert layer._deepep_mega_moe == "deepep-experts"
    assert not hasattr(layer, "_deepgemm_mega_moe")
    assert layer._mxfp4_transformed is True
    assert AscendW4A8MXFPDynamicFusedMoEMethod.get_eplb_weight_views(layer) == ["w13", "w2", "s13", "s2"]
    with pytest.raises(RuntimeError, match="DeepEP MXFP4"):
        AscendW4A8MXFPDynamicFusedMoEMethod.restore_weights_for_rl_loading(MagicMock(), layer)


@pytest.mark.parametrize(
    "loader_behavior",
    [
        {"side_effect": ImportError("no deep_gemm")},
        {"side_effect": OSError("missing lib")},
        {"side_effect": RuntimeError("wheel missing")},
        {"return_value": SimpleNamespace()},
    ],
)
def test_deepep_mega_gate_degrades_gracefully_without_deepgemm(loader_behavior):
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    layer = _make_layer()
    gate = SimpleNamespace(weight=torch.zeros((8, 128), dtype=torch.bfloat16), e_score_correction_bias=None)
    hidden_states = torch.zeros((4, 128), dtype=torch.bfloat16)
    with (
        _deepep_env(),
        patch.object(deepep_mega_moe, "load_deepgemm_for_flashmla", **loader_behavior),
    ):
        experts = DeepEpMegaMoEExperts(layer)
    assert experts.mega_gate is None
    assert experts.supports_mega_gate(layer, gate, hidden_states) is False
