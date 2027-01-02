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
from vllm_ascend.device import device_config
from vllm_ascend.device.hardware_profile import HardwareCapability, MoECommPolicy
from vllm_ascend.ops.fused_moe import deepep_mega_moe
from vllm_ascend.ops.fused_moe.deepep_mega_moe import DeepEpMegaMoEExperts
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmPackedWeights
from vllm_ascend.platform import NPUPlatform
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


def _make_layer(
    *,
    num_experts=8,
    num_local_experts=4,
    hidden=128,
    intermediate=64,
    topk=2,
    num_shared_experts=1,
    shared_scale_fp32=False,
    router=None,
    fold_scale=1.0,
):
    shared = None
    if num_shared_experts:
        if shared_scale_fp32:
            gate_up_scale = torch.nn.Parameter(torch.full((1, 1), 2.0, dtype=torch.float32), False)
            down_scale = torch.nn.Parameter(torch.full((1, 1), 2.0, dtype=torch.float32), False)
        else:
            gate_up_scale = _param((2 * intermediate * num_shared_experts, hidden // 32), torch.uint8, 127)
            down_scale = _param((hidden, intermediate * num_shared_experts // 32), torch.uint8, 127)
        shared = SimpleNamespace(
            layer=SimpleNamespace(
                gate_up_proj=SimpleNamespace(
                    weight=_param((2 * intermediate * num_shared_experts, hidden), torch.float8_e4m3fn),
                    weight_scale=gate_up_scale,
                ),
                down_proj=SimpleNamespace(
                    weight=_param((hidden, intermediate * num_shared_experts), torch.float8_e4m3fn),
                    weight_scale=down_scale,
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
            deepgemm_packed_weights=DeepGemmPackedWeights(num_shared_experts=num_shared_experts, mma_type="fp8xfp4"),
        ),
        apply_router_weight_on_input=False,
        ascend_megamoe_fold_scale=fold_scale,
        router=router,
        w13_weight=_param((num_local_experts, 2 * intermediate, hidden // 2), torch.uint8),
        w13_weight_scale=_param((num_local_experts, 2 * intermediate, hidden // 32), torch.uint8, 127),
        w2_weight=_param((num_local_experts, hidden, intermediate // 2), torch.uint8),
        w2_weight_scale=_param((num_local_experts, hidden, intermediate // 32), torch.uint8, 127),
        _deepgemm_mega_moe_shared_experts=(lambda: shared) if shared is not None else None,
    )


def _fake_mx_quant(x: torch.Tensor, *, dst_type: Any):
    rows, hidden = x.shape
    if dst_type == torch.float8_e4m3fn:
        return (
            torch.full((rows, hidden), 3, dtype=torch.uint8).view(torch.float8_e4m3fn),
            torch.full((rows, hidden // 32), 129, dtype=torch.uint8),
        )
    return (
        torch.full((rows, hidden // 2), 5, dtype=torch.uint8),
        torch.full((rows, hidden // 32), 131, dtype=torch.uint8),
    )


@contextmanager
def _deepep_env(
    *,
    moe_backend=DEEPEP_MEGA_MOE_BACKEND,
    uses_ll=False,
    call_backend="mte",
    enable_force_eplb=False,
):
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
        enable_force_eplb=enable_force_eplb,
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


def test_deepep_and_deepgemm_config_predicates():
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
    ("npu_attr", "expected"),
    [
        (None, None),
        (
            SimpleNamespace(
                current_device=lambda: 0, get_device_properties=lambda _: SimpleNamespace(cube_core_num=28)
            ),
            28,
        ),
        (SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda _: SimpleNamespace()), None),
        (
            SimpleNamespace(
                current_device=lambda: 0,
                get_device_properties=MagicMock(side_effect=RuntimeError("no npu")),
            ),
            None,
        ),
    ],
)
def test_get_npu_cube_core_num(monkeypatch, npu_attr, expected):
    if npu_attr is None:
        monkeypatch.delattr(torch, "npu", raising=False)
    else:
        monkeypatch.setattr(torch, "npu", npu_attr, raising=False)
    assert device_config.get_npu_cube_core_num() == expected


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
        afc.record_deepgemm_moe_layer("layer0", True)
        assert model_config.__dict__["deepgemm_moe_layers"] == {"layer0": True}
        assert afc.select_moe_comm_method(256, vllm_config) is MoECommType.FUSED_MC2

        afc.record_deepgemm_moe_layer("layer1", False)
        default_route, overrides = afc.select_target_moe_comm_routes(256, vllm_config)
        assert default_route is MoECommType.ALLTOALL
        assert overrides == {"layer0": MoECommType.FUSED_MC2}

        with afc.mrv2_draft_routing_context(draft_ctx_cfg):
            afc.record_deepgemm_moe_layer("d0", True)
            afc.record_deepgemm_moe_layer("d1", False)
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
        assert target1.buffer.x_sf[0].tolist() == [127] * 4
        if backend_name == DEEPEP_MEGA_MOE_OPT_BACKEND:
            assert target1.buffer.x_fp4_sf[0].tolist() == [127] * 4
        assert getattr(mm, kernel_name).call_args.args[0].shape == (1, 128)


def test_deepep_apply_fp8_non_empty_no_shared_and_eplb_reset():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    router = SimpleNamespace(eplb_state=SimpleNamespace(expert_replica_routing_table=torch.arange(8)))
    layer = _make_layer(num_shared_experts=0, router=router, fold_scale=0.5)
    x = torch.ones((2, 128), dtype=torch.bfloat16)
    topk_weights = torch.full((2, 2), 2.0, dtype=torch.float32)
    topk_ids = torch.tensor([[1, 3], [2, 5]], dtype=torch.int32)
    with (
        _deepep_env() as (mm, _),
        patch.object(deepep_mega_moe.torch_npu, "npu_dynamic_mx_quant", side_effect=_fake_mx_quant, create=True) as q,
    ):
        experts = DeepEpMegaMoEExperts(layer)
        assert experts.shared_l1_weights is None and experts.expert_tokens is not None
        experts.expert_tokens.fill_(7)
        res = experts.apply(layer, x, topk_weights, topk_ids)
    q.assert_called_once_with(x, dst_type=torch.float8_e4m3fn)
    assert res.routed_out.shape == (2, 128) and res.expert_tokens is experts.expert_tokens
    assert experts.expert_tokens.tolist() == [0, 0, 0, 0]
    assert experts.buffer.topk_idx[:2].tolist() == [[1, 3], [2, 5]]
    assert experts.buffer.topk_weights[:2].tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert experts.buffer.x[:2].view(torch.uint8).eq(3).all()
    assert experts.buffer.x_sf[:2].eq(129).all()
    assert mm.fp8_fp4_mega_moe.call_args.args[0].shape == (2, 128)


def test_deepep_apply_a4_mega_gate_prequant_and_fp32_shared_scale():
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    router = SimpleNamespace(
        bias_vl=None,
        routed_scaling_factor=1.5,
        eplb_state=SimpleNamespace(expert_replica_routing_table=torch.arange(8)),
    )
    layer = _make_layer(shared_scale_fp32=True, router=router)
    gate = SimpleNamespace(weight=torch.zeros((8, 128), dtype=torch.bfloat16), e_score_correction_bias=None)
    x = torch.ones((2, 128), dtype=torch.bfloat16)

    def fake_gate(*_args, out, **_kwargs):
        gate_ids, routed_w = out
        assert gate_ids.dtype == torch.int64
        gate_ids.copy_(torch.tensor([[0, 1], [2, 3]], dtype=torch.int64))
        routed_w.fill_(0.5)

    with (
        _deepep_env(moe_backend=DEEPEP_MEGA_MOE_OPT_BACKEND, enable_force_eplb=True) as (mm, _),
        patch.object(deepep_mega_moe.torch_npu, "float4_e2m1fn_x2", "float4_e2m1fn_x2", create=True),
        patch.object(deepep_mega_moe.torch_npu, "npu_dynamic_mx_quant", side_effect=_fake_mx_quant, create=True) as q,
        patch.object(
            deepep_mega_moe,
            "get_force_eplb_topk",
            return_value=torch.tensor([[4, 5], [6, 7]], dtype=torch.int64),
        ),
        patch.object(deepep_mega_moe, "map_to_physical_for_ascend", side_effect=lambda ids, _tbl: ids - 1),
    ):
        experts = DeepEpMegaMoEExperts(layer)
        assert layer._deepgemm_mega_moe_shared_experts().layer.gate_up_proj.weight_scale.view(torch.uint8).eq(128).all()
        experts.mega_gate = fake_gate

        mx = experts.mx_activation_output(x)
        assert mx is not None
        experts.apply(layer, x, None, None, gate=gate, prequantized_mx=mx)
        q.assert_not_called()
        assert experts.buffer.topk_idx[:2].dtype == torch.int32
        assert experts.buffer.topk_idx[:2].tolist() == [[3, 4], [5, 6]]
        mm.fp4_fp4_mega_moe.assert_called_once()

        bad_mx = tuple(t.clone() for t in mx)
        with pytest.raises(RuntimeError, match="outside its symmetric buffer"):
            experts.apply(layer, x, None, None, gate=gate, prequantized_mx=bad_mx)

        experts.apply(layer, x, None, None, gate=gate, prequantized_mx=None)
        assert q.call_count == 2
        assert experts.buffer.x_fp4[:2].eq(5).all()
        assert experts.buffer.x_fp4_sf[:2].eq(131).all()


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
