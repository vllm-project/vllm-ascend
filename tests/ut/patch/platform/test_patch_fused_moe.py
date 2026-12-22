# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.expert_substitution import SubstitutedRoutedExperts
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.patch.platform import patch_fused_moe


class _Router:
    def __init__(self) -> None:
        self.eplb_state = None

    def _apply_eplb_mapping(self, topk_ids: torch.Tensor) -> torch.Tensor:
        return topk_ids

    def _validate_eplb_state(self) -> None:
        return None


class _CustomRoutedExperts(RoutedExperts):
    def weight_loader(self):
        return "custom-loader"


class _CustomInitRoutedExperts(RoutedExperts):
    def __init__(self, *args, custom_flag: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_flag = custom_flag


class _AscendRoutedExperts310Stub(AscendRoutedExperts):
    pass


class _ClosedAscendSubclass(AscendRoutedExperts):
    def __init__(self, *args):
        super().__init__(*args)


class _PosOnlyAscendSubclass(AscendRoutedExperts):
    def __init__(self, n_shared_experts, /):
        super().__init__(n_shared_experts=n_shared_experts)


class _ExplicitNonAscendRoutedExperts(RoutedExperts):
    def __init__(self, *args, n_shared_experts: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_shared_experts = n_shared_experts


class _OwnOotRoutedExperts(RoutedExperts):
    pass


class _OwnOotAscendImpl(AscendRoutedExperts):
    pass


class _OwnOotNonAscendImpl(RoutedExperts):
    pass


def test_factory_adapts_only_the_returned_router():
    router = _Router()
    untouched_router = _Router()
    runner = SimpleNamespace(router=router)
    original_factory = MagicMock(return_value=runner)

    with (
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
    ):
        result = patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            router=router,
            enable_eplb=True,
            num_redundant_experts=2,
        )

    assert result is runner
    assert original_factory.call_args.kwargs["enable_eplb"] is True
    assert original_factory.call_args.kwargs["num_redundant_experts"] == 2
    assert isinstance(router.eplb_state, AscendEplbLayerState)
    assert getattr(router._apply_eplb_mapping, "__func__", None) is patch_fused_moe._ascend_apply_eplb_mapping
    assert getattr(untouched_router._apply_eplb_mapping, "__func__", None) is _Router._apply_eplb_mapping


def test_adapted_router_uses_ascend_mapping_operation():
    router = _Router()
    patch_fused_moe._adapt_eplb_router(router, enable_eplb=True)
    assert isinstance(router.eplb_state, AscendEplbLayerState)
    router.eplb_state.expert_replica_routing_table = torch.tensor([[0, 1]], dtype=torch.int32)
    router.eplb_state.expert_load_view = torch.zeros(2, dtype=torch.int32)
    router.eplb_state.should_record_tensor = torch.tensor(True)
    router.eplb_state.num_unpadded_tokens_tensors = [torch.tensor(1, dtype=torch.int32)]
    topk_ids = torch.tensor([[1]], dtype=torch.int32)
    physical_ids = torch.tensor([[0]], dtype=torch.int32)

    with patch.object(
        patch_fused_moe.torch.ops.vllm,
        "ascend_eplb_map_to_physical",
        return_value=physical_ids,
    ) as mapping_op:
        result = router._apply_eplb_mapping(topk_ids)

    assert result is physical_ids
    mapping_op.assert_called_once_with(
        topk_ids,
        router.eplb_state.expert_replica_routing_table,
    )


def test_factory_passes_hash_table_only_through_upstream_path():
    hash_indices_table = torch.tensor([[1, 3]], dtype=torch.int32)
    router = _Router()
    runner = SimpleNamespace(router=router)
    original_factory = MagicMock(return_value=runner)

    with (
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
    ):
        patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            router=router,
            hash_indices_table=hash_indices_table,
        )

    kwargs = original_factory.call_args.kwargs
    assert kwargs["hash_indices_table"] is hash_indices_table
    assert "tid2eid" not in kwargs["routed_experts_args"]


def test_factory_keeps_vision_bias_in_ascend_router_only():
    bias_vl = torch.arange(8, dtype=torch.float32)
    router = _Router()
    runner = SimpleNamespace(router=router)
    original_factory = MagicMock(return_value=runner)
    router_factory = MagicMock(return_value=router)

    with (
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
        patch.object(patch_fused_moe, "create_ascend_fused_moe_router", router_factory),
    ):
        patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            bias_vl=bias_vl,
            image_sentinel_lo=129257,
        )

    router_kwargs = router_factory.call_args.kwargs
    assert router_kwargs["bias_vl"] is bias_vl
    assert router_kwargs["image_sentinel_lo"] == 129257
    factory_kwargs = original_factory.call_args.kwargs
    assert "bias_vl" not in factory_kwargs
    assert "image_sentinel_lo" not in factory_kwargs


def test_factory_composes_custom_routed_experts_with_ascend_contract():
    router = _Router()
    runner = SimpleNamespace(router=router)
    original_factory = MagicMock(return_value=runner)

    with (
        patch.dict(op_registry_oot, {"RoutedExperts": AscendRoutedExperts}, clear=True),
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
    ):
        result = patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            router=router,
            n_shared_experts=2,
            routed_experts_cls=_CustomRoutedExperts,
        )
        adapted_cls_cached = patch_fused_moe._adapt_routed_experts_cls(_CustomRoutedExperts)
        ascend_cls_passthrough = patch_fused_moe._adapt_routed_experts_cls(AscendRoutedExperts)

    assert result is runner
    kwargs = original_factory.call_args.kwargs
    adapted_cls = kwargs["routed_experts_cls"]
    assert adapted_cls.__mro__[:4] == (
        adapted_cls,
        _CustomRoutedExperts,
        AscendRoutedExperts,
        RoutedExperts,
    )
    assert adapted_cls.__init__ is AscendRoutedExperts.__init__
    assert adapted_cls.weight_loader is _CustomRoutedExperts.weight_loader
    assert kwargs["routed_experts_args"]["n_shared_experts"] == 2
    assert adapted_cls_cached is adapted_cls
    assert ascend_cls_passthrough is AscendRoutedExperts


@pytest.mark.parametrize("scale_output", [False, True])
@pytest.mark.parametrize("guard_shared", [False, True])
def test_factory_maps_legacy_scaling_to_the_active_native_contract(scale_output, guard_shared):
    router = _Router()
    router_factory = MagicMock(return_value=router)
    original_factory = MagicMock(return_value=SimpleNamespace(router=router))
    with (
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
        patch.object(patch_fused_moe, "create_ascend_fused_moe_router", router_factory),
    ):
        patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            routed_scaling_factor=2.0,
            apply_routed_scale_to_output=scale_output,
            divide_shared_output_in_fp16=guard_shared,
        )
    kwargs = original_factory.call_args.kwargs
    mode = kwargs["routed_scale_mode"]
    assert mode.value == (
        "output_fp16_guard" if scale_output and guard_shared else "output" if scale_output else "router"
    )
    assert "apply_routed_scale_to_output" not in kwargs
    assert "divide_shared_output_in_fp16" not in kwargs
    scales_output = mode.scales_output
    assert router_factory.call_args.kwargs["routed_scaling_factor"] == (1.0 if scales_output else 2.0)


@pytest.mark.parametrize("mode_name", ["ROUTER", "OUTPUT", "OUTPUT_FP16_GUARD"])
def test_factory_preserves_native_scaling_modes(mode_name):
    router = _Router()
    router_factory = MagicMock(return_value=router)
    original_factory = MagicMock(return_value=SimpleNamespace(router=router))
    scaling: dict[str, Any] = {}
    scaling["routed_scale_mode"] = RoutedScaleMode[mode_name]
    with (
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
        patch.object(patch_fused_moe, "create_ascend_fused_moe_router", router_factory),
    ):
        patch_fused_moe._ascend_FusedMoE(num_experts=8, top_k=2, routed_scaling_factor=2.0, **scaling)
    kwargs = original_factory.call_args.kwargs
    assert kwargs["routed_scale_mode"] is scaling["routed_scale_mode"]
    assert "apply_routed_scale_to_output" not in kwargs
    assert router_factory.call_args.kwargs["routed_scaling_factor"] == (2.0 if mode_name == "ROUTER" else 1.0)


def test_ling_routed_experts_use_swiglustep_only_for_a_configured_limit():
    # Build the real Ling MoE block. vLLM 0.33.0 passes activation="silu" and the
    # Ascend factory moves a layer with a limit to swiglustep (vllm#65088); later
    # vLLM chooses it in the model. Any other caller keeps the activation it asked for.
    from vllm.model_executor.models import bailing_moe_v3 as ling

    config = SimpleNamespace(
        num_experts=8,
        num_experts_per_tok=2,
        hidden_size=16,
        moe_intermediate_size=8,
        moe_shared_expert_intermediate_size=8,
        num_shared_experts=1,
        n_group=1,
        topk_group=1,
        expert_swiglu_limit_list=[0, 4.0],
    )
    original_factory = MagicMock(return_value=SimpleNamespace(router=_Router()))

    with (
        patch.object(ling, "GateLinear"),
        patch.object(ling, "BailingMoeV3MLP"),
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
        patch.object(patch_fused_moe, "create_ascend_fused_moe_router", return_value=_Router()),
    ):
        activations = []
        for layer_id in (0, 1):
            ling.BailingMoeV3MoE(config, layer_id=layer_id)
            activations.append(original_factory.call_args.kwargs["activation"])
        patch_fused_moe._ascend_FusedMoE(num_experts=8, top_k=2, activation="silu", swiglu_limit=4.0)
        activations.append(original_factory.call_args.kwargs["activation"])

    assert activations == ["silu", "swiglustep", "silu"]


@pytest.mark.parametrize(
    ("oot_entries", "routed_experts_cls", "expect_forwarded", "expect_oot_base"),
    [
        ({}, None, False, None),
        ({}, RoutedExperts, False, None),
        ({}, _CustomRoutedExperts, False, None),
        ({}, _CustomInitRoutedExperts, False, None),
        ({}, _ExplicitNonAscendRoutedExperts, False, None),
        ({}, AscendRoutedExperts, True, None),
        ({}, _ClosedAscendSubclass, False, None),
        ({}, _PosOnlyAscendSubclass, False, None),
        ({"RoutedExperts": AscendRoutedExperts}, None, True, None),
        ({"RoutedExperts": AscendRoutedExperts}, RoutedExperts, True, None),
        ({"RoutedExperts": AscendRoutedExperts}, _CustomRoutedExperts, True, AscendRoutedExperts),
        ({"RoutedExperts": AscendRoutedExperts}, _CustomInitRoutedExperts, True, AscendRoutedExperts),
        ({"RoutedExperts": _AscendRoutedExperts310Stub}, None, True, None),
        ({"RoutedExperts": _AscendRoutedExperts310Stub}, AscendRoutedExperts, True, None),
        ({"RoutedExperts": _AscendRoutedExperts310Stub}, _CustomRoutedExperts, True, _AscendRoutedExperts310Stub),
        (
            {"RoutedExperts": AscendRoutedExperts, "_OwnOotRoutedExperts": _OwnOotAscendImpl},
            _OwnOotRoutedExperts,
            True,
            None,
        ),
        (
            {"RoutedExperts": AscendRoutedExperts, "_OwnOotRoutedExperts": _OwnOotNonAscendImpl},
            _OwnOotRoutedExperts,
            False,
            None,
        ),
    ],
)
def test_factory_forwards_n_shared_experts_only_when_supported(
    oot_entries,
    routed_experts_cls,
    expect_forwarded,
    expect_oot_base,
):
    router = _Router()
    original_factory = MagicMock(return_value=SimpleNamespace(router=router))

    with (
        patch.dict(op_registry_oot, oot_entries, clear=True),
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
    ):
        patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            router=router,
            n_shared_experts=2,
            routed_experts_cls=routed_experts_cls,
        )

    kwargs = original_factory.call_args.kwargs
    assert kwargs["n_shared_experts"] == 2
    if expect_forwarded:
        assert kwargs["routed_experts_args"]["n_shared_experts"] == 2
    else:
        assert "n_shared_experts" not in kwargs["routed_experts_args"]
    if expect_oot_base is not None:
        adapted_cls = kwargs["routed_experts_cls"]
        assert issubclass(adapted_cls, routed_experts_cls)
        assert issubclass(adapted_cls, expect_oot_base)
    else:
        assert kwargs["routed_experts_cls"] is routed_experts_cls


def test_factory_preserves_routed_experts_args_when_top_level_n_shared_experts_is_none():
    router = _Router()
    original_factory = MagicMock(return_value=SimpleNamespace(router=router))

    with (
        patch.dict(op_registry_oot, {"RoutedExperts": AscendRoutedExperts}, clear=True),
        patch.object(patch_fused_moe, "_original_FusedMoE", original_factory),
    ):
        patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            router=router,
            routed_experts_args={"n_shared_experts": 2},
        )
        preserved = original_factory.call_args.kwargs["routed_experts_args"]["n_shared_experts"]

        patch_fused_moe._ascend_FusedMoE(
            num_experts=8,
            top_k=2,
            router=router,
            n_shared_experts=0,
            routed_experts_args={"n_shared_experts": 2},
        )
        overridden_zero = original_factory.call_args.kwargs["routed_experts_args"]["n_shared_experts"]

    assert preserved == 2
    assert overridden_zero == 0


def test_factory_constructs_upstream_moe_runner_when_oot_unregistered():
    vllm_config = VllmConfig()
    shared_experts = torch.nn.Linear(16, 16, bias=False)

    with (
        patch.dict(op_registry_oot, {}, clear=True),
        set_current_vllm_config(vllm_config),
    ):
        runner = patch_fused_moe._ascend_FusedMoE(
            num_experts=4,
            top_k=2,
            hidden_size=16,
            intermediate_size=32,
            params_dtype=torch.float16,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            n_shared_experts=1,
            shared_experts=shared_experts,
            routed_scaling_factor=2.5,
            routed_scale_mode=RoutedScaleMode.OUTPUT,
        )

    assert type(runner) is MoERunner
    assert type(runner.routed_experts) is RoutedExperts
    assert runner.routed_scale_mode is RoutedScaleMode.OUTPUT


@pytest.mark.parametrize("n_shared_experts", [None, 2])
def test_factory_real_dispatch_with_ascend_oot_and_expert_substitution(n_shared_experts):
    base_vllm_config = VllmConfig()
    # Provide both v0.35.0 (`approximate_experts`) and main (`moe_sparsity_config`)
    # metadata so real `make_expert_substitution` triggers on both vLLM lanes.
    sub_hf_config = SimpleNamespace(
        approximate_experts={"0": [1]},
        quantization_config={
            "moe_sparsity_config": {"method": "novice", "num_experts": [3]},
        },
    )
    sub_vllm_config = VllmConfig()
    sub_vllm_config.model_config = SimpleNamespace(
        dtype=torch.float16,
        hf_config=sub_hf_config,
        hf_text_config=sub_hf_config,
    )

    init_ascend_config(base_vllm_config)
    try:
        with patch.dict(op_registry_oot, {"RoutedExperts": AscendRoutedExperts}, clear=True):
            with set_current_vllm_config(base_vllm_config):
                default_runner = patch_fused_moe._ascend_FusedMoE(
                    num_experts=4,
                    top_k=2,
                    hidden_size=16,
                    intermediate_size=32,
                    params_dtype=torch.float16,
                    tp_size=1,
                    dp_size=1,
                    pcp_size=1,
                    n_shared_experts=2,
                )

            with (
                set_current_vllm_config(sub_vllm_config),
                patch.object(UnquantizedFusedMoEMethod, "is_monolithic", False),
            ):
                substituted_runner = patch_fused_moe._ascend_FusedMoE(
                    num_experts=4,
                    top_k=2,
                    hidden_size=16,
                    intermediate_size=32,
                    params_dtype=torch.float16,
                    tp_size=1,
                    dp_size=1,
                    pcp_size=1,
                    prefix="model.layers.0.mlp.experts",
                    n_shared_experts=n_shared_experts,
                )
    finally:
        clear_ascend_config()

    assert type(default_runner.routed_experts) is AscendRoutedExperts
    assert default_runner.routed_experts.n_shared_experts == 2
    assert type(substituted_runner.routed_experts) is SubstitutedRoutedExperts
