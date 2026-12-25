# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

from vllm_ascend._310p.fused_moe.fused_moe import (
    AscendRoutedExperts310,
    AscendUnquantizedFusedMoEMethod310,
)
from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.patch.platform import patch_fused_moe
from vllm_ascend.utils import vllm_version_is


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

    # Unregistered OOT and None pass through untouched.
    with patch.dict(op_registry_oot, {}, clear=True):
        assert patch_fused_moe._adapt_routed_experts_cls(None) is None
        assert patch_fused_moe._adapt_routed_experts_cls(_CustomRoutedExperts) is _CustomRoutedExperts

    # Standard OOT: MRO order, cache hit, no downgrade of subclasses, base identity.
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
        adapted_std = original_factory.call_args.kwargs["routed_experts_cls"]
        assert result is runner
        assert adapted_std.__mro__[:4] == (adapted_std, _CustomRoutedExperts, AscendRoutedExperts, RoutedExperts)
        assert adapted_std.__init__ is AscendRoutedExperts.__init__
        assert adapted_std.weight_loader is _CustomRoutedExperts.weight_loader
        assert original_factory.call_args.kwargs["routed_experts_args"]["n_shared_experts"] == 2
        assert patch_fused_moe._adapt_routed_experts_cls(_CustomRoutedExperts) is adapted_std
        assert patch_fused_moe._adapt_routed_experts_cls(AscendRoutedExperts) is AscendRoutedExperts
        assert patch_fused_moe._adapt_routed_experts_cls(AscendRoutedExperts310) is AscendRoutedExperts310
        assert patch_fused_moe._adapt_routed_experts_cls(RoutedExperts) is RoutedExperts

    # Class-specific OOT registration is preserved without renaming.
    with patch.dict(
        op_registry_oot,
        {"RoutedExperts": AscendRoutedExperts310, "_CustomRoutedExperts": AscendRoutedExperts},
        clear=True,
    ):
        assert patch_fused_moe._adapt_routed_experts_cls(_CustomRoutedExperts) is _CustomRoutedExperts

    # Switching to 310P OOT isolates the composition cache key.
    with patch.dict(op_registry_oot, {"RoutedExperts": AscendRoutedExperts310}, clear=True):
        assert patch_fused_moe._adapt_routed_experts_cls(_CustomRoutedExperts) is not adapted_std


@pytest.mark.parametrize("routed_experts_cls", [AscendRoutedExperts, _CustomRoutedExperts])
def test_factory_real_dispatch_preserves_310p_routed_experts(routed_experts_cls):
    vllm_config = VllmConfig()
    init_ascend_config(vllm_config)
    try:
        with (
            patch.dict(op_registry_oot, {"RoutedExperts": AscendRoutedExperts310}, clear=True),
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
                routed_experts_cls=routed_experts_cls,
            )
    finally:
        clear_ascend_config()

    experts = runner.routed_experts
    if routed_experts_cls is _CustomRoutedExperts:
        assert isinstance(experts, _CustomRoutedExperts)
        assert isinstance(experts, AscendRoutedExperts310)
        assert experts.weight_loader() == "custom-loader"
    else:
        assert type(experts) is AscendRoutedExperts310
    assert type(experts.quant_method) is AscendUnquantizedFusedMoEMethod310


@pytest.mark.parametrize(
    ("extra_kwargs", "match"),
    [
        pytest.param({"has_bias": True}, "expert biases", id="has-bias"),
        pytest.param({"activation": "swigluoai"}, "swigluoai", id="unsupported-activation"),
    ],
)
def test_factory_real_dispatch_rejects_unsupported_310p_unquantized_config(extra_kwargs, match):
    vllm_config = VllmConfig()
    init_ascend_config(vllm_config)
    try:
        with (
            patch.dict(op_registry_oot, {"RoutedExperts": AscendRoutedExperts310}, clear=True),
            set_current_vllm_config(vllm_config),
            pytest.raises(NotImplementedError, match=match),
        ):
            patch_fused_moe._ascend_FusedMoE(
                num_experts=4,
                top_k=2,
                hidden_size=16,
                intermediate_size=32,
                params_dtype=torch.float16,
                tp_size=1,
                dp_size=1,
                pcp_size=1,
                routed_experts_cls=_CustomRoutedExperts,
                **extra_kwargs,
            )
    finally:
        clear_ascend_config()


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
    from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode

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
    if vllm_version_is("0.35.0"):
        from vllm.model_executor.models import bailing_moe_v3 as ling  # type: ignore[import-not-found]
    else:
        from vllm.models.bailing_v3.common import model as ling  # type: ignore[import-not-found]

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
