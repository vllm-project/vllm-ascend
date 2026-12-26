# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.model_executor.layers.fused_moe.layer as _fused_moe_layer
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.expert_substitution import SubstitutedRoutedExperts
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState
from vllm_ascend.ops.fused_moe import fused_moe as fused_moe_module
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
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


class _AscendRoutedExperts310Stub(AscendRoutedExperts):
    pass


class _OwnOotRoutedExperts(RoutedExperts):
    pass


class _OwnOotAscendImpl(_OwnOotRoutedExperts, AscendRoutedExperts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.own_oot_init_ran = True


class _OwnOotNonAscendImpl(_OwnOotRoutedExperts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.own_oot_init_ran = True


@contextmanager
def _worker_moe_boundaries():
    single_rank_group = SimpleNamespace(world_size=1, rank_in_group=0)

    def _fake_setup_moe_comm_method(moe_config, *_args, **_kwargs):
        moe_config.deepgemm_mega_moe = False

    with (
        patch.object(fused_moe_module, "get_tp_group", return_value=single_rank_group),
        patch.object(fused_moe_module, "get_dp_group", return_value=single_rank_group),
        patch.object(fused_moe_module, "setup_moe_comm_method", side_effect=_fake_setup_moe_comm_method),
        patch.object(fused_moe_module, "get_moe_comm_method", return_value=None),
    ):
        yield


def _build_real_moe(vllm_config: VllmConfig, **overrides):
    params: dict[str, Any] = {
        "num_experts": 4,
        "top_k": 2,
        "hidden_size": 16,
        "intermediate_size": 32,
        "params_dtype": torch.float16,
        "tp_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
    }
    params.update(overrides)
    with set_current_vllm_config(vllm_config):
        return patch_fused_moe._ascend_FusedMoE(**params)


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
    assert kwargs["routed_experts_args"] is None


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
    assert kwargs["routed_experts_args"] is None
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


@pytest.mark.parametrize(
    ("routed_experts_cls", "expected_cls"),
    [
        (None, RoutedExperts),
        (RoutedExperts, RoutedExperts),
        (_CustomRoutedExperts, _CustomRoutedExperts),
    ],
)
def test_factory_real_dispatch_when_oot_unregistered(routed_experts_cls, expected_cls):
    vllm_config = VllmConfig()
    shared_experts = torch.nn.Linear(16, 16, bias=False)

    with patch.dict(op_registry_oot, {}, clear=True):
        runner = _build_real_moe(
            vllm_config,
            n_shared_experts=1,
            shared_experts=shared_experts,
            routed_scaling_factor=2.5,
            routed_scale_mode=RoutedScaleMode.OUTPUT,
            routed_experts_cls=routed_experts_cls,
        )

    assert type(runner) is MoERunner
    assert type(runner.routed_experts) is expected_cls
    assert not hasattr(runner.routed_experts, "n_shared_experts")
    assert runner.routed_scale_mode is RoutedScaleMode.OUTPUT


@pytest.mark.parametrize(
    (
        "oot_entries",
        "routed_experts_cls",
        "n_shared_experts",
        "routed_experts_args",
        "expected_runner_cls",
        "expected_bases",
        "expected_exact_cls",
        "expected_n_shared",
    ),
    [
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": AscendRoutedExperts},
            None,
            None,
            None,
            AscendMoERunner,
            (AscendRoutedExperts,),
            AscendRoutedExperts,
            0,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": AscendRoutedExperts},
            None,
            2,
            None,
            AscendMoERunner,
            (AscendRoutedExperts,),
            AscendRoutedExperts,
            2,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": AscendRoutedExperts},
            None,
            None,
            {"n_shared_experts": 2},
            AscendMoERunner,
            (AscendRoutedExperts,),
            AscendRoutedExperts,
            2,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": AscendRoutedExperts},
            None,
            0,
            {"n_shared_experts": 2},
            AscendMoERunner,
            (AscendRoutedExperts,),
            AscendRoutedExperts,
            0,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": _AscendRoutedExperts310Stub},
            None,
            2,
            None,
            AscendMoERunner,
            (_AscendRoutedExperts310Stub,),
            _AscendRoutedExperts310Stub,
            2,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": _AscendRoutedExperts310Stub},
            AscendRoutedExperts,
            2,
            None,
            AscendMoERunner,
            (_AscendRoutedExperts310Stub,),
            _AscendRoutedExperts310Stub,
            2,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": AscendRoutedExperts},
            _CustomRoutedExperts,
            2,
            None,
            AscendMoERunner,
            (_CustomRoutedExperts, AscendRoutedExperts),
            None,
            2,
        ),
        (
            {"MoERunner": AscendMoERunner, "RoutedExperts": _AscendRoutedExperts310Stub},
            _CustomRoutedExperts,
            2,
            None,
            AscendMoERunner,
            (_CustomRoutedExperts, _AscendRoutedExperts310Stub),
            None,
            2,
        ),
        (
            {
                "MoERunner": AscendMoERunner,
                "RoutedExperts": AscendRoutedExperts,
                "_OwnOotRoutedExperts": _OwnOotAscendImpl,
            },
            _OwnOotRoutedExperts,
            2,
            None,
            AscendMoERunner,
            (_OwnOotAscendImpl,),
            _OwnOotAscendImpl,
            2,
        ),
        (
            {
                "RoutedExperts": AscendRoutedExperts,
                "_OwnOotRoutedExperts": _OwnOotNonAscendImpl,
            },
            _OwnOotRoutedExperts,
            2,
            None,
            MoERunner,
            (_OwnOotNonAscendImpl,),
            _OwnOotNonAscendImpl,
            None,
        ),
    ],
)
def test_factory_real_dispatch_with_worker_oot(
    oot_entries,
    routed_experts_cls,
    n_shared_experts,
    routed_experts_args,
    expected_runner_cls,
    expected_bases,
    expected_exact_cls,
    expected_n_shared,
):
    caller_routed_experts_args = dict(routed_experts_args) if routed_experts_args is not None else None
    vllm_config = VllmConfig()
    init_ascend_config(vllm_config)
    try:
        with (
            patch.dict(op_registry_oot, oot_entries, clear=True),
            _worker_moe_boundaries(),
        ):
            runner = _build_real_moe(
                vllm_config,
                routed_experts_cls=routed_experts_cls,
                n_shared_experts=n_shared_experts,
                routed_experts_args=routed_experts_args,
            )
    finally:
        clear_ascend_config()

    if caller_routed_experts_args is not None:
        assert routed_experts_args == caller_routed_experts_args

    experts = runner.routed_experts
    assert type(runner) is expected_runner_cls
    if expected_exact_cls is not None:
        assert type(experts) is expected_exact_cls
    for base_cls in expected_bases:
        assert isinstance(experts, base_cls)
    assert hasattr(experts, "w13_weight")
    if routed_experts_cls is _CustomRoutedExperts:
        assert experts.weight_loader() == "custom-loader"
    if routed_experts_cls is _OwnOotRoutedExperts:
        assert experts.own_oot_init_ran is True
    if expected_n_shared is None:
        assert not hasattr(experts, "n_shared_experts")
    else:
        assert experts.n_shared_experts == expected_n_shared


@pytest.mark.parametrize("oot_entries", [{}, {"RoutedExperts": AscendRoutedExperts}])
@pytest.mark.parametrize("routed_experts_cls", [None, RoutedExperts])
@pytest.mark.parametrize("n_shared_experts", [None, 2])
def test_factory_real_dispatch_with_expert_substitution(oot_entries, routed_experts_cls, n_shared_experts):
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

    # Omit `MoERunner -> AscendMoERunner` here: `AscendMoERunner` does not yet
    # implement expert substitution (`SubstitutedRoutedExperts` lacks `quant_type`),
    # which is out of scope for this `patch_fused_moe` fix.
    real_make_sub = _fused_moe_layer.make_expert_substitution
    make_sub_calls = 0

    def _counting_make_sub(*args, **kwargs):
        nonlocal make_sub_calls
        make_sub_calls += 1
        return real_make_sub(*args, **kwargs)

    init_ascend_config(VllmConfig())
    try:
        with (
            patch.dict(op_registry_oot, oot_entries, clear=True),
            patch.object(_fused_moe_layer, "make_expert_substitution", side_effect=_counting_make_sub),
            patch.object(UnquantizedFusedMoEMethod, "is_monolithic", False),
        ):
            runner = _build_real_moe(
                sub_vllm_config,
                prefix="model.layers.0.mlp.experts",
                routed_experts_cls=routed_experts_cls,
                n_shared_experts=n_shared_experts,
            )
    finally:
        clear_ascend_config()

    assert type(runner) is MoERunner
    assert type(runner.routed_experts) is SubstitutedRoutedExperts
    assert not hasattr(runner.routed_experts, "n_shared_experts")
    assert make_sub_calls == 1
