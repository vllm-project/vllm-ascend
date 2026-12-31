# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the MegaMoEBackend abstraction, registry, and dispatch."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import (
    DEEPEP_MEGA_MOE_BACKEND,
    DEEPEP_MEGA_MOE_OPT_BACKEND,
    DEEPGEMM_MEGA_MOE_BACKEND,
    DEEPGEMM_MEGA_MOE_OPT_BACKEND,
)
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe import deepep_mega_moe, deepgemm_mega_moe, mega_moe_backend, moe_comm_method
from vllm_ascend.ops.fused_moe.deepep_mega_moe import DeepEpMegaMoEExperts
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DeepGemmExperts, DeepGemmPackedWeights
from vllm_ascend.ops.fused_moe.mega_moe_backend import (
    MegaMoEBackend,
    build_mega_moe_experts,
    get_out_of_tree_mega_moe_backends,
    get_registered_mega_moe_backends,
    resolve_mega_moe_backend_for_layer,
)
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType


class _DummyMegaMoEBackend(MegaMoEBackend):
    created_layers: list[object] = []

    def __init__(self, layer: torch.nn.Module) -> None:
        self.layer = layer
        self.__class__.created_layers.append(layer)

    @classmethod
    def is_supported(cls, moe_config, quant_type: QuantType, packed_weights, *, backend_name: str) -> bool:
        return bool(moe_config.ep_size > 1 and packed_weights is not None and backend_name == "dummy_mega_moe")

    def supports_mega_gate(self, layer, gate, hidden_states, image_token_mask=None) -> bool:
        return False

    def mx_activation_output(self, x: torch.Tensor):
        return None

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        *,
        gate=None,
        prequantized_mx=None,
        image_token_mask=None,
    ):
        return moe_comm_method.FusedExpertsResult(routed_out=x)


def test_registered_mega_moe_backends_keeps_in_tree_backend_out_of_platform():
    platform_backends = NPUPlatform.get_moe_backends()
    assert platform_backends == get_out_of_tree_mega_moe_backends()
    assert DEEPGEMM_MEGA_MOE_BACKEND not in platform_backends
    assert platform_backends[DEEPGEMM_MEGA_MOE_OPT_BACKEND] is DeepGemmExperts
    assert platform_backends[DEEPEP_MEGA_MOE_BACKEND] is DeepEpMegaMoEExperts
    assert platform_backends[DEEPEP_MEGA_MOE_OPT_BACKEND] is DeepEpMegaMoEExperts

    with patch("vllm.platforms.current_platform", NPUPlatform):
        registered = get_registered_mega_moe_backends()
    assert registered == {
        DEEPGEMM_MEGA_MOE_BACKEND: DeepGemmExperts,
        DEEPGEMM_MEGA_MOE_OPT_BACKEND: DeepGemmExperts,
        DEEPEP_MEGA_MOE_BACKEND: DeepEpMegaMoEExperts,
        DEEPEP_MEGA_MOE_OPT_BACKEND: DeepEpMegaMoEExperts,
    }
    assert all(issubclass(cls, MegaMoEBackend) for cls in registered.values())

    class _NonMegaBackend:
        pass

    fake_platform = SimpleNamespace(
        get_moe_backends=lambda: {
            "non_mega_backend": _NonMegaBackend,
            "dummy_mega_moe": _DummyMegaMoEBackend,
        }
    )
    with patch("vllm.platforms.current_platform", fake_platform):
        filtered = get_registered_mega_moe_backends()
    assert "non_mega_backend" not in filtered
    assert filtered[DEEPGEMM_MEGA_MOE_BACKEND] is DeepGemmExperts
    assert filtered["dummy_mega_moe"] is _DummyMegaMoEBackend


@pytest.mark.parametrize(
    (
        "backend_name",
        "ep_size",
        "quant_type",
        "mma_type",
        "hw_ok",
        "dg_ok",
        "de_ok",
        "expected_cls",
    ),
    [
        (DEEPGEMM_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", True, True, False, DeepGemmExperts),
        (DEEPGEMM_MEGA_MOE_BACKEND, 4, QuantType.W8A8MXFP, "fp8xfp8", True, True, False, DeepGemmExperts),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", True, True, False, DeepGemmExperts),
        (DEEPGEMM_MEGA_MOE_OPT_BACKEND, 4, QuantType.W8A8MXFP, "fp8xfp8", True, True, False, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, 1, QuantType.W4A8MXFP, "fp8xfp4", True, True, True, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, None, True, True, True, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", False, True, True, None),
        (DEEPGEMM_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", True, False, True, None),
        (DEEPEP_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", True, False, True, DeepEpMegaMoEExperts),
        (DEEPEP_MEGA_MOE_OPT_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", True, False, True, DeepEpMegaMoEExperts),
        (DEEPEP_MEGA_MOE_BACKEND, 4, QuantType.W8A8MXFP, "fp8xfp8", True, True, True, None),
        (DEEPEP_MEGA_MOE_BACKEND, 1, QuantType.W4A8MXFP, "fp8xfp4", True, True, True, None),
        (DEEPEP_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, None, True, True, True, None),
        (DEEPEP_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", False, True, True, None),
        (DEEPEP_MEGA_MOE_BACKEND, 4, QuantType.W4A8MXFP, "fp8xfp4", True, True, False, None),
        ("auto", 4, QuantType.W4A8MXFP, "fp8xfp4", True, True, True, None),
        ("unknown_backend", 4, QuantType.W4A8MXFP, "fp8xfp4", True, True, True, None),
    ],
)
def test_resolve_mega_moe_backend_for_layer_matrix(
    backend_name,
    ep_size,
    quant_type,
    mma_type,
    hw_ok,
    dg_ok,
    de_ok,
    expected_cls,
):
    cfg = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=backend_name))
    moe_config = SimpleNamespace(ep_size=ep_size, ep_group=SimpleNamespace(world_size=ep_size))
    packed = DeepGemmPackedWeights(num_shared_experts=1, mma_type=mma_type) if mma_type is not None else None
    profile = SimpleNamespace(supports=lambda _cap: hw_ok)
    with (
        patch("vllm.platforms.current_platform", NPUPlatform),
        patch.object(deepgemm_mega_moe, "get_current_hardware_profile", return_value=profile),
        patch.object(deepep_mega_moe, "get_current_hardware_profile", return_value=profile),
        patch.object(deepgemm_mega_moe, "deepgemm_device_supported", return_value=dg_ok),
        patch.object(deepep_mega_moe, "deepep_device_supported", return_value=de_ok),
    ):
        resolved = resolve_mega_moe_backend_for_layer(moe_config, quant_type, packed, vllm_config=cfg)
    assert resolved is expected_cls


def test_custom_mega_moe_backend_end_to_end_dispatch():
    _DummyMegaMoEBackend.created_layers = []
    cfg = SimpleNamespace(kernel_config=SimpleNamespace(moe_backend="dummy_mega_moe"))
    fake_platform = SimpleNamespace(get_moe_backends=lambda: {"dummy_mega_moe": _DummyMegaMoEBackend})
    moe_config = SimpleNamespace(
        ep_size=4,
        ep_group=SimpleNamespace(world_size=4),
        num_experts=8,
        num_local_experts=2,
    )
    packed = DeepGemmPackedWeights(num_shared_experts=1, mma_type="fp8xfp4")

    with (
        patch("vllm.config.get_current_vllm_config_or_none", return_value=cfg),
        patch("vllm.platforms.current_platform", fake_platform),
        patch.object(moe_comm_method, "AlltoAllCommImpl", side_effect=lambda c: ("a2a", c)),
        patch.object(moe_comm_method, "AllGatherCommImpl", side_effect=lambda c: ("ag", c)),
        patch.object(moe_comm_method, "MC2CommImpl", side_effect=lambda c: ("mc2", c)),
        patch.object(moe_comm_method, "FusedMC2CommImpl", side_effect=lambda c: ("fmc2", c)),
        patch.object(moe_comm_method, "DeepGemmFusedMC2CommImpl", side_effect=lambda c: ("dg_fmc2", c)),
        patch.dict(moe_comm_method._MoECommMethods, {}, clear=True),
    ):
        moe_comm_method.setup_moe_comm_method(moe_config, QuantType.W4A8MXFP, packed_weights=packed)
        selected = moe_comm_method.get_moe_comm_method(MoECommType.FUSED_MC2, moe_config)

        unsupported_moe = SimpleNamespace(
            ep_size=4,
            ep_group=SimpleNamespace(world_size=4),
            num_experts=8,
            num_local_experts=2,
        )
        moe_comm_method.setup_moe_comm_method(unsupported_moe, QuantType.W4A8MXFP, packed_weights=None)
        fallback = moe_comm_method.get_moe_comm_method(MoECommType.FUSED_MC2, unsupported_moe)

    assert moe_config.deepgemm_mega_moe is True
    assert moe_config.mega_moe_backend_cls is _DummyMegaMoEBackend
    assert selected is not None and selected[0] == "dg_fmc2"
    assert unsupported_moe.deepgemm_mega_moe is False
    assert unsupported_moe.mega_moe_backend_cls is None
    assert fallback is not None and fallback[0] == "fmc2"

    w4_layer = SimpleNamespace(_mxfp4_transformed=False, moe_config=moe_config)
    AscendW4A8MXFPDynamicFusedMoEMethod.process_weights_after_loading(MagicMock(), w4_layer)
    assert isinstance(w4_layer._deepgemm_mega_moe, _DummyMegaMoEBackend)
    assert w4_layer._mxfp4_transformed is True

    w8_layer = SimpleNamespace(_already_called_process_weights_after_loading=False, moe_config=moe_config)
    AscendW8A8MXFP8DynamicFusedMoEMethod.process_weights_after_loading(MagicMock(), w8_layer)
    assert isinstance(w8_layer._deepgemm_mega_moe, _DummyMegaMoEBackend)
    assert w8_layer._already_called_process_weights_after_loading is True
    assert _DummyMegaMoEBackend.created_layers == [w4_layer, w8_layer]


def test_build_mega_moe_experts_resolves_requested_backend_and_legacy_fallback():
    layer = SimpleNamespace(moe_config=SimpleNamespace(deepgemm_mega_moe=True))
    resolved_factory = MagicMock(return_value="resolved-deepep")
    with (
        patch.object(mega_moe_backend, "_get_requested_moe_backend", return_value=DEEPEP_MEGA_MOE_BACKEND),
        patch.object(
            mega_moe_backend,
            "get_registered_mega_moe_backends",
            return_value={DEEPEP_MEGA_MOE_BACKEND: resolved_factory},
        ),
    ):
        assert build_mega_moe_experts(layer) == "resolved-deepep"
    resolved_factory.assert_called_once_with(layer)

    for requested_backend in (None, "auto"):
        with (
            patch("vllm.platforms.current_platform", NPUPlatform),
            patch.object(mega_moe_backend, "_get_requested_moe_backend", return_value=requested_backend),
            patch.object(deepgemm_mega_moe, "DeepGemmExperts", return_value="fallback-dg") as dg_cls,
        ):
            assert build_mega_moe_experts(layer) == "fallback-dg"
        dg_cls.assert_called_once_with(layer)
