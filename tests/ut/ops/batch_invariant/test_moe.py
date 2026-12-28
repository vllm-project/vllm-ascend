# SPDX-License-Identifier: Apache-2.0
"""Verify BI never changes another model's collective or reinterprets packed expert weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.ops.batch_invariant.moe import context, make_moe_selector


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(context, "get_ep_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(context, "is_deepgemm_mega_moe_requested", lambda _: False)
    monkeypatch.setattr(context, "is_moe_model", lambda _: True)
    monkeypatch.setattr(
        context,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(moe_comm_policy=context.MoECommPolicy.CAPACITY_AND_WORLD_SIZE),
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Qwen4MoeForConditionalGeneration",
            hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
            quantization=None,
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(enable_expert_parallel=True),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
    )


@pytest.mark.parametrize("tokens", [1, 128, 129, 256, 4096])
@pytest.mark.parametrize("mode", ["none", "partial", "full", "disabled", "singleton", "gather"])
def test_only_effective_ep_can_use_alltoall(config, monkeypatch, tokens, mode):
    if mode in ("partial", "full"):
        config.compilation_config.cudagraph_mode = SimpleNamespace(has_full_cudagraphs=lambda: mode == "full")
    if mode == "disabled":
        config.parallel_config.enable_expert_parallel = False
        monkeypatch.setattr(context, "get_ep_group", Mock(side_effect=AssertionError))
    if mode == "singleton":
        monkeypatch.setattr(context, "get_ep_group", lambda: SimpleNamespace(world_size=1))
    if mode == "gather":
        monkeypatch.setattr(
            context,
            "get_current_hardware_profile",
            lambda: SimpleNamespace(moe_comm_policy=context.MoECommPolicy.ALLGATHER),
        )
    route = make_moe_selector(Mock(side_effect=AssertionError))
    expected = context.MoECommType.ALLTOALL if mode in ("none", "partial") else context.MoECommType.ALLGATHER
    assert route(tokens, config) is expected


@pytest.mark.parametrize("case", ["draft", "different_model", "dense", "quantized", "deepgemm", "speculative"])
@pytest.mark.parametrize("tokens", [1, 256])
def test_fallback_preserves_native_arguments_and_special_layout(config, monkeypatch, case, tokens):
    original = Mock(return_value=None if case == "dense" else context.MoECommType.FUSED_MC2)
    route = make_moe_selector(original)
    if case == "different_model":
        config.model_config.architecture = "OtherModel"
    elif case == "dense":
        monkeypatch.setattr(context, "is_moe_model", lambda _: False)
    elif case == "quantized":
        config.model_config.quantization = "modelslim"
    elif case == "deepgemm":
        monkeypatch.setattr(context, "is_deepgemm_mega_moe_requested", lambda _: True)
    elif case == "speculative":
        config.speculative_config = SimpleNamespace(draft_model_config=object())
    runtime = object()
    args = (tokens, config, case == "draft", context.QuantType.W4A8MXFP, runtime)
    assert route(*args) is original.return_value
    original.assert_called_once_with(*args)
