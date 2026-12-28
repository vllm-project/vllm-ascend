# SPDX-License-Identifier: Apache-2.0
"""Route ordinary experts by communication capability, independently of the architecture."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.ops.batch_invariant.moe import context, make_moe_selector


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(context, "get_ep_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(context, "is_deepgemm_mega_moe_requested", lambda _: False)
    monkeypatch.setattr(
        context,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(moe_comm_policy=context.MoECommPolicy.CAPACITY_AND_WORLD_SIZE),
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(quantization=None),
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
    route = make_moe_selector(Mock(return_value=context.MoECommType.MC2))
    expected = context.MoECommType.ALLTOALL if mode in ("none", "partial") else context.MoECommType.ALLGATHER
    assert route(tokens, config) is expected


@pytest.mark.parametrize("case", ["draft", "fused", "dense", "quantized", "deepgemm", "speculative", "lora", "unknown"])
@pytest.mark.parametrize("tokens", [1, 256])
def test_fallback_preserves_native_arguments_and_special_layout(config, monkeypatch, case, tokens):
    routes = {"dense": None, "fused": context.MoECommType.FUSED_MC2, "unknown": object()}
    original = Mock(return_value=routes.get(case, context.MoECommType.MC2))
    route = make_moe_selector(original)
    if case == "lora":
        config.lora_config = object()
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


def test_batch_size_cannot_switch_between_ordinary_collectives(config):
    native = Mock(side_effect=[context.MoECommType.MC2, context.MoECommType.ALLGATHER, context.MoECommType.ALLTOALL])
    select = make_moe_selector(native)
    assert [select(tokens, config) for tokens in (1, 256, 4096)] == [context.MoECommType.ALLTOALL] * 3
