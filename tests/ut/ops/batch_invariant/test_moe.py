# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared selector through its native public entry point."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend import ascend_forward_context as context
from vllm_ascend.batch_invariant import BatchInvariantBindings
from vllm_ascend.ops.batch_invariant.moe import make_moe_selector


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(context, "is_moe_model", lambda _: True)
    monkeypatch.setattr(context, "get_standard_mc2_capacity", lambda _: 128)
    monkeypatch.setattr(context, "get_ep_group", lambda: SimpleNamespace(world_size=16))
    monkeypatch.setattr(context, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=0))
    monkeypatch.setattr(context, "use_cann_megamoe", lambda *args, **kwargs: False)
    monkeypatch.setattr(context, "is_deepgemm_mega_moe_requested", lambda _: False)
    return SimpleNamespace(
        model_config=SimpleNamespace(quantization=None, hf_text_config=SimpleNamespace(), get_num_experts=lambda: 128),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True, tensor_parallel_size=16, world_size_across_dp=16, pipeline_parallel_size=1
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
    )


@pytest.fixture
def install(monkeypatch):
    original = context._MOE_COMM_SELECTORS
    monkeypatch.setattr(context, "_MOE_COMM_SELECTORS", original)

    def publish():
        group = BatchInvariantBindings()
        group.install(make_moe_selector.__batch_invariant_binding__)
        return group

    return publish


@pytest.mark.parametrize("policy", list(context._MOE_COMM_SELECTORS))
@pytest.mark.parametrize("full_graph", [False, True])
def test_preimported_selector_uses_stable_policy(config, monkeypatch, install, policy, full_graph):
    monkeypatch.setattr(context, "get_current_hardware_profile", lambda: SimpleNamespace(moe_comm_policy=policy))
    config.compilation_config.cudagraph_mode = SimpleNamespace(has_full_cudagraphs=lambda: full_graph)
    select = context.select_moe_comm_method
    native = context._MOE_COMM_SELECTORS
    sizes = (1, 128, 129, 4096)
    assert len({select(n, config) for n in sizes}) > 1
    install()
    assert context.select_moe_comm_method is select
    assert context._MOE_COMM_SELECTORS.keys() == native.keys()
    expected = context.MoECommType.ALLGATHER if full_graph else context.MoECommType.ALLTOALL
    assert [select(n, config) for n in sizes] == [expected] * len(sizes)
    assert native[policy](1, config, 128) is context.MoECommType.MC2


@pytest.mark.parametrize("case", ["disabled", "singleton", "gather", "dense", "lora"])
def test_native_eligibility_bypasses_bi_policy(config, monkeypatch, install, case):
    policy = context.MoECommPolicy.CAPACITY_AND_WORLD_SIZE
    if case == "disabled":
        config.parallel_config.enable_expert_parallel = False
        monkeypatch.setattr(context, "get_ep_group", Mock(side_effect=AssertionError))
    elif case == "singleton":
        monkeypatch.setattr(context, "get_ep_group", lambda: SimpleNamespace(world_size=1))
    elif case == "gather":
        policy = context.MoECommPolicy.ALLGATHER
    elif case == "dense":
        monkeypatch.setattr(context, "is_moe_model", lambda _: False)
    else:
        config.lora_config = object()
        config.compilation_config.cudagraph_mode = SimpleNamespace(has_full_cudagraphs=lambda: True)
    monkeypatch.setattr(context, "get_current_hardware_profile", lambda: SimpleNamespace(moe_comm_policy=policy))
    install()
    expected = {"dense": None, "lora": context.MoECommType.ALLTOALL}.get(case, context.MoECommType.ALLGATHER)
    assert context.select_moe_comm_method(1, config) is expected


@pytest.mark.parametrize("case", ["draft", "fused", "quantized", "deepgemm", "speculative", "unknown"])
def test_preserves_native_arguments_and_special_layout(config, monkeypatch, case):
    routes = {"fused": context.MoECommType.FUSED_MC2, "unknown": object()}
    original = Mock(return_value=routes.get(case, context.MoECommType.MC2))
    if case == "quantized":
        config.model_config.quantization = "modelslim"
    elif case == "deepgemm":
        monkeypatch.setattr(context, "is_deepgemm_mega_moe_requested", lambda _: True)
    elif case == "speculative":
        config.speculative_config = SimpleNamespace(draft_model_config=object())
    args = (256, config, 128, case == "draft", context.QuantType.W4A8MXFP)
    assert make_moe_selector(original)(*args) is original.return_value
    original.assert_called_once_with(*args)


def test_verify_detects_policy_overwritten_in_place(install):
    group = install()
    policy = context.MoECommPolicy.CAPACITY_AND_WORLD_SIZE
    context._MOE_COMM_SELECTORS[policy] = lambda *args: None
    with pytest.raises(RuntimeError, match="replaced"):
        group.verify()
