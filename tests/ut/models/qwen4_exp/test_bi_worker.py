# SPDX-License-Identifier: Apache-2.0
"""Exercise worker-time publication against the real model aliases."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.config

from vllm_ascend import ascend_forward_context as context
from vllm_ascend import batch_invariant as bi
from vllm_ascend.models.qwen4_exp import bi_bindings


def _config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Qwen4MoeForConditionalGeneration",
            hf_text_config=SimpleNamespace(model_type="qwen4_moe_text"),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        speculative_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )


def test_model_selection_after_config_parsing(monkeypatch):
    config = _config()
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(bi, "HAS_TRITON", True)
    monkeypatch.setattr(bi, "enable_batch_invariant_mode", Mock())
    monkeypatch.setattr(bi, "override_envs_for_invariance", Mock())
    install = Mock()
    monkeypatch.setattr(bi_bindings, "install", install)
    from vllm_ascend.ascend_config import RlConfig

    monkeypatch.setattr("vllm_ascend.platform._disable_expandable_segments", Mock())
    monkeypatch.delitem(vars(bi.envs), "VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(bi.envs, "__getattr__", getattr(bi.envs.__getattr__, "__wrapped__", bi.envs.__getattr__))
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "0")
    bi.init_batch_invariance()
    install.assert_not_called()
    # The original worker applies RL settings after custom operator registration.
    RlConfig(enabled=True, enable_batch_invariant=True).apply(SimpleNamespace(weight_nz_mode=0))
    assert bi.envs.VLLM_BATCH_INVARIANT
    bi.init_batch_invariance()
    install.assert_called_once_with(config)
    config.model_config.architecture = "Unrelated"
    bi.init_batch_invariance()
    assert install.call_count == 1
    assert bi.enable_batch_invariant_mode.call_count == 2


@pytest.mark.parametrize("mode", ["no_config", "wrong_arch", "wrong_text", "draft"])
def test_other_modes_keep_common_setup_without_model_bindings(monkeypatch, mode):
    config = _config()
    if mode == "no_config":
        config = None
    elif mode == "wrong_arch":
        config.model_config.architecture = "Unrelated"
    elif mode == "wrong_text":
        config.model_config.hf_text_config.model_type = "unrelated_text"
    else:
        config.speculative_config = SimpleNamespace(draft_model_config=config.model_config)

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(bi, "HAS_TRITON", True)
    monkeypatch.setattr(bi, "override_envs_for_invariance", Mock())
    monkeypatch.setattr(bi, "enable_batch_invariant_mode", Mock())
    monkeypatch.setattr(bi_bindings, "install", Mock(side_effect=AssertionError("unexpected model binding")))
    native = context.select_moe_comm_method
    bi.init_batch_invariance()
    bi.enable_batch_invariant_mode.assert_called_once_with()
    assert context.select_moe_comm_method is native


def _check_worker_routes(monkeypatch, config, aliases, get_ep_group):
    # The worker creates the selector before the distributed groups exist.
    get_ep_group.assert_not_called()
    config.parallel_config.enable_expert_parallel = True
    monkeypatch.setattr(context, "is_deepgemm_mega_moe_requested", lambda _: False)
    monkeypatch.setattr(context, "is_moe_model", lambda _: True)
    monkeypatch.setattr(
        context,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(moe_comm_policy=context.MoECommPolicy.CAPACITY_AND_WORLD_SIZE),
    )
    for full_graph in (False, True):
        config.compilation_config = SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=Mock(return_value=full_graph))
        )
        expected = context.MoECommType.ALLGATHER if full_graph else context.MoECommType.ALLTOALL
        for owner in (context, *aliases):
            for tokens in (1, 256):
                assert owner.select_moe_comm_method(tokens, config) is expected


def test_worker_publishes_same_route_and_preserves_native_registry(monkeypatch):
    from vllm.model_executor.custom_op import op_registry_oot

    from vllm_ascend.attention.batch_invariant.gdn import BatchInvariantQwenGDN
    from vllm_ascend.attention.batch_invariant.qsa import BatchInvariantQSAAttention
    from vllm_ascend.models.qwen4_exp import hc_fused, lightning_indexer, model, qsa
    from vllm_ascend.ops.batch_invariant import lightning_indexer as bi_indexer
    from vllm_ascend.ops.batch_invariant.gbsa import batch_invariant_gbsa
    from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine

    aliases = []
    native = context.select_moe_comm_method
    native_gdn = model.upstream_model.QwenGatedDeltaNetAttention
    assert native_gdn is not BatchInvariantQwenGDN
    get_ep_group = Mock(return_value=SimpleNamespace(world_size=4))
    monkeypatch.setattr(context, "get_ep_group", get_ep_group)
    for path in ("vllm_ascend.worker.v2.model_runner", "vllm_ascend.worker.sentinel.npu_worker_sentinel"):
        alias = ModuleType(path)
        alias.select_moe_comm_method = native
        monkeypatch.setitem(sys.modules, path, alias)
        aliases.append(alias)
    native_select = lightning_indexer.qsa_select_paged_tokens_lightning_v2
    registry = dict(op_registry_oot)
    monkeypatch.setattr(bi_bindings, "HAS_TRITON", True)
    monkeypatch.setattr(bi_bindings, "is_950", lambda: True)
    install = bi.BatchInvariantBindings.install

    def track(group):
        # Have pytest restore all process attributes, even on assertion failure.
        for (owner, name), value in group._expected.items():
            assert vars(owner)[name] is value
            monkeypatch.setattr(owner, name, value)
        install(group)

    monkeypatch.setattr(bi.BatchInvariantBindings, "install", track)
    bi_bindings._install_worker_bindings.cache_clear()
    try:
        config = _config()
        bi_bindings.install(config)
        selected = context.select_moe_comm_method
        assert selected is not native
        assert all(alias.select_moe_comm_method is selected for alias in aliases)
        _check_worker_routes(monkeypatch, config, aliases, get_ep_group)
        bound_gdn = model.upstream_model.QwenGatedDeltaNetAttention
        assert bound_gdn is BatchInvariantQwenGDN
        assert bound_gdn.forward is native_gdn.forward
        assert bound_gdn._forward_core is not native_gdn._forward_core
        assert model.upstream_model.GatedResidual is model.upstream_hc.GatedResidual is hc_fused.GatedResidual
        assert model.upstream_hc.hc_combine is _fallback_hc_combine
        assert model.upstream_model.Qwen4ExpQSAAttention is BatchInvariantQSAAttention
        assert qsa.qsa_gbsa_attention is batch_invariant_gbsa
        bound_select = qsa.qsa_select_paged_tokens_lightning_v2
        assert bound_select is not native_select
        assert bound_select.__module__ == bi_indexer.__name__
        assert lightning_indexer.qsa_select_paged_tokens_lightning_v2 is native_select
        assert op_registry_oot == registry
        bi_bindings.install(config)
        assert model.upstream_model.QwenGatedDeltaNetAttention is bound_gdn
        assert context.select_moe_comm_method is selected
        assert qsa.qsa_select_paged_tokens_lightning_v2 is bound_select
        aliases[0].select_moe_comm_method = native
        with pytest.raises(RuntimeError, match="replaced"):
            bi_bindings.install(config)
    finally:
        bi_bindings._install_worker_bindings.cache_clear()
