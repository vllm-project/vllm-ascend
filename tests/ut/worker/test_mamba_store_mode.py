# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.worker.gpu.model_states import mamba_hybrid as core_mamba

from vllm_ascend import utils
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    plan_layerwise_cache_reuse,
)
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.model_states import mamba_hybrid
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def _config(connector="AscendStoreConnector", *, apc=False, disabled=False, method=None):
    extra = {"backend": "memcache", "use_layerwise": True, "layerwise_num_shared_buffers": 3}
    if connector == "MultiConnector":
        extra = {"connectors": [{"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": extra}]}
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=apc,
            mamba_block_size=128,
            mamba_page_size_padded=None,
            num_gpu_blocks_override=None,
            use_replayssm=False,
            use_kda_recoverssm=False,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=disabled),
        kv_transfer_config=None
        if connector is None
        else SimpleNamespace(kv_connector=connector, kv_role="kv_producer", kv_connector_extra_config=extra),
        speculative_config=None if method is None else SimpleNamespace(method=method),
        num_speculative_tokens=5,
        use_replayssm_trackers=False,
        attention_config=SimpleNamespace(hisparse_config=None),
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="glm5_next_text", num_hidden_layers=5),
            get_num_layers=lambda _parallel: 5,
            get_total_num_hidden_layers=lambda: 5,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )


@pytest.mark.parametrize("connector", [None, "MooncakeConnectorV2", "AscendStoreConnector", "MultiConnector"])
@pytest.mark.parametrize("apc", [False, True])
@pytest.mark.parametrize("disabled,method", [(False, None), (True, None), (False, "extract_hidden_states")])
def test_main_mode_distinguishes_store_reuse_from_hbm_apc(monkeypatch, connector, apc, disabled, method):
    monkeypatch.setattr(utils, "vllm_version_is", lambda _version: False)
    config = _config(connector, apc=apc, disabled=disabled, method=method)
    expected = apc or (connector in ("AscendStoreConnector", "MultiConnector") and not disabled and method is None)
    assert utils.get_mamba_cache_mode(config) == ("align" if expected else "none")
    assert config.cache_config.enable_prefix_caching is apc


@pytest.mark.parametrize("mode", ["none", "align", "all"])
def test_release_mode_keeps_explicit_policy(monkeypatch, mode):
    monkeypatch.setattr(utils, "vllm_version_is", lambda _version: True)
    config = _config()
    config.cache_config.mamba_cache_mode = mode
    assert utils.get_mamba_cache_mode(config) == mode


@pytest.mark.parametrize("connectors", [None, []])
def test_empty_multi_connector_has_no_store(connectors):
    config = _config("MultiConnector")
    config.kv_transfer_config.kv_connector_extra_config["connectors"] = connectors
    assert not utils.using_kv_store(config)


@pytest.mark.skipif(utils.vllm_version_is("0.34.0"), reason="Native manager config is on vLLM main")
@pytest.mark.parametrize("connector", ["AscendStoreConnector", "MultiConnector", "MooncakeConnectorV2"])
def test_native_layer_policy_preserves_store_align_without_hbm_apc(monkeypatch, connector):
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheTensor

    from vllm_ascend.core.kv_cache_compat import get_group_layout

    config = _config(connector)
    layer = SimpleNamespace(
        get_state_shape=lambda: ((4, 8), (2, 8, 8)),
        get_state_dtype=lambda: (torch.float16, torch.float32),
        state_alignment=1,
        use_flashinfer_replayssm=False,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        is_kv_cache_tp_replicated=False,
        get_kv_cache_checkpoint_alignment=lambda _config: None,
        is_draft_layer=False,
        defer_hybrid_cache_alignment=True,
    )
    layer.get_kv_cache_config = lambda cfg: MambaBase.get_kv_cache_config(layer, cfg)
    # Layer 0 stays independent; four remaining layers rotate over three buffers.
    layers = {f"model.layers.{i}.self_attn": layer for i in range(5)}
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_args: layers)
    native = layer.get_kv_cache_config(config)
    assert native.manager_config.params.enable_prefix_caching is False
    collected = attn_utils.get_kv_cache_layer_configs(config)
    group = KVCacheGroup.from_layers(collected)
    params = group.manager_config.params
    align = connector != "MooncakeConnectorV2"
    assert params.enable_prefix_caching is align
    assert params.num_speculative_blocks == 5
    assert params.num_prefill_checkpoint_blocks == 0
    assert params.prefill_checkpoint_alignment is None
    assert config.cache_config.enable_prefix_caching is False
    assert get_group_layout(group).mamba_cache_mode == ("align" if align else "none")

    def cache_config(group):
        return KVCacheConfig(
            num_blocks=8,
            kv_cache_groups=[group],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=8 * native.spec.page_size_bytes,
                    layers=[name],
                    layer_stride=native.spec.page_size_bytes,
                    block_stride=native.spec.page_size_bytes,
                )
                for name in layers
            ],
        )

    if align:
        # The old native policy reproduces the exact startup error. Merely
        # accepting LegacyMambaSpec would leave incorrect scheduling semantics.
        before = KVCacheGroup.from_layers({name: native for name in layers})
        with pytest.raises(NotImplementedError, match="unsupported state semantics: LegacyMambaSpec"):
            plan_layerwise_cache_reuse(cache_config(before), config)
        layout = plan_layerwise_cache_reuse(cache_config(group), config)
        assert layout is not None and layout.has_layer_reuse
        assert layout.reused_cache_names
        # Unsupported checkpoint-bearing reuse must still fail after this fix.
        bad_params = replace(params, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=128)
        bad = replace(group, manager_config=replace(group.manager_config, params=bad_params))
        with pytest.raises(NotImplementedError, match="unsupported state semantics"):
            plan_layerwise_cache_reuse(cache_config(bad), config)


@pytest.mark.skipif(utils.vllm_version_is("0.34.0"), reason="Native manager config is on vLLM main")
@pytest.mark.parametrize("connector", ["AscendStoreConnector", "MooncakeConnectorV2"])
@pytest.mark.parametrize("apc", [False, True])
def test_real_state_constructor_and_request_lifecycle(monkeypatch, connector, apc):
    config = _config(connector, apc=apc)

    def init_base(self, cfg, model, encoder_cache, device):
        self.vllm_config, self.model, self.device = cfg, model, device
        self.max_num_reqs = 4

    # Only the unrelated model/rope initialization is replaced. Both the real
    # upstream Mamba constructor and Ascend constructor execute on CPU.
    monkeypatch.setattr(AscendModelState, "__init__", init_base)
    monkeypatch.setattr(core_mamba.DefaultModelState, "add_request", lambda *_args: None)
    monkeypatch.setattr(
        mamba_hybrid,
        "get_ascend_config",
        lambda: SimpleNamespace(xlite_graph_config=SimpleNamespace(enabled=False)),
    )
    state = mamba_hybrid.AscendMambaHybridModelState(config, MagicMock(), None, torch.device("cpu"))
    align = apc or connector == "AscendStoreConnector"
    assert state.prefix_caching is align
    assert state.mamba_prefix_caching is align
    assert config.cache_config.enable_prefix_caching is apc
    state.add_request(1, SimpleNamespace(num_computed_tokens=256))
    assert state.num_accepted_tokens_gpu[1].item() == 1
    if not align:
        assert not hasattr(state, "_mamba_state_idx_gpu")
        return
    assert state._mamba_state_idx_gpu.tolist() == [0, 1, 0, 0]
    assert state._mamba_src_col_gpu.tolist() == [-1] * 4
    assert state._mamba_src_off_gpu.tolist() == [0] * 4
    assert state._mamba_state_idx_gpu.dtype == torch.int32
    ctx = MagicMock(mamba_group_ids=[0])
    state._mamba_state_copy_funcs = {"gdn": ()}
    create = MagicMock(return_value=ctx)
    monkeypatch.setattr(core_mamba.MambaSpecDecodeGPUContext, "create", create)
    tables = SimpleNamespace(
        block_tables=[SimpleNamespace(gpu=torch.zeros(4, 8))], input_block_tables=[torch.zeros(4, 8)]
    )
    state.initialize_kv_cache(MagicMock(), tables)
    create.assert_called_once()
    assert create.call_args.kwargs["device"] == torch.device("cpu")
    ctx.initialize_from_forward_context.assert_called_once()
    assert state._mamba_ctx is ctx
    assert config.cache_config.enable_prefix_caching is apc
