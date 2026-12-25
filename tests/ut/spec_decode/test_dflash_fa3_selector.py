# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.compilation import backends
from vllm.v1.attention import selector as selector_module
from vllm.v1.attention.selector import AttentionSelectorConfig
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from vllm_ascend import ascend_config, platform
from vllm_ascend.attention import backend_selector
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.patch.worker import patch_dflash_speculator

with patch.dict(sys.modules, {"flash_attn_npu_3": Mock()}):
    from vllm_ascend.attention import flash_attention_v3 as fa3

_DEFAULT = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
_FA3 = "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"
_SELECTOR = AttentionSelectorConfig(head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", block_size=None)


@pytest.fixture
def draft(monkeypatch):
    target = NS(dtype=torch.bfloat16, hf_config=NS(architectures=[]), get_total_num_hidden_layers=lambda: 24)
    spec = NS(method="dflash", target_model_config=target, draft_model_config=NS(architectures=[]))
    spec.speculator_config = DFlashSpeculatorConfig(spec)
    config = NS(model_config=target, speculative_config=spec, cache_config=NS(block_size=4608))
    defaults = ascend_config.AscendConfig(sparse_kv_offload_config=NS(enabled=False))
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", defaults)
    for module in (ascend_config, backend_selector):
        monkeypatch.setattr(module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(backend_selector, "util", NS(find_spec=lambda _: True))
    monkeypatch.setattr(backend_selector, "_load_dflash_fa3", lambda: fa3.AscendFlashAttentionBackend)
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(backends, "model_tag", "dflash_head")
    return config


def test_draft_does_not_replace_cached_target(draft, monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform", platform.NPUPlatform)
    monkeypatch.setattr(selector_module, "resolve_obj_by_qualname", lambda path: path)
    select = patch_dflash_speculator._cached_get_attn_backend
    select.cache_clear()
    try:
        with backends.set_model_tag("backbone"):
            assert select(None, _SELECTOR) == _DEFAULT
            with backends.set_model_tag("dflash_head"):
                assert select(None, _SELECTOR) == _FA3
            assert select(None, _SELECTOR) == _DEFAULT
    finally:
        select.cache_clear()


@pytest.mark.parametrize("enabled,model", [(False, DFlashSpeculatorConfig), (True, DFlash2SpeculatorConfig)])
def test_opt_out_and_dflash2_keep_normal_selection(draft, monkeypatch, enabled, model):
    monkeypatch.setattr(ascend_config._ASCEND_CONFIG, "enable_dflash_fa3", enabled)
    draft.speculative_config.speculator_config = model(draft.speculative_config)
    assert backend_selector._select_attn_backend_cls(_SELECTOR) == _DEFAULT


def test_draft_fallback(draft, monkeypatch):
    select = backend_selector._select_attn_backend_cls
    assert select(_SELECTOR._replace(kv_cache_dtype="float16")) == _DEFAULT
    monkeypatch.setattr(backend_selector, "_load_dflash_fa3", Mock(side_effect=OSError("missing wheel")))
    assert select(_SELECTOR) == _DEFAULT


@pytest.mark.parametrize("override, masks", [(None, (True, False)), (False, (False, False))])
def test_draft_replay_uses_live_pages_and_per_layer_masks(draft, monkeypatch, override, masks):
    # Identical windows with different masks must not share the wrong tiling.
    draft.speculative_config.draft_model_config.hf_config = NS(
        layer_types=["sliding_attention", "full_attention"], dflash_config={"causal": override}
    )
    monkeypatch.setattr(fa3, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(fa3, "attention_transfer_window", nullcontext)
    layers = {
        f"model.layers.{i}.attn": NS(
            impl=fa3.AscendFlashAttentionImpl(4, 128, 0.125, 1, sliding_window=128),
            _k_scale_float=1.0,
            _v_scale_float=1.0,
        )
        for i in (24, 25)
    }
    draft.compilation_config = NS(static_forward_context=layers, cudagraph_capture_sizes=[], cudagraph_mode=None)
    draft.parallel_config = NS(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    draft.scheduler_config = NS(max_num_seqs=2)
    builder = fa3.AscendFlashAttentionMetadataBuilder(
        NS(block_size=128, dtype=torch.bfloat16), list(layers), draft, torch.device("cpu")
    )
    common = NS(
        num_reqs=2,
        max_query_len=8,
        num_actual_tokens=16,
        num_input_tokens=16,
        pcp_partitioned=False,
        causal=False,
        seq_lens=torch.tensor([391, 0], dtype=torch.int32),
        block_table_tensor=torch.tensor([[5, 3, 1, 4], [6, 2, 7, 8]], dtype=torch.int32),
        slot_mapping=torch.full((16,), -1),
    )

    def tiling(*, causal, cache_seqlens, **kwargs):
        return torch.tensor([int(causal), *cache_seqlens.tolist()], dtype=torch.int32)

    monkeypatch.setattr(fa3, "get_scheduler_metadata", tiling)
    meta = builder.build_for_cudagraph_capture(common)
    pages = meta.window_tables[128]
    assert meta.seq_lens.tolist() == [391, 8]
    assert pages.tolist() == [[1, 1, 1, 4], [0, 0, 0, 0]]

    # Cross a page boundary and reactivate the padding row in the same graph.
    common.seq_lens[:] = torch.tensor([390, 391])
    common.block_table_tensor[0, 1] = 8
    builder.update_draft_decode_metadata(meta)
    assert pages.tolist() == [[8, 8, 1, 4], [7, 7, 7, 8]]
    query = torch.empty(16, 4, 128, dtype=torch.bfloat16)
    attention = Mock(return_value=query)
    monkeypatch.setattr(fa3, "flash_attn_with_kvcache", attention)
    cache = torch.empty(2, 9, 128, 1, 128, dtype=query.dtype)
    for layer, causal in zip(layers.values(), masks):
        layer.impl.forward(layer, query, None, None, cache, meta, output=torch.empty_like(query))
        args = attention.call_args.kwargs
        assert args["page_table"] is pages
        assert args["causal"] is causal
        assert args["scheduler_metadata"].tolist() == [int(causal), 390, 391]
