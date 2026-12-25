# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 DFlash selection and graph metadata, without device kernels."""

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
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.patch.worker import patch_dflash_speculator

with patch.dict(sys.modules, {"flash_attn_npu_3": Mock()}):
    from vllm_ascend.attention import flash_attention_v3
    from vllm_ascend.attention.dflash_fa3 import DFlashBuilder, DFlashFA3Backend, DFlashImpl

_DEFAULT = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
_DFLASH = "vllm_ascend.attention.dflash_fa3.DFlashFA3Backend"


@pytest.fixture
def selection(monkeypatch):
    # Deliberately omit HF metadata and global head counts. Attention has
    # already resolved the draft dtype and partitioned its local heads.
    spec = NS()
    spec.speculator_config = DFlashSpeculatorConfig(spec)
    config = NS(model_config=NS(dtype=torch.bfloat16), speculative_config=spec, cache_config=NS(block_size=4608))
    selector = AttentionSelectorConfig(head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", block_size=None)
    monkeypatch.setattr(backends, "model_tag", "dflash_head")
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", platform.get_current_hardware_profile)
    defaults = ascend_config.AscendConfig(sparse_kv_offload_config=NS(enabled=False))
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", defaults)
    monkeypatch.setattr(platform, "util", NS(find_spec=lambda _: True))
    monkeypatch.setattr(platform, "_load_dflash_fa3", Mock(return_value=DFlashFA3Backend))
    monkeypatch.setattr(platform, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(platform, "_validate_flash_attn_backend", lambda *_: False)
    monkeypatch.setattr(platform, "_validate_flash_attn_npu_3", lambda *_: False)
    return selector, config


@pytest.mark.parametrize(
    "dtype,kv_dtype,block",
    [(torch.bfloat16, "auto", 4608), (torch.float16, "float16", 128), (torch.float16, "auto", 256)],
)
def test_draft_only_by_default(selection, monkeypatch, dtype, kv_dtype, block):
    selector, config = selection
    config.model_config.dtype = dtype
    config.cache_config.block_size = block
    selector = selector._replace(dtype=dtype, kv_cache_dtype=kv_dtype)
    monkeypatch.setattr("vllm.platforms.current_platform", platform.NPUPlatform)
    monkeypatch.setattr(selector_module, "resolve_obj_by_qualname", lambda path: path)
    select = patch_dflash_speculator._cached_get_attn_backend
    # A causal target and a causal draft can have identical selector inputs.
    monkeypatch.setattr(backends, "model_tag", "backbone")
    select.cache_clear()
    try:
        assert select(None, selector) == _DEFAULT
        with backends.set_model_tag("dflash_head"):
            assert select(None, selector) == _DFLASH
        assert select(None, selector) == _DEFAULT
        assert select.cache_info().hits == 1
    finally:
        select.cache_clear()


def test_dflash2_keeps_its_existing_backend(selection, monkeypatch):
    selector, config = selection
    spec = config.speculative_config
    spec.speculator_config = DFlash2SpeculatorConfig(spec)
    monkeypatch.setattr(platform, "_validate_flash_attn_npu_3", lambda *_: True)
    assert platform.NPUPlatform._select_attn_backend_cls(selector) == (
        "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"
    )
    platform._load_dflash_fa3.assert_not_called()


@pytest.mark.parametrize(
    "overrides,block",
    [
        ({"kv_cache_dtype": "int8"}, 128),
        ({"head_size": 256}, 128),
        ({"has_sink": True}, 128),
        ({"use_dcp": True}, 128),
        ({"use_pcp": True}, 128),
        ({"kv_cache_dtype": "float16"}, 128),
        ({"dtype": torch.float32}, 128),
        ({}, 192),
    ],
)
def test_incompatible_layers_keep_default_backend(selection, overrides, block):
    selector, config = selection
    config.cache_config.block_size = block
    assert platform.NPUPlatform._select_attn_backend_cls(selector._replace(**overrides)) == _DEFAULT


@pytest.mark.parametrize("error", [ImportError, OSError])
def test_missing_extension(selection, error):
    platform._load_dflash_fa3.side_effect = error("missing wheel")
    assert platform.NPUPlatform._select_attn_backend_cls(selection[0]) == _DEFAULT


@pytest.mark.parametrize("device,enabled", [(AscendDeviceType.A3, False), (AscendDeviceType.A2, True)])
def test_disabled_or_unsupported_device(selection, monkeypatch, device, enabled):
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(ascend_config._ASCEND_CONFIG, "enable_dflash_fa3", enabled)
    assert platform.NPUPlatform._select_attn_backend_cls(selection[0]) == _DEFAULT
    platform._load_dflash_fa3.assert_not_called()


def test_fa3_graph_replay_skips_host_fia_update(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager, DFlashCudaGraphManager

    manager = object.__new__(DFlashAclGraphManager)
    backend = NS(dflash_device_schedule=True)
    manager.speculator = NS(attn_backends={"swa": backend, "full": backend})
    replay = Mock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = NS(num_tokens=96)
    assert manager.run_fullgraph(desc) is replay.return_value
    replay.assert_called_once_with(desc)


@pytest.fixture
def draft_group(monkeypatch):
    monkeypatch.setattr(flash_attention_v3, "get_current_vllm_config_or_none", lambda: None)
    # Full causal and non-causal SWA exercise both cases where inferring
    # causality from the existence of a window would give the wrong result.
    windows = {"full": None, "short": 128, "long": 256, "shared": 128}
    layers = {
        name: NS(
            impl=DFlashImpl(4, 128, 0.125, 1, sliding_window=window),
            layer_name=name,
            _k_scale_float=1.0,
            _v_scale_float=1.0,
        )
        for name, window in windows.items()
    }
    config = NS(
        compilation_config=NS(static_forward_context=layers, cudagraph_capture_sizes=[], cudagraph_mode=None),
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        scheduler_config=NS(max_num_seqs=2),
        cache_config=NS(kv_cache_layout="LBNHC", get_resolved_kv_cache_layout=lambda: NS(name="LBNHC")),
    )
    builder = DFlashBuilder(NS(block_size=128, dtype=torch.bfloat16), list(layers), config, torch.device("cpu"))
    common = NS(
        num_reqs=2,
        max_query_len=8,
        num_actual_tokens=16,
        seq_lens=torch.tensor([391, 0], dtype=torch.int32),
        block_table_tensor=torch.tensor([[5, 3, 1, 4], [6, 2, 7, 8]], dtype=torch.int32),
        slot_mapping=torch.full((16,), -1, dtype=torch.int32),
        causal=False,
    )
    return builder, layers, common


@pytest.mark.parametrize(
    "overrides", [{"full": True, "short": False, "long": True, "shared": True}, {"shared": True}, {}]
)
def test_live_tables_and_masks_survive_replay(draft_group, monkeypatch, overrides):
    builder, layers, common = draft_group
    builder.set_draft_layer_causality(overrides)
    schedule = Mock(side_effect=lambda **kw: (kw["window_size"], kw["causal"]))
    monkeypatch.setattr(flash_attention_v3, "get_scheduler_metadata", schedule)
    monkeypatch.setattr(flash_attention_v3, "attention_transfer_window", nullcontext)
    query = torch.zeros(16, 4, 128, dtype=torch.bfloat16)
    attention = Mock(return_value=query)
    monkeypatch.setattr(flash_attention_v3, "flash_attn_with_kvcache", attention)
    cache = torch.empty(2, 9, 128, 1, 128, dtype=query.dtype)

    meta = builder.build_for_cudagraph_capture(common)
    builder.update_draft_decode_metadata(meta)
    assert schedule.call_count == (4 if overrides else 3)
    assert meta.query_start_loc.tolist() == [0, 8, 16]
    assert meta.seq_lens.tolist() == [391, 8]
    assert meta.block_tables[1].tolist() == [0] * 4
    for name, window, pages in (
        ("full", (-1, -1), [5, 3, 1, 4]),
        ("short", (127, 127), [1, 1, 1, 4]),
        ("long", (255, 0 if overrides.get("long") else 255), [3, 3, 1, 4]),
        ("shared", (127, 0 if overrides else 127), [1, 1, 1, 4]),
    ):
        layer = layers[name]
        layer.impl.forward(layer, query, None, None, cache, meta, output=torch.empty_like(query))
        args = attention.call_args.kwargs
        expected = (window, overrides.get(name, common.causal))
        assert args["scheduler_metadata"] == (args["window_size"], args["causal"]) == expected
        assert args["page_table"][0].tolist() == pages

    # Rewind across a page boundary and reactivate the padded slot. Both
    # rows must read the runner-owned tables, never the previous aliases.
    common.seq_lens[:] = torch.tensor([390, 391])
    common.block_table_tensor[0, 1] = 8
    builder.update_draft_decode_metadata(meta)
    assert meta.window_tables[128].tolist() == [[8, 8, 1, 4], [7, 7, 7, 8]]
    assert meta.window_tables[256].tolist() == [[5, 8, 1, 4], [2, 2, 7, 8]]
    assert torch.equal(meta.block_tables, common.block_table_tensor)


@pytest.mark.parametrize("width,tokens", [(0, 0), (8, 15)])
def test_reject_invalid_query_rows(draft_group, width, tokens):
    builder, _, common = draft_group
    common.max_query_len, common.num_actual_tokens = width, tokens
    with pytest.raises(ValueError, match="uniform query"):
        builder.build_for_cudagraph_capture(common)
