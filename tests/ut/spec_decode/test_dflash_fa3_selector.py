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
from vllm_ascend.attention import backend_selector
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.patch.worker import patch_dflash_speculator

with patch.dict(sys.modules, {"flash_attn_npu_3": Mock()}):
    from vllm_ascend.attention import flash_attention_v3

_DEFAULT = "vllm_ascend.attention.attention_v1.AscendAttentionBackend"
_FA3 = "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"


@pytest.fixture
def selection(monkeypatch):
    # The target has no FA3 allowlist entry. Only the draft should select it.
    target = NS(dtype=torch.bfloat16, hf_config=NS(architectures=[]), get_total_num_hidden_layers=lambda: 24)
    spec = NS(method="dflash", target_model_config=target, draft_model_config=NS(architectures=[], hf_config=NS()))
    spec.speculator_config = DFlashSpeculatorConfig(spec)
    config = NS(model_config=target, speculative_config=spec, cache_config=NS(block_size=4608, cache_dtype="auto"))
    config.parallel_config = NS(pipeline_parallel_size=1, decode_context_parallel_size=1)
    config.quant_config = None
    selector = AttentionSelectorConfig(head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", block_size=None)
    monkeypatch.setattr(backends, "model_tag", "dflash_head")
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(
        backend_selector, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", backend_selector.get_current_hardware_profile)
    defaults = ascend_config.AscendConfig(sparse_kv_offload_config=NS(enabled=False))
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", defaults)
    monkeypatch.setattr(backend_selector, "util", NS(find_spec=lambda _: True))
    monkeypatch.setattr(
        backend_selector, "_load_dflash_fa3", Mock(return_value=flash_attention_v3.AscendFlashAttentionBackend)
    )
    monkeypatch.setattr(backend_selector, "_validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr(backend_selector, "_validate_flash_attn_backend", lambda *_: False)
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
            assert select(None, selector) == _FA3
        assert select(None, selector) == _DEFAULT
        assert select.cache_info().hits == 1
    finally:
        select.cache_clear()


def test_dflash2_keeps_its_existing_backend(selection):
    selector, config = selection
    spec = config.speculative_config
    spec.speculator_config = DFlash2SpeculatorConfig(spec)
    spec.draft_model_config.architectures = ["DFlash2DraftModel"]
    config.model_config.hf_config.architectures = ["Qwen3_5ForCausalLM"]
    assert backend_selector._select_attn_backend_cls(selector) == _FA3
    backend_selector._load_dflash_fa3.assert_not_called()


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
    assert backend_selector._select_attn_backend_cls(selector._replace(**overrides)) == _DEFAULT


def test_uninstalled_extension_skips_import(selection, monkeypatch):
    monkeypatch.setattr(backend_selector.util, "find_spec", lambda _: None)
    assert backend_selector._select_attn_backend_cls(selection[0]) == _DEFAULT
    backend_selector._load_dflash_fa3.assert_not_called()


@pytest.mark.parametrize("error", [ImportError, OSError])
def test_missing_extension(selection, error):
    backend_selector._load_dflash_fa3.side_effect = error("missing wheel")
    assert backend_selector._select_attn_backend_cls(selection[0]) == _DEFAULT


@pytest.mark.parametrize("device,enabled", [(AscendDeviceType.A3, False), (AscendDeviceType.A2, True)])
def test_disabled_or_unsupported_device(selection, monkeypatch, device, enabled):
    monkeypatch.setattr(ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(ascend_config._ASCEND_CONFIG, "enable_dflash_fa3", enabled)
    assert backend_selector._select_attn_backend_cls(selection[0]) == _DEFAULT
    backend_selector._load_dflash_fa3.assert_not_called()


@pytest.fixture
def draft_group(selection, monkeypatch):
    _, config = selection
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "is_available", lambda: False)
    # The last layer's mask becomes the group's mask in vLLM. The two
    # 128-token layers deliberately require different masks for one layout.
    names = [f"model.layers.{i}.self_attn.attn" for i in range(24, 28)]
    windows = [None, 128, 256, 128]
    config.speculative_config.draft_model_config.hf_config = NS(
        layer_types=["full_attention", "sliding_attention", "sliding_attention", "full_attention"]
    )
    layers = {
        name: NS(
            impl=flash_attention_v3.AscendFlashAttentionImpl(4, 128, 0.125, 1, sliding_window=window),
            layer_name=name,
            _k_scale_float=1.0,
            _v_scale_float=1.0,
        )
        for name, window in zip(names, windows)
    }
    config.compilation_config = NS(static_forward_context=layers, cudagraph_capture_sizes=[], cudagraph_mode=None)
    config.parallel_config = NS(prefill_context_parallel_size=1, decode_context_parallel_size=1)
    config.scheduler_config = NS(max_num_seqs=2)
    config.cache_config = NS(kv_cache_layout="LBNHC", get_resolved_kv_cache_layout=lambda: NS(name="LBNHC"))
    common = NS(
        num_reqs=2,
        max_query_len=8,
        num_actual_tokens=16,
        num_input_tokens=16,
        pcp_partitioned=False,
        seq_lens=torch.tensor([391, 0], dtype=torch.int32),
        block_table_tensor=torch.tensor([[5, 3, 1, 4], [6, 2, 7, 8]], dtype=torch.int32),
        slot_mapping=torch.tensor([384] + [-1] * 15, dtype=torch.int32),
        causal=False,
    )
    schedule = Mock(
        side_effect=lambda **kw: torch.tensor(
            [*kw["window_size"], int(kw["causal"]), *kw["cache_seqlens"].tolist()], dtype=torch.int32
        )
    )
    monkeypatch.setattr(flash_attention_v3, "get_scheduler_metadata", schedule)
    monkeypatch.setattr(flash_attention_v3, "attention_transfer_window", nullcontext)
    return config, layers, common, schedule


def build_draft(config, layers):
    return flash_attention_v3.AscendFlashAttentionBackend.get_builder_cls()(
        NS(block_size=128, dtype=torch.bfloat16), list(layers), config, torch.device("cpu")
    )


@pytest.mark.parametrize("override", [None, True, False])
def test_mixed_masks_and_live_tables_update_in_place(draft_group, monkeypatch, override):
    config, layers, common, schedule = draft_group
    config.speculative_config.draft_model_config.hf_config.dflash_config = {"causal": override}
    builder = build_draft(config, layers)
    metadata = builder.build_for_cudagraph_capture(common)
    captured = dict(metadata.scheduler_metadata)
    assert len(captured) == (4 if override is None else 3)
    assert metadata.query_start_loc.tolist() == [0, 8, 16]
    assert metadata.seq_lens.tolist() == [391, 8]
    assert metadata.block_tables.tolist() == [[5, 3, 1, 4], [0, 0, 0, 0]]
    assert metadata.window_tables[128][0].tolist() == [1, 1, 1, 4]
    assert metadata.window_tables[256][0].tolist() == [3, 3, 1, 4]
    assert common.seq_lens.tolist() == [391, 0]
    assert common.block_table_tensor.tolist() == [[5, 3, 1, 4], [6, 2, 7, 8]]
    inputs = metadata.seq_lens, metadata.block_tables, metadata.window_tables[128]
    # Rewind across a page boundary and reactivate the padded row.
    common.seq_lens[:] = torch.tensor([390, 391])
    common.block_table_tensor[0, 1] = 8
    schedule.reset_mock()
    builder.update_draft_decode_metadata(metadata)
    assert schedule.call_count == len(captured)
    assert all(metadata.scheduler_metadata[spec] is dest for spec, dest in captured.items())
    assert inputs[0].tolist() == [390, 391]
    assert torch.equal(inputs[1], common.block_table_tensor)
    assert inputs[2].tolist() == [[8, 8, 1, 4], [7, 7, 7, 8]]
    assert metadata.window_tables[256].tolist() == [[5, 8, 1, 4], [2, 2, 7, 8]]

    query = torch.zeros(16, 4, 128, dtype=torch.bfloat16)
    attention = Mock(return_value=query)
    monkeypatch.setattr(flash_attention_v3, "flash_attn_with_kvcache", attention)
    cache = torch.empty(2, 9, 128, 1, 128, dtype=query.dtype)
    for layer, mask in zip(layers.values(), (False, True, True, False)):
        layer.impl.forward(layer, query, None, None, cache, metadata, output=torch.empty_like(query))
        args = attention.call_args.kwargs
        window = layer.impl.sliding_window
        causal = mask if override is None else override
        assert args["causal"] is causal
        assert args["page_table"] is (metadata.window_tables[window] if window else metadata.block_tables)
        expected = (-1, -1) if window is None else (window - 1, 0 if causal else window - 1)
        assert args["window_size"] == expected
        assert args["scheduler_metadata"].tolist() == [*expected, int(causal), 390, 391]


@pytest.mark.parametrize("causal", [False, True])
def test_uniform_group_preserves_mask_and_capture_buffers(draft_group, causal):
    config, layers, common, schedule = draft_group
    config.speculative_config.draft_model_config.hf_config = NS()
    common.causal = causal
    builder = build_draft(config, layers)
    captured = builder.build_for_cudagraph_capture(common)
    smaller = builder.build_for_cudagraph_capture(
        NS(**{**vars(common), "num_reqs": 1, "num_actual_tokens": 8, "num_input_tokens": 8})
    )
    assert smaller.query_start_loc.data_ptr() == captured.query_start_loc.data_ptr()
    assert smaller.block_tables.data_ptr() != captured.block_tables.data_ptr()
    assert smaller.seq_lens.tolist() == [391]

    # When another backend needs a host rebuild, FA3 must refresh the same
    # addresses that its graph captured, independently of the smaller bucket.
    common.seq_lens[:] = torch.tensor([390, 391])
    rebuilt = builder.build(0, common)
    assert rebuilt.seq_lens is captured.seq_lens
    assert rebuilt.block_tables is captured.block_tables
    assert rebuilt.window_tables[128] is captured.window_tables[128]
    assert rebuilt.scheduler_metadata is captured.scheduler_metadata
    assert captured.seq_lens.tolist() == [390, 391]
    assert smaller.seq_lens.tolist() == [391]
    assert all(call.kwargs["causal"] is causal for call in schedule.call_args_list)


@pytest.mark.parametrize("pitch", [2, 3])
def test_packed_draft_keeps_write_slots_and_reads_original_kv(draft_group, monkeypatch, pitch):
    config, layers, common, _ = draft_group
    metadata = build_draft(config, layers).build(0, common)
    layer = list(layers.values())[1]
    storage = torch.arange(9 * pitch * 128).view(9, pitch, 128, 1, 1).expand(-1, -1, -1, 1, 128).contiguous()
    key, value = storage[:, 0], storage[:, 1]
    query = torch.empty(16, 4, 128, dtype=torch.bfloat16)
    attention = Mock(return_value=query)
    write = Mock()
    monkeypatch.setattr(flash_attention_v3, "flash_attn_with_kvcache", attention)
    monkeypatch.setattr(layer.impl, "do_kv_cache_update", write)
    layer.impl.forward(layer, query, query[:, :1], query[:, :1], (key, value), metadata, output=torch.empty_like(query))
    write.assert_called_once()
    assert torch.equal(write.call_args.args[-1], common.slot_mapping)
    _, read_k, read_v = attention.call_args.args
    ids = attention.call_args.kwargs["page_table"]
    assert read_k.data_ptr() == key.data_ptr() and read_v.data_ptr() == value.data_ptr()
    assert ids[0].tolist() == [pitch, pitch, pitch, 4 * pitch]
    assert torch.equal(read_k[ids], key[metadata.window_tables[128]])
    assert torch.equal(read_v[ids], value[metadata.window_tables[128]])


@pytest.mark.parametrize("width,tokens", [(0, 0), (8, 15)])
def test_reject_invalid_query_rows(draft_group, width, tokens):
    config, layers, common, _ = draft_group
    common.max_query_len = width
    common.num_actual_tokens = tokens
    with pytest.raises(ValueError, match="uniform query"):
        build_draft(config, layers).build_for_cudagraph_capture(common)
