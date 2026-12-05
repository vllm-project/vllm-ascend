# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.attention import attention_v1
from vllm_ascend.attention.kv_cache_view import (
    dense_paged_kv_views,
    dense_paged_kv_write_views,
    remap_paged_block_table,
    remap_paged_slots,
    validate_paged_block_table_buffer,
)


@pytest.mark.parametrize("factor", [2, 3])
@pytest.mark.parametrize("offset", [0, 17])
def test_dense_paged_kv_views_alias_pages(factor, offset):
    pages, block, hidden = 7, 4, 8
    storage = torch.arange(offset + pages * factor * block * hidden, dtype=torch.float16)
    key = storage.as_strided((pages, block, hidden), (factor * block * hidden, hidden, 1), offset)
    value = storage.as_strided(key.shape, key.stride(), offset + block * hidden)
    table = torch.tensor([[6, 0, 3], [5, 1, 2]], dtype=torch.int32)
    dense_key, dense_value, stride = dense_paged_kv_views(key, value, table)
    assert stride == factor
    assert dense_key.untyped_storage().data_ptr() == key.untyped_storage().data_ptr()
    assert dense_value.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    for page in range(pages):
        torch.testing.assert_close(dense_key[page * factor], key[page])
        torch.testing.assert_close(dense_value[page * factor], value[page])
    torch.testing.assert_close(remap_paged_block_table(table, stride), table * factor)
    assert table.tolist() == [[6, 0, 3], [5, 1, 2]]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_dense_writer_maps_slots_without_mutating_scheduler_input(dtype):
    pages, block, heads, dim, factor = 7, 4, 2, 8, 3
    storage = torch.zeros((pages * factor + 1) * block * heads * dim, dtype=torch.float16)
    key = storage.as_strided((pages, block, heads, dim), (factor * block * heads * dim, heads * dim, dim, 1))
    value = storage.as_strided(key.shape, key.stride(), block * heads * dim)
    slots = torch.tensor([-1, block - 1, block, pages * block - 1], dtype=dtype)
    before = slots.clone()
    dense_key, dense_value, stride = dense_paged_kv_write_views(key, value, slots)
    mapped = remap_paged_slots(slots, block, stride)
    assert stride == factor
    assert dense_key.is_contiguous() and dense_value.is_contiguous()
    torch.testing.assert_close(mapped, torch.tensor([-1, 3, 12, 75], dtype=dtype))
    torch.testing.assert_close(slots, before)


@pytest.mark.parametrize("device", ["meta", "fake-cpu"])
def test_dense_paged_aliases_skip_tensors_without_real_storage(device):
    with FakeTensorMode() if device == "fake-cpu" else torch.device("meta"):
        cache = torch.empty_strided((3, 4, 1, 8), (64, 8, 8, 1), dtype=torch.float16)
        cache_view = cache.view(3, 4, 8)
        table = torch.empty((1, 2), dtype=torch.int32)
        slots = torch.empty(4, dtype=torch.int32)
        mapped_table = torch.empty_like(table)

    read_key, read_value, read_stride = dense_paged_kv_views(cache_view, cache_view, table)
    write_key, write_value, write_stride = dense_paged_kv_write_views(cache, cache, slots)
    assert read_key is cache_view and read_value is cache_view and read_stride == 1
    assert write_key is cache and write_value is cache and write_stride == 1
    with pytest.raises(ValueError, match="requires real source and destination storage"):
        validate_paged_block_table_buffer(table, mapped_table)


def test_dense_paged_aliases_skip_missing_scheduler_metadata():
    cache = torch.empty_strided((3, 4, 1, 8), (64, 8, 8, 1), dtype=torch.float16)
    cache_view = cache.view(3, 4, 8)
    assert dense_paged_kv_views(cache_view, cache_view, None)[2] == 1
    assert dense_paged_kv_write_views(cache, cache, None)[2] == 1


@pytest.mark.parametrize("entrypoint", ["do_kv_cache_update", "reshape_and_cache"])
def test_backend_writer_passes_aliases_and_mapped_slots(monkeypatch, entrypoint):
    block, pages, dim, factor = 4, 7, 8, 3
    key = torch.zeros(pages * factor * block * dim, dtype=torch.float16).as_strided(
        (pages, block, 1, dim), (factor * block * dim, dim, dim, 1)
    )
    value = torch.zeros(pages * factor * block * dim, dtype=torch.float16).as_strided(key.shape, key.stride())
    backend = attention_v1.AscendAttentionBackendImpl.__new__(attention_v1.AscendAttentionBackendImpl)
    backend.__dict__.update(
        key_cache=key,
        value_cache=value,
        attn_type=attention_v1.AttentionType.DECODER,
        vllm_config=SimpleNamespace(
            speculative_config=None, parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        use_bnsd_kv_cache=False,
        use_pcp=False,
        enable_c8_quant=False,
        sliding_window=None,
        sinks=None,
        kv_sharing_target_layer_name=None,
    )
    monkeypatch.setattr(attention_v1, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False))
    monkeypatch.setattr(attention_v1, "notify_kv_cache_written", Mock())
    writer = Mock()
    monkeypatch.setattr(attention_v1.DeviceOperator, "reshape_and_cache", writer)
    slots = torch.tensor([-1, block - 1, block, pages * block - 1], dtype=torch.int32)
    token_kv = torch.zeros((4, 1, dim), dtype=key.dtype)
    if entrypoint == "do_kv_cache_update":
        backend.do_kv_cache_update(None, token_kv, token_kv, [key, value], slots)
    else:
        metadata = SimpleNamespace(slot_mapping=slots, num_actual_tokens=4)
        backend.reshape_and_cache(token_kv, token_kv, token_kv, [key, value], metadata, token_kv)
    args = writer.call_args.kwargs
    assert args["key_cache"].is_contiguous() and args["value_cache"].is_contiguous()
    torch.testing.assert_close(args["slot_mapping"], torch.tensor([-1, 3, 12, 75], dtype=torch.int32))


def test_dense_paged_path_is_limited_to_supported_backend(monkeypatch):
    backend = attention_v1.AscendAttentionBackendImpl.__new__(attention_v1.AscendAttentionBackendImpl)
    backend.__dict__.update(
        attn_type=attention_v1.AttentionType.DECODER,
        vllm_config=SimpleNamespace(
            speculative_config=None, parallel_config=SimpleNamespace(decode_context_parallel_size=1)
        ),
        use_bnsd_kv_cache=False,
        use_pcp=False,
        enable_c8_quant=False,
        sliding_window=None,
        sinks=None,
        kv_sharing_target_layer_name=None,
    )
    monkeypatch.setattr(attention_v1, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False))
    assert backend._supports_dense_paged_kv()
    backend.enable_c8_quant = True
    assert not backend._supports_dense_paged_kv()

    backend.enable_c8_quant = False
    backend.vllm_config.parallel_config.decode_context_parallel_size = 2
    assert not backend._supports_dense_paged_kv()

    backend.__dict__.pop("vllm_config")
    assert not backend._supports_dense_paged_kv()


def test_graph_capture_remaps_each_replay_into_the_fia_block_table(monkeypatch):
    source = torch.tensor([[1, 3]], dtype=torch.int32)
    current = torch.tensor([[4, 2]], dtype=torch.int32)
    cache = torch.empty_strided((5, 4, 1, 8), (96, 8, 8, 1), dtype=torch.float16)
    backend = attention_v1.AscendAttentionBackendImpl.__new__(attention_v1.AscendAttentionBackendImpl)
    backend.__dict__.update(
        key_cache=cache,
        value_cache=cache,
        use_bnsd_kv_cache=False,
        enable_c8_quant=False,
        sliding_window=None,
        num_kv_heads=1,
        num_heads=1,
        scale=1.0,
        _layer_name="layer",
        _use_max_workspace_for_fia_graph=False,
    )
    metadata = SimpleNamespace(
        attn_state=attention_v1.AscendAttentionState.DecodeOnly,
        causal=True,
        block_tables=source,
        actual_seq_lengths_q=[1],
        seq_lens_list=[1],
        num_actual_tokens=1,
    )
    monkeypatch.setattr(backend, "_supports_dense_paged_kv", lambda: True)
    monkeypatch.setattr(backend, "_get_fia_mask_params", lambda *_: (None, 3, 16, 16))
    monkeypatch.setattr(attention_v1, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False))
    monkeypatch.setattr(attention_v1, "get_capture_resource", Mock(return_value=None))
    monkeypatch.setattr(attention_v1, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=Mock()))
    register = Mock()
    monkeypatch.setattr(attention_v1, "register_task", register)
    query = torch.empty((1, 1, 8), dtype=cache.dtype)
    backend.full_graph_fia(query, query, query, metadata, torch.empty_like(query))

    remap, remap_args, table_provider = register.call_args_list[0].args
    _, fia_args, fia_provider = register.call_args_list[1].args
    assert fia_args["key"].is_contiguous()
    assert fia_args["block_table"] is remap_args["out"]
    remap(**remap_args)
    torch.testing.assert_close(fia_args["block_table"], torch.tensor([[3, 9]], dtype=torch.int32))

    replay_context = {"layer": SimpleNamespace(**{**vars(metadata), "block_tables": current, "max_query_len": 1})}
    replay_input = table_provider.resolve(replay_context)
    assert replay_input["input"] is current
    remap(**(remap_args | replay_input))
    fia_params = fia_provider.resolve(replay_context)
    assert fia_params["block_table"] is fia_args["block_table"]
    assert fia_params["atten_mask"] is None and fia_params["sparse_mode"] == 0
    torch.testing.assert_close(fia_params["block_table"], torch.tensor([[12, 6]], dtype=torch.int32))
    torch.testing.assert_close(source, torch.tensor([[1, 3]], dtype=torch.int32))
