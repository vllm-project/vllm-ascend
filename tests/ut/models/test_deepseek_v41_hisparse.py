# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.models.deepseek_v41.hisparse import (
    create_source_handle,
    finish_source_write,
    offloaded_sources,
    owner_number,
    prepare_cache_views,
    prepare_source_batch,
    prepare_source_write_kv,
    resident_write_slots,
    resolve_attention,
)


def _vllm_config_with_sources(sources=None):
    extra = {} if sources is None else {"dsv41_sources": sources}
    return SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra))


def test_offloaded_sources_default_and_validation():
    assert offloaded_sources(_vllm_config_with_sources()) == {20}
    assert offloaded_sources(_vllm_config_with_sources([2, 20])) == {2, 20}
    with pytest.raises(ValueError, match="dsv41_sources"):
        offloaded_sources(_vllm_config_with_sources([99]))
    with pytest.raises(ValueError, match="dsv41_sources"):
        offloaded_sources(_vllm_config_with_sources([]))


def test_resident_write_slots_c1_and_c2():
    slots = torch.tensor([0, 1, 2, 3, -1, 5], dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 4], dtype=torch.int32)

    c1_meta = SimpleNamespace(
        num_input_tokens=6,
        compress_ratio=1,
        flat_slot_mapping=torch.tensor([0, 1, -1, 3, 4, 5], dtype=torch.int64),
        query_start_loc=query_start_loc,
        num_actual_reqs=1,
        num_actual_tokens=4,
        positions=positions,
    )
    assert resident_write_slots(slots, c1_meta).tolist() == [0, 1, -1, 3, -1, -1]

    c2_meta = SimpleNamespace(
        num_input_tokens=6,
        compress_ratio=2,
        flat_slot_mapping=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64),
        query_start_loc=query_start_loc,
        num_actual_reqs=1,
        num_actual_tokens=4,
        positions=positions,
    )
    assert resident_write_slots(slots, c2_meta).tolist() == [-1, 0, -1, 1, -1, -1]


def test_finish_source_write_guards():
    handle = MagicMock()
    handle.runtime.request_state_indices = torch.tensor([0], dtype=torch.int32)

    cap_meta = SimpleNamespace(
        hisparse_for_capture=True,
        flat_slot_mapping=torch.tensor([0], dtype=torch.int64),
        req_id_per_token=torch.tensor([0], dtype=torch.int32),
    )
    finish_source_write(handle, cap_meta)
    handle.finish_kv_update.assert_not_called()

    real_meta = SimpleNamespace(
        hisparse_for_capture=False,
        flat_slot_mapping=torch.tensor([0], dtype=torch.int64),
        req_id_per_token=torch.tensor([0], dtype=torch.int32),
    )
    with patch("vllm_ascend.models.deepseek_v41.hisparse.has_kv_transfer_group", return_value=False):
        finish_source_write(handle, real_meta)
    handle.finish_kv_update.assert_not_called()

    no_meta_group = MagicMock()
    no_meta_group.has_connector_metadata.return_value = False
    with (
        patch("vllm_ascend.models.deepseek_v41.hisparse.has_kv_transfer_group", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.hisparse.get_kv_transfer_group", return_value=no_meta_group),
    ):
        finish_source_write(handle, real_meta)
    handle.finish_kv_update.assert_not_called()

    active_group = MagicMock()
    active_group.has_connector_metadata.return_value = True
    with (
        patch("vllm_ascend.models.deepseek_v41.hisparse.has_kv_transfer_group", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.hisparse.get_kv_transfer_group", return_value=active_group),
    ):
        finish_source_write(handle, real_meta)
    handle.runtime.invalidate_written_slots.assert_called_once()
    handle.finish_kv_update.assert_called_once()


def test_prepare_cache_views_pa_bbnd_and_mxfp4():
    layer_name = "model.layers.20.self_attn.long_kv_cache"
    kv_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=320,
        dtype=torch.uint8,
        model_version="deepseek_v41",
        tokens_per_state=2,
    )
    kv_raw = torch.zeros((4, 1, 64, 320), dtype=torch.uint8)
    kv_caches = {layer_name: kv_raw}
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[layer_name], kv_cache_spec=kv_spec)],
    )
    prepare_cache_views(kv_cache_config, kv_caches)
    assert kv_caches[layer_name].shape == (4, 64, 1, 320)

    idx_name = "model.layers.20.self_attn.indexer.k_cache"
    idx_spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.int8,
        model_version="deepseek_v41",
        scale_dtype=torch.uint8,
        scale_dim=4,
        tokens_per_state=1,
    )
    idx_raw = torch.zeros((4, 128, 132), dtype=torch.uint8)
    kv_caches = {idx_name: idx_raw}
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[idx_name], kv_cache_spec=idx_spec)],
    )
    prepare_cache_views(kv_cache_config, kv_caches)
    key, scale = kv_caches[idx_name]
    assert key.shape == (4, 128, 1, 128)
    assert scale.shape == (4, 128, 1, 4)


def test_resolve_attention_masks_trailing_decode_indices_and_reuses_group():
    @dataclass
    class _DummyMeta:
        num_decode_tokens: int
        num_actual_tokens: int
        num_reqs: int
        storage_block_size: int
        req_id_per_token: torch.Tensor
        query_start_loc: torch.Tensor
        block_table: torch.Tensor | None
        cache_seq_lens: torch.Tensor | None
        cmp_residual: torch.Tensor | None

    hot_cache = torch.zeros((2, 64, 320), dtype=torch.uint8)
    handle = SimpleNamespace(
        runtime=SimpleNamespace(hot=SimpleNamespace(attention_cache=hot_cache)),
        source_block_table=torch.zeros((2, 4), dtype=torch.int32),
        _v41_physical_table=torch.arange(2, dtype=torch.int32).expand(2, -1).contiguous(),
        _v41_physical_lengths=torch.full((2,), 128, dtype=torch.int32),
        _v41_topk_cols=torch.arange(6, dtype=torch.int32),
        swap_in=MagicMock(
            return_value=(torch.full((2, 6), 7, dtype=torch.int32), torch.tensor([3, 1], dtype=torch.int32))
        ),
    )
    meta = _DummyMeta(
        num_decode_tokens=2,
        num_actual_tokens=2,
        num_reqs=2,
        storage_block_size=64,
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        block_table=None,
        cache_seq_lens=None,
        cmp_residual=torch.tensor([1], dtype=torch.int32),
    )
    logical_indices = torch.tensor([[10, 11, 12, 0, 99, 0], [20, 0, 0, 5, 0, 0]], dtype=torch.int32)
    logical_lengths = torch.tensor([[3], [1]], dtype=torch.int32)

    cache, attn_meta, indices, lengths = resolve_attention(
        handle, meta, logical_indices, new_index_group=True, logical_lengths=logical_lengths
    )
    passed_indices = handle.swap_in.call_args.args[2]
    assert passed_indices.tolist() == [[10, 11, 12, -1, -1, -1], [20, -1, -1, -1, -1, -1]]
    assert cache.shape == (2, 64, 1, 320)
    assert attn_meta.cmp_residual is None
    assert lengths.shape == (2, 1)
    assert resolve_attention(handle, meta, logical_indices, new_index_group=False) == (
        cache,
        attn_meta,
        indices,
        lengths,
    )
    handle.swap_in.assert_called_once()


def test_prepare_source_write_kv_and_batch_replay_skip():
    handle = MagicMock()
    meta = SimpleNamespace()
    prepare_source_write_kv(handle, meta)
    assert handle._v41_replay_kv_written is False
    assert handle._v41_skip_source_write is False
    handle.prepare_group_for_batch.assert_called_once_with(meta)

    handle._v41_replay_kv_written = True
    prepare_source_batch(handle, meta)
    assert handle._v41_replay_kv_written is False
    assert handle._v41_skip_source_write is True
    handle.runtime.begin_forward.assert_called_once()
    assert handle.prepare_group_for_batch.call_count == 1

    prepare_source_batch(handle, meta)
    assert handle._v41_skip_source_write is False
    assert handle.prepare_group_for_batch.call_count == 2


def test_owner_number_handles_non_layer_names():
    assert owner_number("model.layers.20.self_attn.long_kv_cache") == 20
    assert owner_number("mtp.0.self_attn.swa_cache") == -1


def test_create_source_handle_checks_core_contract_and_passes_num_states():
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"dsv41_sources": [20]}),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=320,
        dtype=torch.uint8,
        model_version="deepseek_v41",
        tokens_per_state=2,
    )

    def _legacy_create(cfg, topk, *, is_index_group_leader, row_width, kv_dtype):
        raise AssertionError("should not be called")

    with (
        patch("vllm_ascend.models.deepseek_v41.hisparse.create_hisparse_cache_handle", _legacy_create),
        pytest.raises(RuntimeError, match="vllm-project/vllm#65905"),
    ):
        create_source_handle(vllm_config, 20, spec)

    captured = {}

    def _new_create(cfg, topk, *, is_index_group_leader, row_width, kv_dtype, storage_block_size):
        captured.update(
            topk=topk,
            is_index_group_leader=is_index_group_leader,
            row_width=row_width,
            kv_dtype=kv_dtype,
            storage_block_size=storage_block_size,
        )
        return SimpleNamespace(runtime=SimpleNamespace())

    class _RuntimeWithInvalidate:
        def invalidate_written_slots(self, *args, **kwargs):
            pass

    with (
        patch("vllm_ascend.models.deepseek_v41.hisparse.create_hisparse_cache_handle", _new_create),
        patch("vllm_ascend.models.deepseek_v41.hisparse.HiSparseRuntime", _RuntimeWithInvalidate),
    ):
        handle = create_source_handle(vllm_config, 20, spec)

    assert handle is not None
    assert captured == {
        "topk": 2048,
        "is_index_group_leader": True,
        "row_width": 320,
        "kv_dtype": torch.uint8,
        "storage_block_size": 64,
    }
    assert handle.runtime._ascend_v41_source is True
    assert handle.runtime._ascend_v41_handle is handle
