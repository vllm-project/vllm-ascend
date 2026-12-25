# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config.attention import HiSparseConfig
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    SparseCacheRole,
    compute_layout_strides,
)

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendCircularBufferSpec,
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.hisparse.backend import AscendHiSparseBackend, initialize_worker_dma
from vllm_ascend.hisparse.worker import (
    AscendHiSparseConnectorWorker,
    _ascend_storage_block_size,
    _invalidate_written_storage_rows,
    compressed_row_mirror_spans,
)
from vllm_ascend.models.deepseek_v41.hisparse import (
    _to_layer_configs,
    build_request_ids,
    cache_groups,
    create_source_handle,
    finish_source_write,
    offloaded_sources,
    owner_number,
    prepare_cache_views,
    prepare_source_batch,
    prepare_source_write_kv,
    resident_write_slots,
    resolve_attention,
    resolve_native_specs,
)
from vllm_ascend.utils import vllm_version_is


@dataclass
class _DecodeMeta:
    num_decode_tokens: int
    num_actual_tokens: int
    num_reqs: int
    storage_block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    block_table: torch.Tensor | None
    cache_seq_lens: torch.Tensor | None
    cmp_residual: object = None


def _mla_spec(head_size=320, dtype=torch.uint8, tokens_per_state=2, **kwargs):
    return AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        model_version="deepseek_v41",
        tokens_per_state=tokens_per_state,
        **kwargs,
    )


def _kv_config(layer_names, spec, num_blocks=4):
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)],
    )


def _vllm_config_with_sources(sources=None):
    extra = {} if sources is None else {"dsv41_sources": sources}
    return SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config=extra))


def test_offloaded_sources_and_owner_number():
    assert offloaded_sources(_vllm_config_with_sources()) == {20}
    assert offloaded_sources(_vllm_config_with_sources([2, 20])) == {2, 20}
    for bad in ([99], []):
        with pytest.raises(ValueError, match="dsv41_sources"):
            offloaded_sources(_vllm_config_with_sources(bad))
    assert owner_number("model.layers.20.self_attn.long_kv_cache") == 20
    assert owner_number("mtp.0.self_attn.swa_cache") == -1


@pytest.mark.parametrize(
    ("slots", "compress_ratio", "flat_map", "token_rows", "expected"),
    [
        ([0, 1, 2, 3, -1, 5], 1, [0, 1, -1, 3, 4, 5], None, [0, 1, -1, 3, -1, -1]),
        ([0, 1, 2, 3, -1, 5], 2, [0, 1, 2, 3, 4, 5], None, [-1, 0, -1, 1, -1, -1]),
        ([10, 11, 12, 13, 14, 15], 1, [0, -1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [10, -1, 12, 13, -1, -1]),
    ],
)
def test_resident_write_slots(slots, compress_ratio, flat_map, token_rows, expected):
    meta = SimpleNamespace(
        num_input_tokens=6,
        compress_ratio=compress_ratio,
        flat_slot_mapping=torch.tensor(flat_map, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        num_actual_reqs=1,
        num_actual_tokens=4,
        positions=torch.arange(6, dtype=torch.int32),
        hisparse_token_rows=None if token_rows is None else torch.tensor(token_rows, dtype=torch.int32),
    )
    assert resident_write_slots(torch.tensor(slots, dtype=torch.int32), meta).tolist() == expected


def test_build_request_ids_fast_path():
    token_rows = torch.arange(4, dtype=torch.int32)
    qsl = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    out_fast, out_bucket = torch.empty(4, dtype=torch.int32), torch.empty(4, dtype=torch.int32)
    build_request_ids(token_rows, qsl, out_fast, uniform_decode=True)
    build_request_ids(token_rows, qsl, out_bucket, uniform_decode=False)
    assert out_fast.tolist() == out_bucket.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("for_capture", "has_group", "has_meta", "should_call"),
    [
        (True, True, True, False),
        (False, False, True, False),
        (False, True, False, False),
        (False, True, True, True),
    ],
)
def test_finish_source_write_guards(for_capture, has_group, has_meta, should_call):
    handle = MagicMock()
    handle.runtime.request_state_indices = torch.tensor([0], dtype=torch.int32)
    meta = SimpleNamespace(
        hisparse_for_capture=for_capture,
        flat_slot_mapping=torch.tensor([0], dtype=torch.int64),
        req_id_per_token=torch.tensor([0], dtype=torch.int32),
    )
    group = MagicMock()
    group.has_connector_metadata.return_value = has_meta
    with (
        patch("vllm_ascend.models.deepseek_v41.hisparse.has_kv_transfer_group", return_value=has_group),
        patch("vllm_ascend.models.deepseek_v41.hisparse.get_kv_transfer_group", return_value=group),
    ):
        finish_source_write(handle, meta)
    assert handle.finish_kv_update.call_count == int(should_call)
    assert handle.runtime.invalidate_written_slots.call_count == int(should_call)


def test_finish_source_write_uses_cache_ops_when_core_lacks_invalidate():
    table = torch.zeros((4, 16), dtype=torch.int32)
    cache_ops = MagicMock()
    runtime = SimpleNamespace(
        request_state_indices=torch.tensor([0], dtype=torch.int32),
        index_group=SimpleNamespace(device_global_indices=table),
        cache_ops=cache_ops,
    )
    handle = SimpleNamespace(runtime=runtime, finish_kv_update=MagicMock())
    meta = SimpleNamespace(
        hisparse_for_capture=False,
        flat_slot_mapping=torch.tensor([1, 2], dtype=torch.int64),
        req_id_per_token=torch.tensor([0, 0], dtype=torch.int32),
    )
    active_group = MagicMock()
    active_group.has_connector_metadata.return_value = True
    with (
        patch("vllm_ascend.models.deepseek_v41.hisparse.has_kv_transfer_group", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.hisparse.get_kv_transfer_group", return_value=active_group),
    ):
        finish_source_write(handle, meta)
    args = cache_ops.hisparse_invalidate_written_slots.call_args.args
    assert (args[0].tolist(), args[4], args[5]) == ([table.data_ptr()], 4, 16)
    handle.finish_kv_update.assert_called_once()


def test_prepare_cache_views_pa_bbnd_and_mxfp4():
    kv_name = "model.layers.20.self_attn.long_kv_cache"
    kv_caches = {kv_name: torch.zeros((4, 1, 64, 320), dtype=torch.uint8)}
    prepare_cache_views(_kv_config([kv_name], _mla_spec()), kv_caches)
    assert kv_caches[kv_name].shape == (4, 64, 1, 320)

    idx_name = "model.layers.20.self_attn.indexer.k_cache"
    idx_spec = _mla_spec(head_size=128, dtype=torch.int8, tokens_per_state=1, scale_dtype=torch.uint8, scale_dim=4)
    kv_caches = {idx_name: torch.zeros((4, 128, 132), dtype=torch.uint8)}
    prepare_cache_views(_kv_config([idx_name], idx_spec), kv_caches)
    key, scale = kv_caches[idx_name]
    assert (key.shape, scale.shape) == ((4, 128, 1, 128), (4, 128, 1, 4))


def test_resolve_attention_masks_trailing_decode_indices_and_reuses_group():
    hot_cache = torch.zeros((2, 64, 320), dtype=torch.uint8)
    host_block_table = torch.zeros((2, 4), dtype=torch.int32)
    handle = SimpleNamespace(
        runtime=SimpleNamespace(hot=SimpleNamespace(attention_cache=hot_cache)),
        **(
            {"source_block_table": host_block_table}
            if vllm_version_is("0.35.0")
            else {"host_block_table": host_block_table}
        ),
        _v41_physical_table=torch.arange(2, dtype=torch.int32).expand(2, -1).contiguous(),
        _v41_physical_lengths=torch.full((2,), 128, dtype=torch.int32),
        _v41_topk_cols=torch.arange(6, dtype=torch.int32),
        swap_in=MagicMock(
            return_value=(torch.full((2, 6), 7, dtype=torch.int32), torch.tensor([3, 1], dtype=torch.int32))
        ),
    )
    meta = _DecodeMeta(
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

    result = resolve_attention(handle, meta, logical_indices, new_index_group=True, logical_lengths=logical_lengths)
    cache, attn_meta, _, lengths = result
    assert handle.swap_in.call_args.args[2].tolist() == [[10, 11, 12, -1, -1, -1], [20, -1, -1, -1, -1, -1]]
    assert cache.shape == (2, 64, 1, 320)
    assert attn_meta.cmp_residual is None
    assert lengths.shape == (2, 1)
    assert resolve_attention(handle, meta, logical_indices, new_index_group=False) == result
    handle.swap_in.assert_called_once()


def test_prepare_source_write_kv_and_batch_replay_skip():
    handle, meta = MagicMock(), SimpleNamespace()
    prepare_source_write_kv(handle, meta)
    assert (handle._v41_replay_kv_written, handle._v41_skip_source_write) == (False, False)
    handle.prepare_group_for_batch.assert_called_once_with(meta)

    handle._v41_replay_kv_written = True
    prepare_source_batch(handle, meta)
    assert (handle._v41_replay_kv_written, handle._v41_skip_source_write) == (False, True)
    handle.runtime.begin_forward.assert_called_once()
    assert handle.prepare_group_for_batch.call_count == 1

    prepare_source_batch(handle, meta)
    assert handle._v41_skip_source_write is False
    assert handle.prepare_group_for_batch.call_count == 2


def test_create_source_handle_standalone_binding_and_native_core():
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object()),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"dsv41_sources": [20]}),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    spec = _mla_spec()
    bound = {}

    def _legacy_create(cfg, topk, *, is_index_group_leader, row_width, kv_dtype):
        runtime = SimpleNamespace(bind_hot_cache=lambda *a, block_size, **kw: bound.setdefault("hot", block_size))
        return SimpleNamespace(
            runtime=runtime, bind_cache=lambda *a, block_size, **kw: bound.setdefault("res", block_size)
        )

    with patch("vllm_ascend.models.deepseek_v41.hisparse.create_hisparse_cache_handle", _legacy_create):
        legacy = create_source_handle(vllm_config, 20, spec)
    legacy.bind_cache(block_size=128)
    legacy.runtime.bind_hot_cache(block_size=128)
    assert bound == {"res": 64, "hot": 64}
    assert (legacy.runtime._ascend_storage_block_size, legacy.runtime._ascend_logical_block_size) == (64, 128)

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

    with patch("vllm_ascend.models.deepseek_v41.hisparse.create_hisparse_cache_handle", _new_create):
        handle = create_source_handle(vllm_config, 20, spec)
    assert captured == {
        "topk": 2048,
        "is_index_group_leader": True,
        "row_width": 320,
        "kv_dtype": torch.uint8,
        "storage_block_size": 64,
    }
    assert handle.runtime._ascend_prepare_cache_views is prepare_cache_views
    assert callable(handle.runtime._ascend_post_create_cache_ops)


def test_backend_prepare_kv_cache_views_invokes_registered_hook_once():
    backend, hook, kv_cache_config, kv_caches = AscendHiSparseBackend(), MagicMock(), MagicMock(), {}
    plain = SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=SimpleNamespace()))
    hooked = SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=SimpleNamespace(_ascend_prepare_cache_views=hook)))
    ctx = {
        "model.layers.2.self_attn.long_kv_cache": hooked,
        "model.layers.20.self_attn.long_kv_cache": hooked,
        "l0": plain,
    }
    with patch("vllm_ascend.hisparse.binding.prepare_hisparse_cache_views") as generic_prepare:
        backend.prepare_kv_cache_views(kv_cache_config, kv_caches, ctx)
    generic_prepare.assert_called_once_with(kv_cache_config, kv_caches, ctx)
    hook.assert_called_once_with(kv_cache_config, kv_caches)

    with patch("vllm_ascend.hisparse.binding.prepare_hisparse_cache_views") as generic_prepare:
        backend.prepare_kv_cache_views(kv_cache_config, kv_caches, {"l0": plain})
    generic_prepare.assert_called_once()
    assert hook.call_count == 1


def test_written_hot_invalidation_uses_source_storage_rows():
    c1, c2 = object(), object()
    invalidate = MagicMock()
    slots = torch.tensor([384, 385, -1, 511, 512])
    requests = torch.tensor([0, 0, 1, 1, 2])

    _invalidate_written_storage_rows(invalidate, {id(c2): 2}, [c1, c2], slots, requests)

    c1_call, c2_call = invalidate.call_args_list
    assert c1_call.args[0] == [c1]
    assert c1_call.args[1] is slots
    assert c2_call.args[0] == [c2]
    assert c2_call.args[1].tolist() == [-1, 192, -1, 255, -1]
    assert c1_call.args[2] is c2_call.args[2] is requests


def test_compressed_row_mirror_spans_c2():
    blocks, offsets, dst_rows, counts = compressed_row_mirror_spans(
        np.array([0, 4, 128], dtype=np.int64),
        np.array([0, 4, 256], dtype=np.int64),
        np.array([1, 4, 3], dtype=np.int64),
        logical_block_size=128,
        storage_block_size=64,
    )
    assert (blocks.tolist(), offsets.tolist(), dst_rows.tolist(), counts.tolist()) == ([0, 1], [2, 0], [2, 128], [2, 1])
    with pytest.raises(ValueError, match="mismatched compression offsets"):
        compressed_row_mirror_spans(
            np.array([1], dtype=np.int64),
            np.array([2], dtype=np.int64),
            np.array([2], dtype=np.int64),
            logical_block_size=128,
            storage_block_size=64,
        )


@pytest.mark.parametrize(("ring_dtype", "expected_swa_width"), [(torch.bfloat16, 2), (torch.float32, 4)])
def test_cache_groups_splits_rings_and_caps_swa_width(ring_dtype, expected_swa_width):
    specs = {
        "model.layers.20.self_attn.long_kv_cache": _mla_spec(tokens_per_state=1),
        "model.layers.20.self_attn.indexer.k_cache": _mla_spec(
            head_size=64, tokens_per_state=1, cache_role=SparseCacheRole.INDEXER, scale_dim=4, scale_dtype=torch.uint8
        ),
        **{
            f"model.layers.{lid}.self_attn.compressor.state_cache": AscendCircularBufferSpec(
                block_size=32, num_kv_heads=1, head_size=1024, dtype=ring_dtype
            )
            for lid in (2, 8, 14)
        },
        **{
            f"model.layers.{lid}.self_attn.swa_cache": AscendSlidingWindowMLASpec(
                block_size=128,
                num_kv_heads=1,
                head_size=544,
                dtype=torch.uint8,
                sliding_window=128,
                cache_dtype_str="a5_mxfp8_bf16_scale",
                model_version="deepseek_v41",
                alignment=None,
            )
            for lid in range(8)
        },
    }
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig(eager_host_mirror=False)),
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"dsv41_sources": [20]}, has_connector=lambda _n: False
        ),
        model_config=SimpleNamespace(
            max_model_len=4096,
            hf_config=SimpleNamespace(index_topk=512),
            hf_text_config=SimpleNamespace(index_topk=512),
        ),
        cache_config=SimpleNamespace(block_size=128, kv_cache_layout=None, get_resolved_kv_cache_layout=lambda: None),
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=4096),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    groups = cache_groups(vllm_config, specs)
    assert all(isinstance(g, KVCacheGroup) for g in groups)
    assert [len(g.layer_names) for g in groups if g.layer_names[0].endswith(".compressor.state_cache")] == [1, 1, 1]
    assert [len(g.layer_names) for g in groups if g.layer_names[0].endswith(".swa_cache")] == [expected_swa_width] * (
        8 // expected_swa_width
    )
    native_groups = AscendKVCacheConfigBuilder()._get_native_groups(vllm_config, _to_layer_configs(specs))
    assert [g.layer_names for g in native_groups] == [g.layer_names for g in groups]


def test_resolve_attention_resets_swap_step_for_shared_source_index_groups():
    state = {"step": 0, "calls": 0}
    hot_cache = torch.zeros((2, 4, 8), dtype=torch.uint8)

    def _swap_in(req_id_per_token, block_table, logical_indices, **kwargs):
        n = logical_indices.shape[0]
        if (state["step"] + 1) * n > 12:
            raise ValueError(f"overflow: stop={(state['step'] + 1) * n}, capacity=12")
        state["step"] += 1
        state["calls"] += 1
        return logical_indices, torch.full((n,), logical_indices.shape[1], dtype=torch.int32)

    runtime = SimpleNamespace(
        hot=SimpleNamespace(attention_cache=hot_cache),
        begin_forward=lambda: state.__setitem__("step", 0),
    )
    host_block_table = torch.zeros((2, 4), dtype=torch.int32)
    handle = SimpleNamespace(
        runtime=runtime,
        **(
            {"source_block_table": host_block_table}
            if vllm_version_is("0.35.0")
            else {"host_block_table": host_block_table}
        ),
        _v41_hot_attention_cache=hot_cache.unsqueeze(2),
        _v41_physical_table=torch.zeros((2, 2), dtype=torch.int32),
        _v41_physical_lengths=torch.full((2,), 8, dtype=torch.int32),
        _v41_topk_cols=torch.arange(4, dtype=torch.int32),
        swap_in=_swap_in,
    )
    meta = _DecodeMeta(
        12,
        12,
        2,
        128,
        torch.zeros(12, dtype=torch.int32),
        torch.tensor([0, 6, 12], dtype=torch.int32),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.tensor([128, 128], dtype=torch.int32),
    )
    for group in range(5):
        indices = torch.full((12, 4), group, dtype=torch.int32)
        resolved = resolve_attention(handle, meta, indices, new_index_group=True)
        follower = resolve_attention(handle, meta, indices, new_index_group=False)
        assert follower is resolved
        torch.testing.assert_close(follower[2], indices)
    assert state["calls"] == 5


def test_ascend_storage_block_size_respects_view_for_mixed_c2_c1_sources():
    c2_handle = SimpleNamespace(
        runtime=SimpleNamespace(_ascend_storage_block_size=64, invalidate_sorted_slots=MagicMock()),
        view=SimpleNamespace(block_size=64),
    )
    c1_handle = SimpleNamespace(
        runtime=SimpleNamespace(invalidate_sorted_slots=MagicMock()),
        view=SimpleNamespace(block_size=128),
    )
    assert (_ascend_storage_block_size(c2_handle, default=64), _ascend_storage_block_size(c1_handle, default=64)) == (
        64,
        128,
    )

    worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
    worker.kernel_block_size = 64
    worker.cache_handles = [c2_handle, c1_handle]
    worker._group_leaders = [("layer14", c2_handle), ("layer20", c1_handle)]
    worker.request_state_indices = torch.tensor([0, 1], dtype=torch.int32)
    worker.invalidate_blocks([2], torch.tensor([0, 1], dtype=torch.int32))
    assert c2_handle.runtime.invalidate_sorted_slots.call_args.args[0].tolist() == list(range(128, 192))
    assert c1_handle.runtime.invalidate_sorted_slots.call_args.args[0].tolist() == list(range(256, 384))


def test_mla_indexer_state_content_size_bytes_prevents_scale_overlap():
    specs = {
        f"model.layers.{layer}.self_attn.indexer.k_cache": _mla_spec(head_size=64, scale_dim=4, scale_dtype=torch.uint8)
        for layer in (2, 8, 14)
    }
    first = next(iter(specs.values()))
    assert (first.state_content_size_bytes, first.page_size_bytes) == (68, 64 * 68)

    num_blocks, block_stride = 2, 163840
    layer_stride = compute_layout_strides(
        first,
        num_blocks=num_blocks,
        num_layers=len(specs),
        layout=KVCacheLayout.BLHNC,
        fixed_strides=(None, block_stride, None, None, None),
    )[0]
    assert layer_stride == 64 * 68

    backing = torch.zeros(num_blocks * block_stride, dtype=torch.uint8)
    kv_caches = {
        name: torch.as_strided(
            backing,
            (num_blocks, 1, 64, 68),
            (block_stride, layer_stride, 68, 1),
            storage_offset=61440 + idx * layer_stride,
        )
        for idx, name in enumerate(specs)
    }
    prepare_cache_views(
        _kv_config(list(specs), UniformTypeKVCacheSpecs.from_specs(specs), num_blocks=num_blocks), kv_caches
    )
    for idx, name in enumerate(specs, start=1):
        key, scale = kv_caches[name]
        key.fill_(idx * 10)
        scale.fill_(idx * 10 + 1)
    for idx, name in enumerate(specs, start=1):
        key, scale = kv_caches[name]
        assert torch.all(key == idx * 10) and torch.all(scale == idx * 10 + 1)


def test_cache_groups_rejects_partly_missing_source_list():
    config = _vllm_config_with_sources([2, 20])
    config.model_config = SimpleNamespace(hf_config=SimpleNamespace(index_topk=512))
    specs = {"model.layers.20.self_attn.long_kv_cache": _mla_spec(tokens_per_state=1)}
    with pytest.raises(ValueError, match=r"absent from this model: \[2\]"):
        cache_groups(config, specs)


def test_native_specs_preserve_managers_for_derived_pages(monkeypatch):
    from vllm.v1.hisparse import layout

    if not hasattr(layout, "get_hisparse_page_layer_configs"):
        pytest.skip("Native HiSparse layer configs are not present on the release Core")
    config = _vllm_config_with_sources()
    config.model_config = SimpleNamespace(hf_config=SimpleNamespace(index_topk=512))
    selected = "model.layers.20.self_attn.long_kv_cache"
    other = "model.layers.2.self_attn.long_kv_cache"
    indexer = "model.layers.20.self_attn.indexer.k_cache"
    specs = {
        selected: _mla_spec(tokens_per_state=1),
        other: _mla_spec(cache_role=SparseCacheRole.SPARSE),
        indexer: _mla_spec(cache_role=SparseCacheRole.INDEXER),
    }

    @dataclass
    class LayerConfig:
        spec: object

    resident = LayerConfig(object())
    hot = LayerConfig(object())

    def derive(config, selected_configs):
        assert set(selected_configs) == {selected, indexer}
        assert selected_configs[selected].spec.cache_role is SparseCacheRole.SPARSE
        return {"resident": resident, "hot": hot}

    monkeypatch.setattr(layout, "get_hisparse_page_layer_configs", derive)
    layouts, configs = resolve_native_specs(config, specs, {name: LayerConfig(spec) for name, spec in specs.items()})
    assert layouts.keys() == configs.keys()
    assert configs["resident"] is resident
    assert configs["hot"] is hot
    assert layouts[other].cache_role is None


@pytest.mark.parametrize("restore", [False, True])
def test_mixed_source_page_dma_descriptors(restore):
    c1 = torch.empty((5, 128, 8), dtype=torch.uint8)
    c2 = torch.empty((5, 64, 8), dtype=torch.uint8)
    host1 = torch.empty((128 * 6, 8), dtype=torch.uint8)
    host2 = torch.empty((64 * 6, 8), dtype=torch.uint8)
    descriptors = SimpleNamespace(
        src_np=np.empty(2, dtype=np.uint64),
        dst_np=np.empty(2, dtype=np.uint64),
        sizes_np=np.empty(2, dtype=np.uint64),
    )
    worker = SimpleNamespace(
        kernel_block_size=128,
        cache_handles=tuple(
            SimpleNamespace(
                runtime=SimpleNamespace(
                    **({"resident_source_index": i} if vllm_version_is("0.35.0") else {"device_group_index": i}),
                    _ascend_storage_block_size=rows,
                ),
            )
            for i, rows in enumerate((128, 64))
        ),
        **({"resident_caches": (c1, c2)} if vllm_version_is("0.35.0") else {"device_caches": (c1, c2)}),
        host_caches=(host1, host2),
        _acquire_dma_descriptors=MagicMock(return_value=descriptors),
    )
    transfers = [
        SimpleNamespace(
            host_block_id=2,
            **({"resident_block_ids": (3, 4)} if vllm_version_is("0.35.0") else {"device_block_ids": (3, 4)}),
        )
    ]
    actual, count = AscendHiSparseConnectorWorker._build_page_dma_descriptors(worker, transfers, restore=restore)
    host_ptrs = [host1[256].data_ptr(), host2[128].data_ptr()]
    resident_ptrs = [c1[3].data_ptr(), c2[4].data_ptr()]
    assert count == 2
    expected_src, expected_dst = (host_ptrs, resident_ptrs) if restore else (resident_ptrs, host_ptrs)
    assert actual.src_np.tolist() == expected_src
    assert actual.dst_np.tolist() == expected_dst
    assert actual.sizes_np.tolist() == [128 * 8, 64 * 8]


@pytest.mark.parametrize("legacy_v41", [False, True])
def test_runtime_hooks_require_a_legacy_v41_handle(legacy_v41):
    handle = SimpleNamespace(runtime=SimpleNamespace(_ascend_v41_legacy_runtime=legacy_v41))
    worker = SimpleNamespace(is_host_writer=False, cache_handles=[handle])
    with (
        patch("vllm_ascend.hisparse.recycled_invalidate.RecycledGroupInvalidator.bind"),
        patch("vllm_ascend.hisparse.backend._install_ascend_hisparse_runtime_hooks") as install,
    ):
        initialize_worker_dma(worker)
    assert install.call_count == int(legacy_v41)
