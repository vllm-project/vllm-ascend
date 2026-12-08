# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp import qsa


@pytest.mark.parametrize("fused", [False, True])
def test_step_lengths_optional_kernel_preserves_persistent_buffers(monkeypatch, fused):
    from vllm_ascend.ops.triton.qwen4_exp import prepare_qsa_visible_lengths_triton as ops

    calls = []

    def prepare(lengths, starts, compressed, residual, cumulative, requests, rows, ratio):
        calls.append("fused")
        compressed[:requests].copy_(lengths // ratio)
        residual[:requests].copy_(lengths % ratio)
        cumulative[: requests + 1].copy_(starts.clamp(max=rows))

    if fused:
        monkeypatch.setattr(ops, "prepare_qsa_lengths", prepare, raising=False)
    else:
        monkeypatch.delattr(ops, "prepare_qsa_lengths", raising=False)
    layer = SimpleNamespace(
        indexer=SimpleNamespace(
            compressed_key_cache=SimpleNamespace(prefix="compressed"),
            index_n_heads=2,
            index_head_dim=128,
            compress_ratio=4,
        )
    )
    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={"main": layer}),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=4),
        )
    )
    compressed = SimpleNamespace(
        seq_lens=torch.tensor([0, 5, 11], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 3, 8], dtype=torch.int32),
    )
    metadata = {"main": SimpleNamespace(), "compressed": compressed}
    method = qsa.AscendQSAMetadataBuilder.prepare_step_metadata
    method(builder, metadata, ["main"], 5, set())
    pointer = compressed.qsa_compressed_lengths.data_ptr()
    torch.testing.assert_close(compressed.qsa_compressed_lengths[:3], torch.tensor([0, 1, 2], dtype=torch.int32))
    torch.testing.assert_close(compressed.qsa_residual_lengths[:3], torch.tensor([0, 1, 3], dtype=torch.int32))
    torch.testing.assert_close(compressed.qsa_cu_seqlens_q[:4], torch.tensor([0, 1, 3, 5], dtype=torch.int32))
    method(builder, metadata, ["main"], 5, set())
    assert compressed.qsa_compressed_lengths.data_ptr() == pointer
    assert calls == (["fused", "fused"] if fused else [])


def test_qsa_dispatch_only_clears_graph_padding(monkeypatch):
    seen = []

    def gbsa(*args, **kwargs):
        output = args[8]
        seen.append(output.clone())
        output.fill_(7)
        return output

    monkeypatch.setattr(qsa, "qsa_gbsa_attention", gbsa)
    impl = object.__new__(qsa.AscendQSAImpl)
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(4, 8, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=4, compress_ratio=1),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        qsa_request_plan=None,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
    )
    output = torch.full((4, 1, 2), 3.0)

    result = impl._dispatch_qsa(
        layer,
        torch.zeros(4, 1, 2),
        (torch.zeros(1), torch.zeros(1)),
        metadata,
        output,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([2], dtype=torch.int32),
    )

    torch.testing.assert_close(seen[0], torch.full_like(seen[0], 3.0))
    torch.testing.assert_close(result[:2], torch.full_like(result[:2], 7.0))
    torch.testing.assert_close(result[2:], torch.zeros_like(result[2:]))


def test_qsa_restores_before_updates_and_opens_prefetch_after_updates(monkeypatch):
    order = []
    main = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.arange(2))
    raw = SimpleNamespace(num_actual_tokens=2, token_to_req=None, logical_positions=None, seq_lens=None)
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"main": main, "raw": raw}))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda name: order.append("load"))
    saved = []

    def save_cache(layer_name, cache):
        saved.append((layer_name, cache))
        order.append("save")

    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", save_cache)

    @contextmanager
    def window():
        order.append("gate_open")
        yield
        order.append("gate_close")

    monkeypatch.setattr(qsa, "attention_transfer_window", window)

    class Indexer:
        raw_key_cache = SimpleNamespace(prefix="raw")
        output_width = 4
        skip_topk = False

        def __call__(self, *args, **kwargs):
            order.append("indexer_update")
            selected = torch.zeros(2, self.output_width, dtype=torch.int32)
            return selected, None

    owner = SimpleNamespace(
        _can_fuse_main_kv_store=lambda *args: False,
        layer_name="main",
        kv_cache=(torch.zeros(1), torch.zeros(1)),
        indexer=Indexer(),
        topk_indices_buffer=torch.zeros(2, 4, dtype=torch.int32),
        impl=SimpleNamespace(
            do_kv_cache_update=lambda *args: order.append("main_kv_update"),
            forward_qsa=lambda *args, **kwargs: order.append("attention"),
            forward=lambda *args, **kwargs: order.append("attention"),
        ),
    )
    value = torch.zeros(2, 4)
    qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, value, torch.arange(2), value, value, value, value)
    assert order == ["load", "indexer_update", "main_kv_update", "gate_open", "attention", "gate_close", "save"]
    assert saved[0][0] == "main"
    assert isinstance(saved[0][1], list)
    assert all(actual is expected for actual, expected in zip(saved[0][1], owner.kv_cache, strict=True))


def test_unsupported_compression_ratio_preserves_normalize_and_store_order(monkeypatch):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 8
    layer._fused_norm_rope_eligible = lambda *args: True
    layer._fused_compression_eligible = lambda *args: False
    raw_cache = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16)
    compressed_cache = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    layer.raw_key_cache = SimpleNamespace(key_cache=raw_cache, rope_position_cache=None)
    layer.compressed_key_cache = SimpleNamespace(kv_cache=compressed_cache)
    layer.k_layernorm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: torch.zeros(129, 64, dtype=torch.bfloat16))
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=torch.arange(4),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4]),
        slot_mapping=torch.tensor([-1, -1, -1, 0]),
    )
    seen = []

    def compress(*args, **kwargs):
        assert args[8] == 8
        assert not kwargs
        seen.append("compress")
        return torch.zeros(1, 1, 128), torch.zeros(1, 1, 3)

    monkeypatch.setattr(qsa, "_compress_qsa_groups", compress)
    monkeypatch.setattr(
        qsa,
        "_store_qsa_cache_rows",
        lambda cache, *args: seen.append("compressed-store" if cache is compressed_cache else "raw-store"),
    )

    def normalize(pooled, positions):
        seen.append("normalize")
        return pooled

    layer.normalize_compressed_keys = normalize
    layer._update_and_compress(torch.zeros(4, 1, 128, dtype=torch.bfloat16), torch.arange(4), metadata, metadata)
    assert seen == ["compress", "normalize", "compressed-store", "raw-store"]


def test_qsa_empty_batch_clears_all_output():
    impl = object.__new__(qsa.AscendQSAImpl)
    output = torch.full((4, 1, 2), float("nan"))
    metadata = SimpleNamespace(num_actual_tokens=0, qsa_request_plan=None)
    result = impl._dispatch_qsa(None, None, None, metadata, output, None, None, None)
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


def test_qsa_unknown_plan_retains_zero_for_unwritten_rows(monkeypatch):
    def dispatch(*args):
        output = args[8]
        output[0].fill_(7)
        return output

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", dispatch)
    impl = object.__new__(qsa.AscendQSAImpl)
    output = torch.full((4, 1, 2), float("nan"))
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(4, 8, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=4, compress_ratio=1),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=2, qsa_request_plan=SimpleNamespace(), block_table=torch.zeros(1, 1, dtype=torch.int32)
    )
    result = impl._dispatch_qsa(
        layer,
        torch.zeros_like(output),
        (torch.zeros(1), torch.zeros(1)),
        metadata,
        output,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([2], dtype=torch.int32),
    )
    torch.testing.assert_close(result[0], torch.full_like(result[0], 7), rtol=0, atol=0)
    torch.testing.assert_close(result[1:], torch.zeros_like(result[1:]), rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_main_store_flattens_dense_local_heads_without_copy(monkeypatch, heads):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    payload = torch.zeros(5, 2, heads, 8, dtype=torch.bfloat16)
    key, value = payload[:, 0], payload[:, 1]
    cache = torch.zeros(2, 8, 1, heads * 8, dtype=torch.bfloat16)
    slots = torch.arange(5, dtype=torch.int32)
    eligible = qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store
    assert eligible(key, value, cache, cache, slots, 5, None, False)
    assert key.flatten(1).untyped_storage().data_ptr() == key.untyped_storage().data_ptr()
    assert not eligible(key, value, cache, cache, slots, 5, None, True)
    if heads > 1:
        assert not eligible(key, value, cache[..., :8], cache[..., :8], slots, 5, None, False)


def test_main_store_rejects_non_dense_head_storage(monkeypatch):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    key = torch.zeros(5, 2, 16, dtype=torch.bfloat16)[..., ::2]
    cache = torch.zeros(2, 8, 1, 16, dtype=torch.bfloat16)
    assert not qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store(
        key, key, cache, cache, torch.arange(5, dtype=torch.int32), 5, None, False
    )


@pytest.mark.parametrize("position_dims", [1, 2])
def test_canonical_text_positions_keep_compressed_cache_fused(monkeypatch, position_dims):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 4
    layer._fused_norm_rope_eligible = lambda *args: True
    raw = torch.zeros(2, 8, 1, 128, dtype=torch.bfloat16)
    rope = torch.zeros(2, 8, 1, 3, dtype=torch.int64)
    layer.raw_key_cache = SimpleNamespace(key_cache=raw, rope_position_cache=rope)
    compressed = torch.zeros(2, 8, 1, 128, dtype=torch.bfloat16)
    layer.compressed_key_cache = SimpleNamespace(kv_cache=compressed)
    layer.k_layernorm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: torch.zeros(32, 64))
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=torch.arange(4),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4]),
        slot_mapping=torch.tensor([-1, -1, -1, 0]),
    )
    calls = []

    def fused(*args, **kwargs):
        assert args[12] is compressed
        calls.append("compress")
        return True

    monkeypatch.setattr(qsa, "try_qsa_compress_groups_norm_rope_store", fused)
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: False)
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", lambda *args: calls.append("store"))
    layer.normalize_compressed_keys = lambda *args: pytest.fail("Supported text compression decomposed")
    positions = torch.arange(4)
    if position_dims == 2:
        positions = positions.repeat(3, 1)
    layer._update_and_compress(torch.zeros(4, 1, 128, dtype=torch.bfloat16), positions, metadata, metadata)
    assert calls == ["compress", "store", "store"]


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_joint_store_view_preserves_descriptor_storage_and_strides(monkeypatch, heads):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    # Multiple owners share each descriptor block; keep the noncompact block
    # stride and nonzero value-cache offset when flattening the head dimension.
    storage = torch.zeros(3, 2, 8, heads, 16, dtype=torch.bfloat16)
    key_cache, value_cache = storage[:, 0], storage[:, 1]
    key_view = qsa._qsa_cache_store_view(key_cache)
    value_view = qsa._qsa_cache_store_view(value_cache)
    for original, view in [(key_cache, key_view), (value_cache, value_view)]:
        assert view.shape == (3, 8, 1, heads * 16)
        assert view.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
        assert view.storage_offset() == original.storage_offset()
        assert view.stride(0) == original.stride(0)
        assert view.stride(1) == original.stride(1)
    rows = torch.zeros(4, heads, 16, dtype=torch.bfloat16)
    slots = torch.arange(4, dtype=torch.int64)
    assert qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store(
        rows, rows, key_view, value_view, slots, 4, None, False
    )


def test_joint_store_view_leaves_non_dense_heads_on_fallback():
    cache = torch.zeros(3, 2, 8, 16).transpose(1, 2)
    assert cache.shape == (3, 8, 2, 16)
    assert qsa._qsa_cache_store_view(cache) is cache
