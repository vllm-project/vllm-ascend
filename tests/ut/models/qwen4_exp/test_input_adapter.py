# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from functools import partial
from types import ModuleType, SimpleNamespace
from typing import Any, TypedDict

import pytest
import torch

from vllm_ascend.models.qwen4_exp import input_adapter, model_state


class _MetadataCalls(TypedDict):
    li: int
    gbsa: list[str]


def _load_adapter(monkeypatch):
    calls: _MetadataCalls = {"li": 0, "gbsa": []}

    def lightning_metadata(*args, **kwargs):
        del args
        calls["li"] += 1
        return torch.tensor(
            [kwargs["batch_size"], int(kwargs["seqused_k"].sum()), int(kwargs["cu_seqlens_q"][-1])],
            dtype=torch.int32,
        )

    def gbsa_metadata(*args, **kwargs):
        calls["gbsa"].append(kwargs["layout_kv"])
        return torch.tensor(
            [args[0].shape[1], int(args[1].sum()), int(kwargs["seqused_kv"].sum())],
            dtype=torch.int32,
        )

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", ModuleType("cann_ops_transformer"))
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "lightning_indexer_metadata", lightning_metadata, raising=False)
    monkeypatch.setattr(input_adapter, "generic_block_sparse_attention_metadata", gbsa_metadata)
    return partial(input_adapter.Qwen4ExpPreparedInputAdapter, max_num_tokens=16), calls


class AscendQwen4ExpQSAAttention:
    def __init__(self):
        self.layer_name = "model.layers.0.self_attn"
        self.hisparse_cache = None
        # The adapter attaches this fixed-address buffer before model replay.
        # Keep the annotation uninitialized so the stub matches that lifecycle.
        self._qsa_prepared_cos_sin: torch.Tensor
        self.num_heads = 4
        self.num_kv_heads = 2
        self.head_dim = 256
        self.kv_cache_dtype = "auto"
        self.kv_cache = torch.empty(2, 1, 128, self.num_kv_heads, self.head_dim, device="meta").unbind()
        self.rotary_emb = SimpleNamespace(cos_sin_cache=torch.arange(64 * 8).reshape(64, 8).float())
        self.q_norm = SimpleNamespace(weight=torch.empty(1))
        self.indexer = SimpleNamespace(
            index_n_heads=4,
            index_head_dim=128,
            token_topk=2048,
            compress_ratio=4,
            raw_key_cache=SimpleNamespace(prefix="raw"),
            compressed_key_cache=SimpleNamespace(prefix="compressed"),
        )


class _RotaryDelegate(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cos_sin_cache = torch.zeros((16, 4))
        self.head_size = 4
        self.rotary_dim = 4
        self.is_neox_style = True
        self.mrope_interleaved = True
        self.mrope_section = [1, 1, 0]
        self.calls = 0

    def forward(self, positions, query, key=None, offsets=None):
        del positions, query, key, offsets
        self.calls += 1
        return "fallback-q", "fallback-k"


def test_qli_read64_refreshes_paired_pages_and_falls_back_for_strided_cache():
    layer = AscendQwen4ExpQSAAttention()
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer], max_num_tokens=4)
    cache = layer.indexer.compressed_key_cache
    cache.cache_config = SimpleNamespace(block_size=1792)
    keys = torch.empty(56, 32, 1, 64, dtype=torch.uint8)
    scales = torch.empty(56, 32, 1, 2, 2, dtype=torch.float8_e8m0fnu)
    cache.kv_cache = keys[:28], scales[:28]
    main = SimpleNamespace(qsa_qli_decode=True, max_query_len=4)
    compressed = SimpleNamespace(block_table=torch.arange(28, dtype=torch.int32).view(2, 14))

    paired = adapter._prepare_qli_read_table(layer, main, compressed, {})
    expected = torch.arange(14, dtype=torch.int32).view(2, 7)
    torch.testing.assert_close(paired, expected)
    compressed.block_table.copy_(compressed.block_table.flip(0))
    assert adapter._prepare_qli_read_table(layer, main, compressed, {}) is paired
    torch.testing.assert_close(paired, expected.flip(0))

    cache.kv_cache = keys[::2], scales[::2]
    assert adapter._prepare_qli_read_table(layer, main, compressed, {}) is None


def test_rotary_wrapper_consumes_prepared_rows_without_replacing_upstream_projection(monkeypatch):
    delegate = _RotaryDelegate()
    wrapper = input_adapter._Qwen4ExpPreparedRotaryEmbedding(delegate)
    positions = torch.arange(2)
    query = torch.zeros((2, 4))
    key = torch.zeros((2, 4))
    wrapper.set_prepared_cos_sin(torch.zeros((2, 4)))
    monkeypatch.setattr(wrapper, "_can_use_prepared", lambda *args: True)
    monkeypatch.setattr(wrapper, "_forward_prepared", lambda positions, query, key: (query + 1, key + 2))

    query_out, key_out = wrapper(positions, query, key)

    torch.testing.assert_close(query_out, query + 1)
    torch.testing.assert_close(key_out, key + 2)
    assert delegate.calls == 0


def test_rotary_wrapper_preserves_delegate_fallback(monkeypatch):
    delegate = _RotaryDelegate()
    wrapper = input_adapter._Qwen4ExpPreparedRotaryEmbedding(delegate)
    monkeypatch.setattr(wrapper, "_can_use_prepared", lambda *args: False)

    assert wrapper(
        torch.arange(2),
        torch.zeros((2, 4)),
        torch.zeros((2, 4)),
    ) == ("fallback-q", "fallback-k")
    assert delegate.calls == 1


@pytest.mark.parametrize("tokens", [1, 2, 7])
def test_mrope_slices_token_axis_and_keeps_fixed_address(tokens: int, monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    positions = torch.stack((torch.arange(9), torch.arange(9) + 1, torch.arange(9) + 2))

    adapter.prepare_positions(positions, tokens)
    first = layer._qsa_prepared_cos_sin
    first_ptr = first.data_ptr()
    assert first.shape == (3, tokens, 8)

    adapter.prepare_positions(positions + 3, tokens)
    assert layer._qsa_prepared_cos_sin.data_ptr() == first_ptr
    torch.testing.assert_close(layer._qsa_prepared_cos_sin, layer.rotary_emb.cos_sin_cache[(positions + 3)[:, :tokens]])


def test_one_dimensional_positions_keep_fixed_address(monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])

    adapter.prepare_positions(torch.arange(8), 4)
    pointer = layer._qsa_prepared_cos_sin.data_ptr()
    adapter.prepare_positions(torch.arange(8) + 1, 4)

    assert layer._qsa_prepared_cos_sin.shape == (4, 8)
    assert layer._qsa_prepared_cos_sin.data_ptr() == pointer


@pytest.mark.parametrize("axes", [1, 3])
def test_rope_reuses_contiguous_storage_across_token_counts(axes):
    first = AscendQwen4ExpQSAAttention()
    second = AscendQwen4ExpQSAAttention()
    second.rotary_emb = first.rotary_emb
    cache = first.rotary_emb.cos_sin_cache
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([first, second], max_num_tokens=16)
    positions = torch.arange(axes * 16, dtype=torch.int32).view(axes, 16).squeeze(0)
    positions[..., 0] = -10
    positions[..., -1] = cache.shape[0]
    pointers = set()
    for tokens in (2, 16, 1, 0, 9, 2):
        positions = positions + 1
        adapter.prepare_positions(positions, tokens)
        prepared = first._qsa_prepared_cos_sin
        assert second._qsa_prepared_cos_sin is prepared
        assert prepared.is_contiguous()
        torch.testing.assert_close(prepared, cache[positions[..., :tokens].clamp(0, cache.shape[0] - 1)])
        pointers.add(prepared.untyped_storage().data_ptr())

    assert len(pointers) == len(adapter._rope_buffers) == 1
    assert prepared.untyped_storage().nbytes() == axes * 16 * cache.shape[-1] * cache.element_size()
    for tokens in (-1, 16):
        with pytest.raises(ValueError, match="position length"):
            adapter.prepare_positions(positions[..., :15], tokens)
    assert first._qsa_prepared_cos_sin is prepared


def test_rope_rejects_mismatched_gather_shape_before_out_resize():
    layer = AscendQwen4ExpQSAAttention()
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer], max_num_tokens=4)
    adapter.prepare_positions(torch.arange(2), 2)
    storage = next(iter(adapter._rope_buffers.values()))
    # Simulate an undersized view. index_select(out=...) would resize it.
    storage.resize_(2, 8)
    with pytest.raises(RuntimeError, match="RoPE gather shape"):
        adapter.prepare_positions(torch.arange(4), 4)


def test_rope_buffers_are_separate_for_distinct_caches_dtypes_and_layouts():
    first, second, third = (AscendQwen4ExpQSAAttention() for _ in range(3))
    second.rotary_emb.cos_sin_cache.add_(1)
    third.rotary_emb = first.rotary_emb
    third.q_norm.weight = third.q_norm.weight.half()
    layers = [first, second, third]
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter(layers, max_num_tokens=8)
    for positions in (torch.arange(8), torch.arange(24).view(3, 8)):
        adapter.prepare_positions(positions, 8)
        for layer in layers:
            expected = layer.rotary_emb.cos_sin_cache[positions].to(layer.q_norm.weight.dtype)
            torch.testing.assert_close(layer._qsa_prepared_cos_sin, expected)
    assert len({storage.data_ptr() for storage in adapter._rope_buffers.values()}) == 6


def test_full_graph_metadata_uses_padded_geometry_and_fixed_address(monkeypatch):
    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])

    def make_metadata(lengths):
        seq_lens = torch.tensor(lengths, dtype=torch.int32)
        raw = SimpleNamespace(
            token_to_req=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
            logical_positions=torch.tensor([3, 4, 5, 6], dtype=torch.int32),
            seq_lens=seq_lens,
        )
        compressed = SimpleNamespace(
            token_to_req=raw.token_to_req,
            seq_lens=seq_lens,
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_actual_tokens=raw.token_to_req.shape[0],
            qsa_num_live_tokens=1,
        )
        main = SimpleNamespace(
            num_actual_tokens=1,
            block_table=torch.zeros((2, 8), dtype=torch.int32),
            qsa_request_plan=None,
        )
        return {layer.layer_name: main, "raw": raw, "compressed": compressed}, main, compressed

    metadata, main, compressed = make_metadata([4, 8])
    adapter.prepare_attention_metadata(metadata, full_graph=True)
    li_ptr = compressed.qsa_lightning_v2_metadata.data_ptr()
    gbsa_ptr = main.qsa_gbsa_metadata.data_ptr()
    first_li = compressed.qsa_lightning_v2_metadata.clone()
    first_gbsa = main.qsa_gbsa_metadata.clone()

    # MRV2 refreshes persistent metadata tensor values in place. Reusing the
    # same views must therefore keep the prepared schedule addresses stable.
    raw = metadata["raw"]
    raw.seq_lens.copy_(torch.tensor([12, 16], dtype=torch.int32))
    compressed.qsa_num_live_tokens = 2
    adapter.prepare_attention_metadata(metadata, full_graph=True)

    assert compressed.qsa_lightning_v2_metadata.data_ptr() == li_ptr
    assert main.qsa_gbsa_metadata.data_ptr() == gbsa_ptr
    assert not torch.equal(compressed.qsa_lightning_v2_metadata, first_li)
    assert not torch.equal(main.qsa_gbsa_metadata, first_gbsa)
    assert compressed.qsa_lightning_v2_metadata[0].item() == 2
    assert main.qsa_gbsa_metadata[0].item() == 4
    assert calls == {"li": 2, "gbsa": ["PA_BBND"] * 2}


def test_full_graph_negative_padding_request_uses_last_sequence(monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    seq_lens = torch.tensor([4, 20], dtype=torch.int32)
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, -1], dtype=torch.int32),
        logical_positions=torch.tensor([3, 15], dtype=torch.int32),
        seq_lens=seq_lens,
    )
    compressed = SimpleNamespace(
        token_to_req=raw.token_to_req,
        seq_lens=seq_lens,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_actual_tokens=raw.token_to_req.shape[0],
    )
    main = SimpleNamespace(
        num_actual_tokens=1,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        qsa_request_plan=None,
    )

    adapter.prepare_attention_metadata(
        {layer.layer_name: main, "raw": raw, "compressed": compressed},
        full_graph=True,
    )

    # Visible lengths are [4, 16], not [4, 4]. Counts are [1, 4] and
    # expanded over two KV heads, so the mocked metadata reports 10.
    torch.testing.assert_close(
        main.qsa_gbsa_metadata,
        torch.tensor([2, 10, 20], dtype=torch.int32),
    )


def test_compatible_layers_share_one_schedule_per_step(monkeypatch):
    adapter_cls, calls = _load_adapter(monkeypatch)
    first = AscendQwen4ExpQSAAttention()
    second = AscendQwen4ExpQSAAttention()
    second.layer_name = "model.layers.1.self_attn"
    second.indexer.raw_key_cache = SimpleNamespace(prefix="raw2")
    second.indexer.compressed_key_cache = SimpleNamespace(prefix="compressed2")
    # Real QSA layers share the same rotary cache; model it explicitly.
    second.rotary_emb = first.rotary_emb
    adapter = adapter_cls([first, second])

    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0], dtype=torch.int32),
        logical_positions=torch.tensor([7, 8], dtype=torch.int32),
        seq_lens=torch.tensor([9], dtype=torch.int32),
    )
    compressed = SimpleNamespace(
        token_to_req=raw.token_to_req,
        seq_lens=raw.seq_lens,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        num_actual_tokens=raw.token_to_req.shape[0],
    )
    main1 = SimpleNamespace(
        num_actual_tokens=2,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        qsa_request_plan=None,
    )
    main2 = SimpleNamespace(
        num_actual_tokens=2,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        qsa_request_plan=None,
    )
    metadata = {
        first.layer_name: main1,
        second.layer_name: main2,
        "raw": raw,
        "raw2": raw,
        "compressed": compressed,
        "compressed2": compressed,
    }

    adapter.prepare_attention_metadata(metadata, full_graph=False)
    adapter.prepare_positions(torch.arange(4), 2)

    assert calls == {"li": 1, "gbsa": ["PA_BBND"]}
    assert main1.qsa_gbsa_metadata.data_ptr() == main2.qsa_gbsa_metadata.data_ptr()
    assert first._qsa_prepared_cos_sin.data_ptr() == second._qsa_prepared_cos_sin.data_ptr()


def test_same_geometry_with_different_dynamic_tensors_does_not_share(monkeypatch):
    adapter_cls, calls = _load_adapter(monkeypatch)
    first = AscendQwen4ExpQSAAttention()
    second = AscendQwen4ExpQSAAttention()
    second.layer_name = "model.layers.1.self_attn"
    second.indexer.raw_key_cache = SimpleNamespace(prefix="raw2")
    second.indexer.compressed_key_cache = SimpleNamespace(prefix="compressed2")
    adapter = adapter_cls([first, second])

    def make_side_metadata():
        seq_lens = torch.tensor([9], dtype=torch.int32)
        raw = SimpleNamespace(
            token_to_req=torch.tensor([0, 0], dtype=torch.int32),
            logical_positions=torch.tensor([7, 8], dtype=torch.int32),
            seq_lens=seq_lens,
        )
        compressed = SimpleNamespace(
            token_to_req=raw.token_to_req,
            seq_lens=seq_lens,
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            num_actual_tokens=raw.token_to_req.shape[0],
        )
        return raw, compressed

    raw1, compressed1 = make_side_metadata()
    raw2, compressed2 = make_side_metadata()
    main1 = SimpleNamespace(
        num_actual_tokens=2,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        qsa_request_plan=None,
    )
    main2 = SimpleNamespace(
        num_actual_tokens=2,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        qsa_request_plan=None,
    )

    adapter.prepare_attention_metadata(
        {
            first.layer_name: main1,
            second.layer_name: main2,
            "raw": raw1,
            "raw2": raw2,
            "compressed": compressed1,
            "compressed2": compressed2,
        },
        full_graph=False,
    )

    assert calls == {"li": 2, "gbsa": ["PA_BBND"] * 2}
    assert compressed1.qsa_lightning_v2_metadata.data_ptr() != compressed2.qsa_lightning_v2_metadata.data_ptr()
    assert main1.qsa_gbsa_metadata.data_ptr() != main2.qsa_gbsa_metadata.data_ptr()


def test_persistent_metadata_shape_error_names_operator_kind(monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    adapter = adapter_cls([AscendQwen4ExpQSAAttention()])

    adapter._persistent_metadata(("gbsa", "signature"), torch.zeros(2, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="QSA gbsa metadata shape changed"):
        adapter._persistent_metadata(("gbsa", "signature"), torch.zeros(3, dtype=torch.int32))


@pytest.mark.parametrize("budget,capture,tp,capacity", [(7, None, 4, 8), (16, 4, 1, 16), (7, 9, 4, 12)])
def test_model_state_prepares_padded_positions_within_rope_capacity(monkeypatch, budget, capture, tp, capacity):
    def init_parent(state, *args):
        state.uses_ngram_embedding = False
        state.max_num_tokens = budget

    layer = AscendQwen4ExpQSAAttention()
    monkeypatch.setattr("vllm.config.get_layers_from_vllm_config", lambda *_: {layer.layer_name: layer})
    parent = model_state.Qwen4ExpModelState
    monkeypatch.setattr(parent, "__init__", init_parent)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=capture),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )
    state = model_state.AscendQwen4ExpModelState(config, torch.nn.Identity(), None, torch.device("cpu"))
    batch = SimpleNamespace(positions=torch.arange(capacity + 1), num_tokens_after_padding=capacity)
    model_inputs = {}
    cache = layer.rotary_emb.cos_sin_cache
    if capture is not None:
        dummy = torch.zeros(3, capture, dtype=torch.long)
        monkeypatch.setattr(parent, "prepare_dummy_inputs", lambda *_: {"positions": dummy})
        state.prepare_dummy_inputs(1, capture)
        captured = layer._qsa_prepared_cos_sin
        torch.testing.assert_close(captured, cache[dummy])
        model_inputs["positions"] = torch.arange(3 * (capacity + 1)).view(3, -1)

    monkeypatch.setattr(parent, "prepare_inputs", lambda *_: model_inputs)
    assert state.prepare_inputs(batch, None) is model_inputs
    positions = model_inputs.get("positions", batch.positions)
    prepared = layer._qsa_prepared_cos_sin
    torch.testing.assert_close(prepared, cache[positions[..., :capacity]])
    if capture is not None:
        assert prepared.data_ptr() == captured.data_ptr()

    batch.num_tokens_after_padding = capacity + 1
    with pytest.raises(ValueError, match="exceed the token capacity"):
        state.prepare_inputs(batch, None)


@pytest.mark.parametrize("full_graph", [False, True])
@pytest.mark.parametrize("rows", [4, 6])
def test_lightning_schedule_matches_trimmed_or_padded_query(monkeypatch, full_graph, rows):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2]),
        seq_lens=torch.tensor([33, 34, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
    )
    adapter.prepare_attention_metadata(
        {layer.layer_name: SimpleNamespace(qsa_request_plan=object()), "raw": object(), "compressed": metadata},
        full_graph=full_graph,
    )
    torch.testing.assert_close(
        metadata.qsa_lightning_v2_metadata,
        torch.tensor([3, 16, rows], dtype=torch.int32),
    )
    torch.testing.assert_close(metadata.query_start_loc, torch.tensor([0, 2, 4, 6], dtype=torch.int32))


@pytest.mark.parametrize("tail", range(4))
@pytest.mark.parametrize("dtype,topk,width", [("auto", 2048, 512), ("mxfp4", 2048, 512), ("mxfp4", 32, 8)])
def test_gbsa_prepared_metadata_keeps_complete_groups(monkeypatch, tail, dtype, topk, width):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    layer.kv_cache_dtype = dtype
    layer.indexer.token_topk = topk
    adapter = adapter_cls([layer])
    seen = []

    def metadata(indices, counts, *args, **kwargs):
        assert kwargs["residual_block_mode"] == 1
        seen.append((indices.shape, counts.clone()))
        return torch.zeros(3, dtype=torch.int32)

    monkeypatch.setattr(input_adapter, "generic_block_sparse_attention_metadata", metadata)
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0], dtype=torch.int32),
        logical_positions=torch.tensor([2047 + tail], dtype=torch.int32),
        seq_lens=torch.tensor([2048 + tail], dtype=torch.int32),
    )
    main = SimpleNamespace(num_actual_tokens=1, block_table=torch.zeros((1, 17), dtype=torch.int32))
    adapter._prepare_gbsa(layer, main, raw, full_graph=False, prepared_this_step={})
    assert seen[0][0] == (2, 1, width)
    assert seen[0][1].tolist() == [[width], [width]]


@pytest.mark.parametrize("mixed_cache", [False, True])
def test_graph_query_offsets_slice_oversized_buffer_and_include_mtp(monkeypatch, mixed_cache):
    adapter_cls, calls = _load_adapter(monkeypatch)
    target = AscendQwen4ExpQSAAttention()
    mtp = AscendQwen4ExpQSAAttention()
    mtp.layer_name = "mtp.layers.48.self_attn"
    mtp.rotary_emb = _RotaryDelegate()
    mtp.indexer.raw_key_cache = SimpleNamespace(prefix="mtp_raw")
    mtp.indexer.compressed_key_cache = SimpleNamespace(prefix="mtp_compressed")
    if mixed_cache:
        target.kv_cache_dtype = "mxfp8"
        target.num_kv_heads = 1
        target.kv_cache = torch.empty(2, 1, 128, 1, 256, device="meta", dtype=torch.float8_e4m3fn).unbind()
        mtp.kv_cache = tuple(t.transpose(1, 2) for t in mtp.kv_cache)
    adapter = adapter_cls([target, mtp])
    assert isinstance(mtp.rotary_emb, _RotaryDelegate)

    # AscendInputBuffers allocates max_num_reqs + 2 entries for query_start_loc.
    oversized_offsets = torch.tensor([0, 2, 4, 99, 99], dtype=torch.int32)
    seq_lens = torch.tensor([8, 12], dtype=torch.int32)
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        logical_positions=torch.tensor([6, 7, 10, 11], dtype=torch.int32),
        seq_lens=seq_lens,
    )
    compressed = SimpleNamespace(
        token_to_req=raw.token_to_req,
        seq_lens=seq_lens,
        query_start_loc=oversized_offsets,
        num_actual_tokens=4,
    )
    main = SimpleNamespace(
        num_actual_tokens=4,
        max_query_len=2,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        qsa_request_plan=None,
        qsa_graph_query_offsets=oversized_offsets,
    )
    mtp_main = SimpleNamespace(
        num_actual_tokens=4,
        max_query_len=2,
        block_table=main.block_table,
        qsa_request_plan=None,
        qsa_graph_query_offsets=oversized_offsets,
    )
    metadata = {
        target.layer_name: main,
        mtp.layer_name: mtp_main,
        "raw": raw,
        "compressed": compressed,
        "mtp_raw": raw,
        "mtp_compressed": compressed,
    }
    adapter.prepare_attention_metadata(metadata, full_graph=True)
    cu_q_ptr = main.qsa_request_cu_q.data_ptr()
    field = "qsa_mxfp8_gbsa_metadata" if mixed_cache else "qsa_gbsa_metadata"
    gbsa_ptr = getattr(main, field).data_ptr()
    mtp_ptr = mtp_main.qsa_gbsa_metadata.data_ptr()
    torch.testing.assert_close(main.qsa_request_cu_q, torch.tensor([0, 2, 4], dtype=torch.int64))
    assert mtp_main.qsa_request_cu_q.data_ptr() == cu_q_ptr
    assert (mtp_ptr != gbsa_ptr) == mixed_cache
    assert calls == {"li": 1, "gbsa": ["PA_BBND", "PA_BNBD"] if mixed_cache else ["PA_BBND"]}

    seq_lens.add_(1)
    adapter.prepare_attention_metadata(metadata, full_graph=True)
    assert main.qsa_request_cu_q.data_ptr() == cu_q_ptr
    assert getattr(main, field).data_ptr() == gbsa_ptr
    assert mtp_main.qsa_gbsa_metadata.data_ptr() == mtp_ptr
    torch.testing.assert_close(main.qsa_request_cu_q, torch.tensor([0, 2, 4], dtype=torch.int64))

    # Draft replay has one physical query per request, even when the last KV length is zero.
    raw.token_to_req = torch.tensor([0, -1], dtype=torch.int32)
    raw.logical_positions = torch.tensor([7, -1], dtype=torch.int32)
    seq_lens[1] = 0
    oversized_offsets[:3] = torch.tensor([0, 1, 1], dtype=torch.int32)
    for item in (main, mtp_main):
        item.num_actual_tokens = 2
        item.max_query_len = 1
    compressed.num_actual_tokens = 2
    compressed.token_to_req = raw.token_to_req
    adapter.prepare_attention_metadata(metadata, full_graph=True)
    assert main.qsa_request_cu_q.data_ptr() != cu_q_ptr
    torch.testing.assert_close(main.qsa_request_cu_q, torch.tensor([0, 1, 2], dtype=torch.int64))
    torch.testing.assert_close(seq_lens, torch.tensor([9, 0], dtype=torch.int32))


def test_prepare_gbsa_skips_empty_local_rank(monkeypatch):
    adapter_class, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    main = SimpleNamespace(num_actual_tokens=0, qsa_gbsa_metadata=torch.ones(1))
    raw = SimpleNamespace(token_to_req=torch.empty(0, dtype=torch.int32))

    adapter_class([layer])._prepare_gbsa(layer, main, raw, full_graph=False, prepared_this_step={})

    assert calls["gbsa"] == []
    assert main.qsa_gbsa_metadata is None
    assert main.qsa_mxfp8_gbsa_metadata is None
    assert main.qsa_mxfp4_gbsa_metadata is None
    assert main.qsa_c8_gbsa_metadata is None


def test_lightning_metadata_does_not_alias_between_cache_formats(monkeypatch):
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAIndexerFormat

    adapter_cls, calls = _load_adapter(monkeypatch)
    quant_meta = []

    def quant_metadata(*args, **kwargs):
        quant_meta.append(kwargs)
        return torch.tensor([2, 4, 6], dtype=torch.int32)

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "quant_lightning_indexer_metadata", quant_metadata, raising=False
    )
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    monkeypatch.setattr(input_adapter, "request_batched_decode_width", lambda metadata, rows: rows)
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([9]),
        query_start_loc=torch.tensor([0, 2]),
        num_actual_tokens=2,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    prepared: dict[tuple[object, ...], Any] = {}
    adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
    buffers = [metadata.qsa_lightning_v2_metadata]
    for fmt, field in (
        (QSAIndexerFormat.FP8_E4M3, "qsa_quant_lightning_v2_metadata"),
        (QSAIndexerFormat.MXFP4, "qsa_mxfp4_lightning_v2_metadata"),
        (QSAIndexerFormat.INT8_DYNAMIC, "qsa_c8_lightning_v2_metadata"),
    ):
        layer.indexer.qsa_indexer_format = fmt
        adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
        buffers.append(getattr(metadata, field))
        adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
        assert getattr(metadata, field) is buffers[-1]
    assert calls["li"] == 1
    assert [kwargs["quant_mode"] for kwargs in quant_meta] == [1, 5, 2]
    assert len({buffer.data_ptr() for buffer in buffers}) == len(buffers)


def test_shared_lightning_schedule_cache_hit_skips_derived_tensor_ops(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    metadata = SimpleNamespace(seq_lens=torch.tensor([9]), query_start_loc=torch.tensor([0, 2]), num_actual_tokens=2)
    prepared: dict[tuple[object, ...], torch.Tensor] = {}
    adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)

    class NoDerivedLengths(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert not any(name in str(func) for name in ("floor_divide", "remainder", "clamp"))
            return func(*args, **(kwargs or {}))

    with NoDerivedLengths():
        adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
    assert calls["li"] == 1


def test_tp_prefill_sharding_requires_explicit_opt_in(monkeypatch):
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches

    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    monkeypatch.setattr(input_adapter, "get_ascend_config", lambda: SimpleNamespace(qsa_prefill_query_sharding=False))
    monkeypatch.setattr(input_adapter, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(input_adapter, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=0))
    monkeypatch.setattr(input_adapter, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(input_adapter.envs, "VLLM_BATCH_INVARIANT", False)

    lengths = torch.tensor([4097], dtype=torch.int32)
    offsets = torch.tensor([0, 4097], dtype=torch.int32)
    table = torch.arange(64, dtype=torch.int32).view(1, -1)
    plan = build_qsa_request_plan(offsets, 4097, torch.tensor([True]))
    main = SimpleNamespace(qsa_request_plan=prepare_qsa_union_batches(plan, lengths, table, candidate_slots=512))
    metadata = SimpleNamespace(
        seq_lens=lengths,
        query_start_loc=offsets,
        num_actual_tokens=4097,
        block_table=table,
    )
    raw = SimpleNamespace(
        seq_lens=lengths,
        token_to_req=torch.zeros(4097, dtype=torch.int32),
        logical_positions=torch.arange(4097, dtype=torch.int32),
    )

    adapter.prepare_attention_metadata({layer.layer_name: main, "raw": raw, "compressed": metadata}, full_graph=False)

    assert getattr(metadata, "qsa_tp_indexer", None) is None
    assert calls["li"] == 1


@pytest.mark.parametrize("fallback", ["graph", "batch_invariant", "pcp"])
def test_tp_prefill_shares_shard_metadata_and_clears_stale_plan(monkeypatch, fallback):
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches

    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    next_layer = AscendQwen4ExpQSAAttention()
    next_layer.layer_name = "model.layers.1.self_attn"
    next_layer.indexer.compressed_key_cache.prefix = "next_compressed"
    adapter = adapter_cls([layer, next_layer])
    monkeypatch.setattr(input_adapter, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(input_adapter, "get_ascend_config", lambda: SimpleNamespace(qsa_prefill_query_sharding=True))
    monkeypatch.setattr(input_adapter, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=0))
    monkeypatch.setattr(input_adapter, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(input_adapter.envs, "VLLM_BATCH_INVARIANT", False)
    lengths = torch.tensor([8191], dtype=torch.int32)
    offsets = torch.tensor([0, 4097], dtype=torch.int32)
    table = torch.arange(64, dtype=torch.int32).view(1, -1)
    plan = build_qsa_request_plan(offsets, 4097, torch.tensor([True]))
    main = SimpleNamespace(qsa_request_plan=prepare_qsa_union_batches(plan, lengths, table, candidate_slots=512))
    compressed = SimpleNamespace(
        seq_lens=lengths,
        query_start_loc=offsets,
        num_actual_tokens=4097,
        block_table=table,
    )
    next_compressed = SimpleNamespace(**vars(compressed))
    metadata = {
        layer.layer_name: main,
        next_layer.layer_name: main,
        "raw": object(),
        "compressed": compressed,
        "next_compressed": next_compressed,
    }
    adapter.prepare_attention_metadata(metadata, full_graph=False)
    assert compressed.qsa_tp_indexer.rows.numel() == 1025
    assert compressed.qsa_tp_indexer is next_compressed.qsa_tp_indexer
    assert calls["li"] == 0
    # A later step can reuse the metadata objects without sharding.
    monkeypatch.setattr(input_adapter.envs, "VLLM_BATCH_INVARIANT", fallback == "batch_invariant")
    if fallback == "pcp":
        compressed.pcp_context = next_compressed.pcp_context = object()
    adapter.prepare_attention_metadata(metadata, full_graph=fallback == "graph")
    assert compressed.qsa_tp_indexer is None and next_compressed.qsa_tp_indexer is None
    assert calls["li"] == 1
    torch.testing.assert_close(compressed.qsa_lightning_v2_metadata, torch.tensor([1, 2047, 4097], dtype=torch.int32))


def test_tp_prefill_reuses_fallback_only_within_the_same_request_plan(monkeypatch):
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan, prepare_qsa_union_batches

    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    lengths = torch.tensor([4096, 1], dtype=torch.int32)
    offsets = torch.tensor([0, 4096, 4097], dtype=torch.int32)
    table = torch.arange(64, dtype=torch.int32).view(2, -1)
    meta = SimpleNamespace(seq_lens=lengths, query_start_loc=offsets, num_actual_tokens=4097, block_table=table)
    prepared: dict[tuple[object, ...], Any] = {}
    checks = []

    def profile():
        checks.append(True)
        return SimpleNamespace(supports=lambda _: True)

    monkeypatch.setattr(input_adapter, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(input_adapter, "get_ascend_config", lambda: SimpleNamespace(qsa_prefill_query_sharding=True))
    monkeypatch.setattr(input_adapter, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=0))
    monkeypatch.setattr(input_adapter, "get_current_hardware_profile", profile)
    monkeypatch.setattr(input_adapter.envs, "VLLM_BATCH_INVARIANT", False)

    def plan(phases):
        request_plan = build_qsa_request_plan(offsets, 4097, torch.tensor(phases))
        return prepare_qsa_union_batches(request_plan, lengths, table, candidate_slots=512)

    def prepare(request_plan):
        adapter._prepare_lightning(
            layer, meta, full_graph=False, request_plan=request_plan, prepared_this_step=prepared
        )

    mixed = plan([True, False])
    prepare(mixed)
    prepare(mixed)
    assert len(checks) == calls["li"] == 1
    assert meta.qsa_tp_indexer is None
    # The same backing tensors may also occur in a different plan.
    pure = plan([True, True])
    prepare(pure)
    assert meta.qsa_tp_indexer is not None
    original = meta.qsa_tp_indexer
    meta.block_table = table + 16
    prepare(pure)
    assert meta.qsa_tp_indexer is not original
    torch.testing.assert_close(meta.qsa_tp_indexer.kwargs["block_table"], original.kwargs["block_table"] + 16)
    assert calls["li"] == 1
