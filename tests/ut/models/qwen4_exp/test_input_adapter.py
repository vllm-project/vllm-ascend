# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, TypedDict

import pytest
import torch

from vllm_ascend.models.qwen4_exp import input_adapter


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
    return input_adapter.Qwen4ExpPreparedInputAdapter, calls


class AscendQwen4ExpQSAAttention:
    def __init__(self):
        self.layer_name = "model.layers.0.self_attn"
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
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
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


def test_rotary_wrapper_uses_prepared_cos_sin_pair_without_contiguous_copy(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    delegate = _RotaryDelegate()
    wrapper = input_adapter._Qwen4ExpPreparedRotaryEmbedding(delegate)
    cos = torch.zeros((3, 5, 4))[..., ::2]
    sin = torch.ones((3, 5, 4))[..., ::2]
    assert not cos.is_contiguous()
    wrapper.set_prepared_cos_sin(torch.zeros((3, 5, 4)))
    wrapper.set_prepared_cos_sin_pair(cos, sin)
    captured = {}

    def fake_mrope(query, key, cos_arg, sin_arg, *args):
        captured["cos"] = cos_arg
        captured["sin"] = sin_arg
        captured["args"] = args
        return query + 1, key + 2

    monkeypatch.setattr(mrope_module, "triton_mrope", fake_mrope)
    positions = torch.zeros((3, 5), dtype=torch.int64)
    query = torch.zeros((5, 4))
    key = torch.zeros((5, 4))

    query_out, key_out = wrapper._forward_prepared(positions, query, key)

    assert captured["cos"] is cos
    assert captured["sin"] is sin
    assert captured["args"] == (
        delegate.mrope_section,
        delegate.head_size,
        delegate.rotary_dim,
        delegate.mrope_interleaved,
        delegate.is_neox_style,
    )
    torch.testing.assert_close(query_out, query + 1)
    torch.testing.assert_close(key_out, key + 2)


def test_rotary_wrapper_falls_back_to_contiguous_chunk_without_pair(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    delegate = _RotaryDelegate()
    wrapper = input_adapter._Qwen4ExpPreparedRotaryEmbedding(delegate)
    packed = torch.arange(3 * 5 * 4, dtype=torch.float32).reshape(3, 5, 4)
    wrapper.set_prepared_cos_sin_pair(torch.zeros((3, 5, 2)), torch.zeros((3, 5, 2)))
    wrapper.set_prepared_cos_sin(packed)
    assert wrapper._prepared_cos is None and wrapper._prepared_sin is None
    captured = {}

    def fake_mrope(query, key, cos_arg, sin_arg, *args):
        captured["cos"] = cos_arg
        captured["sin"] = sin_arg
        return query, key

    monkeypatch.setattr(mrope_module, "triton_mrope", fake_mrope)
    positions = torch.zeros((3, 5), dtype=torch.int64)
    query = torch.zeros((5, 4))
    key = torch.zeros((5, 4))

    wrapper._forward_prepared(positions, query, key)

    assert captured["cos"].is_contiguous() and captured["sin"].is_contiguous()
    torch.testing.assert_close(captured["cos"], packed[..., :2])
    torch.testing.assert_close(captured["sin"], packed[..., 2:])


def test_rotary_wrapper_1d_prepared_pair_reaches_rope_triton(monkeypatch):
    import vllm_ascend.ops.triton.rope as rope_module

    delegate = _RotaryDelegate()
    wrapper = input_adapter._Qwen4ExpPreparedRotaryEmbedding(delegate)
    cos = torch.zeros((5, 2))
    sin = torch.ones((5, 2))
    wrapper.set_prepared_cos_sin(torch.zeros((5, 4)))
    wrapper.set_prepared_cos_sin_pair(cos, sin)
    captured: dict[str, Any] = {}

    def fake_rope(query, key, *, cos, sin, rope_dim, is_neox_style):
        captured.update(cos=cos, sin=sin, rope_dim=rope_dim, is_neox_style=is_neox_style)
        return query, key

    monkeypatch.setattr(rope_module, "rope_forward_triton", fake_rope)
    positions = torch.arange(5)
    query = torch.zeros((5, 4))
    key = torch.zeros((5, 4))

    query_out, key_out = wrapper._forward_prepared(positions, query, key)

    assert captured["cos"] is cos
    assert captured["sin"] is sin
    assert captured["rope_dim"] == delegate.rotary_dim
    assert captured["is_neox_style"] == delegate.is_neox_style
    assert query_out.shape == query.shape
    assert key_out.shape == key.shape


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


def _load_model_state_method(base_cls, method_name: str):
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/model_state.py"
    module = ast.parse(source.read_text())
    state = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AscendQwen4ExpModelState"
    )
    method = next(node for node in state.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    wrapper = ast.parse("class _TestState(_Base):\n    pass\n").body[0]
    assert isinstance(wrapper, ast.ClassDef)
    wrapper.body = [method]
    namespace = {"_Base": base_cls, "Any": object}
    compiled = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(compiled, str(source), "exec"), namespace)
    return namespace["_TestState"]


def _load_model_state_prepare_inputs(base_cls):
    return _load_model_state_method(base_cls, "prepare_inputs")


class _PreparedPositionRecorder:
    def __init__(self):
        self.call = None
        self.kwargs = None

    def prepare_positions(self, positions, num_tokens, **kwargs):
        self.call = (positions, num_tokens)
        self.kwargs = kwargs


def test_model_state_prepares_forward_mrope_positions():
    model_positions = torch.arange(12).reshape(3, 4)

    class _Base:
        def prepare_inputs(self, input_batch, req_states):
            del input_batch, req_states
            return {"positions": model_positions}

    state = _load_model_state_prepare_inputs(_Base)()
    state.qsa_prepared_input_adapter = _PreparedPositionRecorder()
    raw_positions = torch.arange(4)
    input_batch = SimpleNamespace(positions=raw_positions, num_tokens_after_padding=2)

    result = state.prepare_inputs(input_batch, object())

    assert result["positions"] is model_positions
    assert state.qsa_prepared_input_adapter.call == (
        model_positions,
        2,
    )
    assert state.qsa_prepared_input_adapter.kwargs == {}


def test_model_state_falls_back_to_scheduler_positions():
    class _Base:
        def prepare_inputs(self, input_batch, req_states):
            del input_batch, req_states
            return {}

    state = _load_model_state_prepare_inputs(_Base)()
    state.qsa_prepared_input_adapter = _PreparedPositionRecorder()
    raw_positions = torch.arange(4)
    input_batch = SimpleNamespace(positions=raw_positions, num_tokens_after_padding=2)

    state.prepare_inputs(input_batch, object())

    assert state.qsa_prepared_input_adapter.call == (
        raw_positions,
        2,
    )
    assert state.qsa_prepared_input_adapter.kwargs == {}


def test_model_state_prepares_dummy_positions_as_capture_shapes():
    model_positions = torch.arange(12).reshape(3, 4)

    class _Base:
        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            del num_reqs, num_tokens
            return {"positions": model_positions}

    state = _load_model_state_method(_Base, "prepare_dummy_inputs")()
    state._remote_ple_layers = []
    state.qsa_prepared_input_adapter = _PreparedPositionRecorder()

    result = state.prepare_dummy_inputs(2, 4)

    assert result["positions"] is model_positions
    assert state.qsa_prepared_input_adapter.call == (model_positions, 4)
    assert state.qsa_prepared_input_adapter.kwargs == {"for_capture": True}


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


class _NpuDevice:
    type = "npu"

    def __eq__(self, other: object) -> bool:
        return getattr(other, "type", None) == "npu"

    def __hash__(self) -> int:
        return hash("npu")


_NPU_DEVICE = _NpuDevice()


class _NpuTensor(torch.Tensor):
    @property
    def device(self) -> Any:
        return _NPU_DEVICE


def _as_npu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_subclass(_NpuTensor)


def _npu_qsa_layer(cache: torch.Tensor, *, use_wrapper: bool = False) -> AscendQwen4ExpQSAAttention:
    layer = AscendQwen4ExpQSAAttention()
    if use_wrapper:
        rotary = _RotaryDelegate()
        rotary.cos_sin_cache = cache
        layer.rotary_emb = rotary
    else:
        layer.rotary_emb = SimpleNamespace(cos_sin_cache=cache)
    layer.q_norm = SimpleNamespace(weight=_as_npu(torch.empty(1, dtype=torch.float32)))
    return layer


def test_prepare_positions_uses_fused_rope_cache_gather():
    cache = _as_npu(torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8))
    layer = _npu_qsa_layer(cache, use_wrapper=True)
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
    assert isinstance(layer.rotary_emb, input_adapter._Qwen4ExpPreparedRotaryEmbedding)
    positions = _as_npu(torch.tensor([3, -1, 100], dtype=torch.int64))
    buffer = _as_npu(torch.zeros((3, 8), dtype=torch.float32))
    cos_buffer = _as_npu(torch.zeros((3, 4), dtype=torch.float32))
    sin_buffer = _as_npu(torch.zeros((3, 4), dtype=torch.float32))
    key = (cache.data_ptr(), (3, 8), torch.float32, layer.q_norm.weight.device)
    adapter._rope_buffers[key] = buffer
    adapter._rope_pair_buffers[key] = (cos_buffer, sin_buffer)
    calls = []

    def fused(pos, cos_sin, out, cos_out, sin_out):
        calls.append((pos, cos_sin, out, cos_out, sin_out))
        out.copy_(_as_npu(torch.full((3, 8), 7.0)))
        cos_out.copy_(_as_npu(torch.full((3, 4), 1.0)))
        sin_out.copy_(_as_npu(torch.full((3, 4), 2.0)))
        return True

    adapter._prepare_rope_cache_npu = fused

    adapter.prepare_positions(positions, 3)

    assert len(calls) == 1
    pos, cache_arg, out, cos_out, sin_out = calls[0]
    assert pos.data_ptr() == positions.data_ptr()
    assert cache_arg is cache
    assert out is buffer
    assert cos_out is cos_buffer and sin_out is sin_buffer
    assert adapter._rope_pair_buffers[key] == (cos_out, sin_out)
    assert layer.rotary_emb._prepared_cos_sin is buffer
    assert layer.rotary_emb._prepared_cos is cos_out
    assert layer.rotary_emb._prepared_sin is sin_out
    torch.testing.assert_close(buffer.as_subclass(torch.Tensor), torch.full((3, 8), 7.0))
    torch.testing.assert_close(cos_out.as_subclass(torch.Tensor), torch.full((3, 4), 1.0))
    torch.testing.assert_close(sin_out.as_subclass(torch.Tensor), torch.full((3, 4), 2.0))


def test_prepare_positions_fused_cache_and_split_buffers_are_persistent_and_shared():
    cache = _as_npu(torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8))
    first = _npu_qsa_layer(cache, use_wrapper=True)
    second = _npu_qsa_layer(cache, use_wrapper=True)
    second.layer_name = "model.layers.1.self_attn"
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([first, second])
    assert first.rotary_emb is not second.rotary_emb
    key = (cache.data_ptr(), (2, 8), torch.float32, first.q_norm.weight.device)
    buffer = _as_npu(torch.zeros((2, 8), dtype=torch.float32))
    cos_buffer = _as_npu(torch.zeros((2, 4), dtype=torch.float32))
    sin_buffer = _as_npu(torch.zeros((2, 4), dtype=torch.float32))
    adapter._rope_buffers[key] = buffer
    adapter._rope_pair_buffers[key] = (cos_buffer, sin_buffer)
    calls = []

    def fused(pos, cos_sin, out, cos_out, sin_out):
        calls.append((out, cos_out, sin_out))
        value = float(int(pos[0]))
        out.fill_(value)
        cos_out.fill_(value + 1)
        sin_out.fill_(value + 2)
        return True

    adapter._prepare_rope_cache_npu = fused

    adapter.prepare_positions(_as_npu(torch.tensor([1, 2], dtype=torch.int64)), 2)
    assert len(calls) == 1
    assert calls[0] == (buffer, cos_buffer, sin_buffer)
    assert first.rotary_emb._prepared_cos_sin is buffer
    assert first.rotary_emb._prepared_cos is cos_buffer
    assert first.rotary_emb._prepared_sin is sin_buffer
    assert second.rotary_emb._prepared_cos_sin is buffer
    assert second.rotary_emb._prepared_cos is cos_buffer
    assert second.rotary_emb._prepared_sin is sin_buffer
    torch.testing.assert_close(buffer.as_subclass(torch.Tensor), torch.ones((2, 8)))

    adapter.prepare_positions(_as_npu(torch.tensor([4, 5], dtype=torch.int64)), 2)
    assert len(calls) == 2
    assert calls[1] == (buffer, cos_buffer, sin_buffer)
    assert first.rotary_emb._prepared_cos_sin is buffer
    assert second.rotary_emb._prepared_cos_sin is buffer
    torch.testing.assert_close(buffer.as_subclass(torch.Tensor), torch.full((2, 8), 4.0))
    torch.testing.assert_close(cos_buffer.as_subclass(torch.Tensor), torch.full((2, 4), 5.0))
    torch.testing.assert_close(sin_buffer.as_subclass(torch.Tensor), torch.full((2, 4), 6.0))


def test_prepare_positions_falls_back_when_fused_gather_rejects():
    cache_values = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
    cache = _as_npu(cache_values)
    layer = _npu_qsa_layer(cache, use_wrapper=True)
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
    positions_values = torch.tensor([3, -2, 100], dtype=torch.int64)
    positions = _as_npu(positions_values)
    buffer = _as_npu(torch.zeros((3, 8), dtype=torch.float32))
    cos_buffer = _as_npu(torch.zeros((3, 4), dtype=torch.float32))
    sin_buffer = _as_npu(torch.zeros((3, 4), dtype=torch.float32))
    key = (cache.data_ptr(), (3, 8), torch.float32, layer.q_norm.weight.device)
    adapter._rope_buffers[key] = buffer
    adapter._rope_pair_buffers[key] = (cos_buffer, sin_buffer)
    calls = []

    def reject(pos, cos_sin, out, cos_out, sin_out):
        calls.append((out, cos_out, sin_out))
        return False

    adapter._prepare_rope_cache_npu = reject

    adapter.prepare_positions(positions, 3)

    assert len(calls) == 1
    assert calls[0] == (buffer, cos_buffer, sin_buffer)
    expected = cache_values[positions_values.clamp(0, 63)]
    torch.testing.assert_close(buffer.as_subclass(torch.Tensor), expected)
    torch.testing.assert_close(cos_buffer.as_subclass(torch.Tensor), expected[:, :4])
    torch.testing.assert_close(sin_buffer.as_subclass(torch.Tensor), expected[:, 4:])
    assert layer.rotary_emb._prepared_cos_sin is buffer
    assert layer.rotary_emb._prepared_cos is cos_buffer
    assert layer.rotary_emb._prepared_sin is sin_buffer


def test_prepare_positions_skips_fused_gather_on_cpu():
    delegate = _RotaryDelegate()
    delegate.cos_sin_cache = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
    layer = AscendQwen4ExpQSAAttention()
    layer.rotary_emb = delegate
    layer.q_norm = SimpleNamespace(weight=torch.empty(1))
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
    calls = []

    def fused(*args):
        calls.append(args)
        return True

    adapter._prepare_rope_cache_npu = fused
    positions = torch.tensor([1, 2], dtype=torch.int64)

    adapter.prepare_positions(positions, 2)

    assert calls == []
    expected = delegate.cos_sin_cache[[1, 2]]
    wrapper = layer.rotary_emb
    assert isinstance(wrapper, input_adapter._Qwen4ExpPreparedRotaryEmbedding)
    torch.testing.assert_close(wrapper._prepared_cos_sin, expected)
    torch.testing.assert_close(wrapper._prepared_cos, expected[:, :4])
    torch.testing.assert_close(wrapper._prepared_sin, expected[:, 4:])
    assert adapter._rope_buffers == {}
    assert adapter._rope_pair_buffers == {}
    assert len(adapter._rope_workspaces) == 1


def test_prepare_positions_mrope_split_buffers_reach_wrapper_without_copy(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    delegate = _RotaryDelegate()
    cache = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    delegate.cos_sin_cache = cache
    layer = AscendQwen4ExpQSAAttention()
    layer.rotary_emb = delegate
    layer.q_norm = SimpleNamespace(weight=torch.empty(1))
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
    positions = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int64)

    adapter.prepare_positions(positions, 2)

    wrapper = layer.rotary_emb
    assert isinstance(wrapper, input_adapter._Qwen4ExpPreparedRotaryEmbedding)
    cos = wrapper._prepared_cos
    sin = wrapper._prepared_sin
    assert cos is not None and sin is not None
    assert cos.shape == sin.shape == (3, 2, 2)
    assert cos.is_contiguous() and sin.is_contiguous()
    expected = cache[positions]
    torch.testing.assert_close(cos, expected[..., :2])
    torch.testing.assert_close(sin, expected[..., 2:])
    captured = {}

    def fake_mrope(query, key, cos_arg, sin_arg, *args):
        captured["cos"] = cos_arg
        captured["sin"] = sin_arg
        return query, key

    monkeypatch.setattr(mrope_module, "triton_mrope", fake_mrope)
    query = torch.zeros((2, 4))
    key = torch.zeros((2, 4))

    wrapper._forward_prepared(positions, query, key)

    assert captured["cos"] is cos
    assert captured["sin"] is sin


def test_eager_positions_share_one_growable_workspace_without_per_shape_retention():
    delegate = _RotaryDelegate()
    cache = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
    delegate.cos_sin_cache = cache
    layer = AscendQwen4ExpQSAAttention()
    layer.rotary_emb = delegate
    layer.q_norm = SimpleNamespace(weight=torch.empty(1))
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
    workspace_key = (cache.data_ptr(), 8, torch.float32, layer.q_norm.weight.device)

    first_positions = torch.tensor([1, 2], dtype=torch.int64)
    adapter.prepare_positions(first_positions, 2)
    first_buffer = layer.rotary_emb._prepared_cos_sin
    assert first_buffer.shape == (2, 8)
    assert adapter._rope_buffers == {}
    assert adapter._rope_pair_buffers == {}
    workspace = adapter._rope_workspaces[workspace_key]
    first_capacity = workspace._capacity_rows

    # A smaller eager shape reuses the same workspace allocation.
    second_positions = torch.tensor([3], dtype=torch.int64)
    adapter.prepare_positions(second_positions, 1)
    second_buffer = layer.rotary_emb._prepared_cos_sin
    assert second_buffer.shape == (1, 8)
    assert second_buffer.data_ptr() == first_buffer.data_ptr()
    assert workspace._capacity_rows == first_capacity
    torch.testing.assert_close(second_buffer, cache[second_positions])
    torch.testing.assert_close(layer.rotary_emb._prepared_cos, cache[second_positions][:, :4])
    torch.testing.assert_close(layer.rotary_emb._prepared_sin, cache[second_positions][:, 4:])
    assert adapter._rope_buffers == {}

    # A larger eager shape grows the workspace in place.
    third_positions = torch.arange(3, 9, dtype=torch.int64).reshape(3, 2)
    adapter.prepare_positions(third_positions, 2)
    third_buffer = layer.rotary_emb._prepared_cos_sin
    assert third_buffer.shape == (3, 2, 8)
    assert workspace._capacity_rows >= 6
    torch.testing.assert_close(third_buffer, cache[third_positions])
    torch.testing.assert_close(layer.rotary_emb._prepared_cos, cache[third_positions][..., :4])
    torch.testing.assert_close(layer.rotary_emb._prepared_sin, cache[third_positions][..., 4:])

    # Many distinct prefill lengths keep one bounded workspace per cache.
    for length in range(1, 33):
        positions = (torch.arange(length) % 64).to(torch.int64)
        adapter.prepare_positions(positions, length)
        assert layer.rotary_emb._prepared_cos_sin.shape == (length, 8)
        torch.testing.assert_close(layer.rotary_emb._prepared_cos_sin, cache[positions])
    assert list(adapter._rope_workspaces) == [workspace_key]
    assert workspace._capacity_rows <= 2 * 32
    assert adapter._rope_buffers == {}
    assert adapter._rope_pair_buffers == {}


def test_captured_positions_keep_stable_buffers_while_eager_shapes_use_workspace():
    delegate = _RotaryDelegate()
    cache = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
    delegate.cos_sin_cache = cache
    layer = AscendQwen4ExpQSAAttention()
    layer.rotary_emb = delegate
    layer.q_norm = SimpleNamespace(weight=torch.empty(1))
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer])
    dtype = layer.q_norm.weight.dtype
    device = layer.q_norm.weight.device

    capture_positions = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    adapter.prepare_positions(capture_positions, 4, for_capture=True)
    key = (cache.data_ptr(), (4, 8), dtype, device)
    stable_buffer = adapter._rope_buffers[key]
    stable_cos, stable_sin = adapter._rope_pair_buffers[key]
    assert layer.rotary_emb._prepared_cos_sin is stable_buffer
    assert layer.rotary_emb._prepared_cos is stable_cos
    assert layer.rotary_emb._prepared_sin is stable_sin
    assert adapter._rope_workspaces == {}

    # A second captured geometry keeps its own fixed-address buffers.
    other_positions = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int64)
    adapter.prepare_positions(other_positions, 2, for_capture=True)
    other_key = (cache.data_ptr(), (3, 2, 8), dtype, device)
    other_buffer = adapter._rope_buffers[other_key]
    assert other_buffer.data_ptr() != stable_buffer.data_ptr()
    assert adapter._rope_buffers[key] is stable_buffer
    assert adapter._rope_pair_buffers[key] == (stable_cos, stable_sin)

    # Eager prefill shapes use the growable workspace and do not touch capture buffers.
    eager_positions = torch.arange(5, dtype=torch.int64)
    adapter.prepare_positions(eager_positions, 5)
    assert layer.rotary_emb._prepared_cos_sin.shape == (5, 8)
    assert layer.rotary_emb._prepared_cos_sin is not stable_buffer
    assert set(adapter._rope_buffers) == {key, other_key}
    assert len(adapter._rope_workspaces) == 1
    torch.testing.assert_close(stable_buffer, cache[capture_positions])

    # Replaying a captured shape refreshes the captured buffers in place.
    replay_positions = torch.tensor([9, 10, 11, 12], dtype=torch.int64)
    adapter.prepare_positions(replay_positions, 4)
    assert layer.rotary_emb._prepared_cos_sin is stable_buffer
    assert layer.rotary_emb._prepared_cos is stable_cos
    assert layer.rotary_emb._prepared_sin is stable_sin
    assert adapter._rope_buffers[key] is stable_buffer
    torch.testing.assert_close(stable_buffer, cache[replay_positions])
    torch.testing.assert_close(stable_cos, cache[replay_positions][:, :4])
    torch.testing.assert_close(stable_sin, cache[replay_positions][:, 4:])
