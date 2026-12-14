# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TypedDict

import pytest
import torch


class _MetadataCalls(TypedDict):
    li: int
    gbsa: list[str]


def _load_adapter(monkeypatch, *, load_wrapper: bool = False):
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAIndexerFormat, QSAKVCacheFormat, layer_kv_format
    from vllm_ascend.models.qwen4_exp.gbsa import resolve_qsa_kv_layout
    from vllm_ascend.ops.gbsa import GBSAQuantMode

    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/input_adapter.py"
    module = ast.parse(source.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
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
    namespace = {
        "torch": torch,
        "os": os,
        "Any": object,
        "QSAIndexerFormat": QSAIndexerFormat,
        "QSAKVCacheFormat": QSAKVCacheFormat,
        "layer_kv_format": layer_kv_format,
        "GBSAQuantMode": GBSAQuantMode,
        "GBSA_COMPRESS_RATIO": 4,
        "GBSA_PAGE_SIZE": 128,
        "resolve_qsa_kv_layout": resolve_qsa_kv_layout,
        "generic_block_sparse_attention_metadata": gbsa_metadata,
    }
    exec(compile(module, str(source), "exec"), namespace)
    if load_wrapper:
        return namespace["_Qwen4ExpPreparedRotaryEmbedding"], calls
    return namespace["Qwen4ExpPreparedInputAdapter"], calls


class AscendQwen4ExpQSAAttention:
    def __init__(self):
        self.layer_name = "model.layers.0.self_attn"
        # The adapter attaches this fixed-address buffer before model replay.
        # Keep the annotation uninitialized so the stub matches that lifecycle.
        self._qsa_prepared_cos_sin: torch.Tensor
        self.num_heads = 4
        self.num_kv_heads = 2
        self.head_dim = 256
        self.attn_output_gate = False
        self.kv_cache_dtype = "auto"
        self.kv_cache = torch.empty(2, 1, 128, self.num_kv_heads, self.head_dim, device="meta").unbind()
        self.rotary_emb = SimpleNamespace(cos_sin_cache=torch.arange(64 * 8).reshape(64, 8).float())
        self.q_norm = SimpleNamespace(weight=torch.empty(1))
        self.k_norm = SimpleNamespace(weight=torch.empty(1))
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
        self.mrope_section: list[int] | None = [1, 1, 0]
        self.calls = 0

    def forward(self, positions, query, key=None, offsets=None):
        del positions, query, key, offsets
        self.calls += 1
        return "fallback-q", "fallback-k"


def test_rotary_wrapper_consumes_prepared_rows_without_replacing_upstream_projection(monkeypatch):
    wrapper_cls, _ = _load_adapter(monkeypatch, load_wrapper=True)
    delegate = _RotaryDelegate()
    wrapper = wrapper_cls(delegate)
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
    wrapper_cls, _ = _load_adapter(monkeypatch, load_wrapper=True)
    delegate = _RotaryDelegate()
    wrapper = wrapper_cls(delegate)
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


def _load_model_state_prepare_inputs(base_cls):
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/model_state.py"
    module = ast.parse(source.read_text())
    state = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AscendQwen4ExpModelState"
    )
    method = next(node for node in state.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_inputs")
    wrapper = ast.parse("class _TestState(_Base):\n    pass\n").body[0]
    assert isinstance(wrapper, ast.ClassDef)
    wrapper.body = [method]
    namespace = {"_Base": base_cls, "Any": object}
    compiled = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(compiled, str(source), "exec"), namespace)
    return namespace["_TestState"]


class _PreparedPositionRecorder:
    def __init__(self):
        self.call = None

    def prepare_positions(self, positions, num_tokens):
        self.call = (positions, num_tokens)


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
def test_gbsa_prepared_metadata_keeps_512_explicit_groups(monkeypatch, tail):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls([layer])
    seen = []

    def metadata(indices, counts, *args, **kwargs):
        assert kwargs["residual_block_mode"] == 1
        seen.append((indices.shape, counts.clone()))
        return torch.zeros(3, dtype=torch.int32)

    adapter._prepare_gbsa.__globals__["generic_block_sparse_attention_metadata"] = metadata
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0], dtype=torch.int32),
        logical_positions=torch.tensor([2047 + tail], dtype=torch.int32),
        seq_lens=torch.tensor([2048 + tail], dtype=torch.int32),
    )
    main = SimpleNamespace(num_actual_tokens=1, block_table=torch.zeros((1, 17), dtype=torch.int32))
    adapter._prepare_gbsa(layer, main, raw, full_graph=False, prepared_this_step={})
    assert seen[0][0] == (2, 1, 512)
    assert seen[0][1].tolist() == [[512], [512]]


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


def test_lightning_metadata_does_not_alias_between_bf16_and_fp8(monkeypatch):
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
    metadata = SimpleNamespace(seq_lens=torch.tensor([9]), query_start_loc=torch.tensor([0, 2]), num_actual_tokens=2)
    prepared: dict[tuple[object, ...], torch.Tensor] = {}
    adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
    bf16 = metadata.qsa_lightning_v2_metadata
    layer.indexer.qsa_indexer_format = QSAIndexerFormat.FP8_E4M3
    adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
    fp8 = metadata.qsa_quant_lightning_v2_metadata
    adapter._prepare_lightning(layer, metadata, full_graph=False, prepared_this_step=prepared)
    assert calls["li"] == 1 and len(quant_meta) == 1
    assert quant_meta[0]["quant_mode"] == 1
    assert bf16.data_ptr() != fp8.data_ptr()
    assert metadata.qsa_quant_lightning_v2_metadata is fp8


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


class _FakeNpuDevice:
    type = "npu"


_FAKE_NPU_DEVICE = _FakeNpuDevice()


class _FakeNpuTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting device.type == 'npu' for guard tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self):  # type: ignore[override]
        return _FAKE_NPU_DEVICE

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        res = super().__torch_function__(func, types, args, kwargs or {})
        if isinstance(res, torch.Tensor) and not isinstance(res, cls):
            return cls(res)
        return res


@pytest.mark.parametrize(
    "case,expect_skip",
    [
        ("fused_mrope_3d", True),
        ("fused_mrope_1d", True),
        ("fused_mrope_unwrapped", True),
        ("fallback_cpu", False),
        ("fallback_no_triton", False),
        ("fallback_non_contiguous", False),
        ("fallback_fp16", False),
        ("fallback_stripped_mrope", False),
        ("fallback_head_dim", False),
        ("fallback_non_interleaved", False),
    ],
)
def test_prepare_positions_skips_unused_gather_for_fused_mrope_layers(monkeypatch, case, expect_skip):
    triton_utils = ModuleType("vllm.triton_utils")
    triton_utils.HAS_TRITON = case != "fallback_no_triton"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    monkeypatch.setattr(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", lambda *a, **kw: None, raising=False)

    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    layer.attn_output_gate = True
    layer.head_dim = 128 if case == "fallback_head_dim" else 256
    weight_dtype = torch.float16 if case == "fallback_fp16" else torch.bfloat16
    use_npu = case != "fallback_cpu"
    wrap = _FakeNpuTensor if use_npu else (lambda t: t)
    q_weight = (
        torch.empty(layer.head_dim * 2, dtype=weight_dtype)[::2]
        if case == "fallback_non_contiguous"
        else torch.empty(layer.head_dim, dtype=weight_dtype)
    )
    layer.q_norm = SimpleNamespace(weight=wrap(q_weight))
    layer.k_norm = SimpleNamespace(weight=wrap(torch.empty(layer.head_dim, dtype=weight_dtype)))
    cache = wrap(torch.arange(64 * 64, dtype=torch.bfloat16).reshape(64, 64))
    if case == "fused_mrope_unwrapped":
        layer.rotary_emb = SimpleNamespace(
            cos_sin_cache=cache,
            head_size=layer.head_dim,
            rotary_dim=64,
            is_neox_style=True,
            mrope_interleaved=True,
            mrope_section=[11, 11, 10],
        )
    else:
        rotary = _RotaryDelegate()
        rotary.cos_sin_cache = cache
        rotary.head_size = layer.head_dim
        rotary.rotary_dim = 64
        rotary.is_neox_style = True
        rotary.mrope_interleaved = case != "fallback_non_interleaved"
        rotary.mrope_section = None if case == "fallback_stripped_mrope" else [11, 11, 10]
        layer.rotary_emb = rotary

    adapter = adapter_cls([layer])
    if case == "fused_mrope_unwrapped":
        layer._qsa_prepared_cos_sin = torch.zeros((3, 4, 64), dtype=torch.bfloat16)
    else:
        layer.rotary_emb.set_prepared_cos_sin(torch.zeros((3, 4, 64), dtype=torch.bfloat16))
    positions = wrap(
        torch.arange(6)
        if case == "fused_mrope_1d"
        else torch.stack((torch.arange(6), torch.arange(6) + 1, torch.arange(6) + 2))
    )

    adapter.prepare_positions(positions, 4)

    if expect_skip:
        assert adapter._rope_buffers == {}
        if case == "fused_mrope_unwrapped":
            assert layer._qsa_prepared_cos_sin is None
        else:
            assert layer.rotary_emb._prepared_cos_sin is None
    else:
        assert len(adapter._rope_buffers) == 1
        assert layer.rotary_emb._prepared_cos_sin is not None
        assert layer.rotary_emb._prepared_cos_sin.shape[-2] == 4


def test_rotary_wrapper_skips_prepared_under_torch_compile(monkeypatch):
    wrapper_cls, _ = _load_adapter(monkeypatch, load_wrapper=True)
    triton_utils = ModuleType("vllm.triton_utils")
    triton_utils.HAS_TRITON = True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)

    class _DynamicDelegate(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cos_sin_cache = torch.linspace(0.1, 1.0, 64).reshape(16, 4)
            self.head_size = 4
            self.rotary_dim = 4
            self.is_neox_style = True
            self.mrope_interleaved = False
            self.mrope_section = None

        def forward(self, positions, query, key=None, offsets=None):
            del offsets
            scale = self.cos_sin_cache[positions][:, :1]
            return query + scale, (key + scale if key is not None else None)

    delegate = _DynamicDelegate()
    wrapper = wrapper_cls(delegate)
    wrapper.set_prepared_cos_sin(torch.zeros((16, 4)))

    assert wrapper._can_use_prepared(torch.arange(16), torch.zeros((16, 4)), torch.zeros((16, 4)), None)

    torch._dynamo.reset()
    compiled = torch.compile(lambda pos, q, k: wrapper(pos, q, k), backend="eager", fullgraph=True)
    for num_tokens in (16, 4, 9):
        pos = torch.arange(num_tokens)
        q = torch.ones((num_tokens, 4))
        k = torch.full((num_tokens, 4), 2.0)
        torch._dynamo.mark_dynamic(pos, 0)
        torch._dynamo.mark_dynamic(q, 0)
        torch._dynamo.mark_dynamic(k, 0)
        out_q, out_k = compiled(pos, q, k)
        ref_q, ref_k = delegate(pos, q, k)
        torch.testing.assert_close(out_q, ref_q)
        torch.testing.assert_close(out_k, ref_k)
    torch._dynamo.reset()
