# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


def _load_adapter(monkeypatch, *, load_wrapper: bool = False):
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/input_adapter.py"
    module = ast.parse(source.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    calls = {"li": 0, "gbsa": 0}

    def lightning_metadata(*args, **kwargs):
        del args
        calls["li"] += 1
        return torch.tensor(
            [kwargs["batch_size"], int(kwargs["seqused_k"].sum()), int(kwargs["cu_seqlens_q"][-1])],
            dtype=torch.int32,
        )

    def gbsa_metadata(*args, **kwargs):
        calls["gbsa"] += 1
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
        "GBSA_COMPRESS_RATIO": 4,
        "GBSA_PAGE_SIZE": 128,
        "generic_block_sparse_attention_metadata": gbsa_metadata,
    }
    exec(compile(module, str(source), "exec"), namespace)
    if load_wrapper:
        return namespace["_Qwen4ExpPreparedRotaryEmbedding"], calls
    return namespace["Qwen4ExpPreparedInputAdapter"], calls


class AscendQwen4ExpQSAAttention:
    def __init__(self):
        self.layer_name = "model.layers.0.self_attn"
        self.c8_enabled = False
        # The adapter attaches this fixed-address buffer before model replay.
        # Keep the annotation uninitialized so the stub matches that lifecycle.
        self._qsa_prepared_cos_sin: torch.Tensor
        self.num_heads = 4
        self.num_kv_heads = 2
        self.head_dim = 256
        self.rotary_emb = SimpleNamespace(cos_sin_cache=torch.arange(64 * 8).reshape(64, 8).float())
        self.q_norm = SimpleNamespace(weight=torch.empty(1))
        self.indexer = SimpleNamespace(
            c8_enabled=False,
            index_n_heads=4,
            index_head_dim=128,
            token_topk=2048,
            compress_ratio=4,
            raw_key_cache=SimpleNamespace(prefix="raw"),
            compressed_key_cache=SimpleNamespace(prefix="compressed"),
        )


class _Model:
    def __init__(self, layer):
        self.layer = layer

    def modules(self):
        return iter((self.layer,))


@pytest.mark.parametrize("attention_c8", [False, True])
@pytest.mark.parametrize("indexer_c8", [False, True])
def test_routes_bf16_and_c8_schedules_by_owner_quantization(monkeypatch, attention_c8, indexer_c8):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    layer.c8_enabled = attention_c8
    layer.indexer.c8_enabled = indexer_c8
    adapter = adapter_cls(_Model(layer))
    calls = []
    monkeypatch.setattr(
        adapter,
        "_prepare_lightning",
        lambda *args, **kwargs: calls.append("c8_li" if kwargs.get("quantized") else "bf16_li"),
    )
    monkeypatch.setattr(
        adapter,
        "_prepare_gbsa",
        lambda *args, **kwargs: calls.append(f"gbsa_q{kwargs.get('quant_mode', 0)}"),
    )
    metadata = {name: SimpleNamespace() for name in (layer.layer_name, "raw", "compressed")}

    adapter.prepare_attention_metadata(metadata, full_graph=True)

    assert calls == [
        "c8_li" if indexer_c8 else "bf16_li",
        "gbsa_q7" if attention_c8 else "gbsa_q0",
    ]


def test_c8_persistent_schedules_and_draft_registration(monkeypatch):
    from vllm_ascend.models.qwen4_exp import lightning_indexer

    adapter_cls, calls = _load_adapter(monkeypatch)
    c8_qli_calls = []

    def c8_qli_metadata(**kwargs):
        c8_qli_calls.append(kwargs)
        return torch.tensor(
            [kwargs["batch_size"], kwargs["num_heads_q"], kwargs["max_seqlen_q"], int(kwargs["seqused_k"].sum())],
            dtype=torch.int32,
        )

    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", c8_qli_metadata, raising=False)
    monkeypatch.setattr(
        lightning_indexer,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _cap: True),
    )
    target = AscendQwen4ExpQSAAttention()
    target.c8_enabled = True
    target.indexer.c8_enabled = True
    draft = AscendQwen4ExpQSAAttention()
    draft.layer_name = "mtp.layers.48.self_attn"
    draft.c8_enabled = True
    draft.indexer.c8_enabled = True
    adapter = adapter_cls(_Model(target))
    adapter.register_model(_Model(draft))
    adapter.register_model(_Model(draft))
    assert len(adapter._layers) == 2

    seq_lens = torch.tensor([16, 21], dtype=torch.int32)
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        logical_positions=torch.tensor([14, 15, 19, 20], dtype=torch.int32),
        seq_lens=seq_lens,
    )
    compressed = SimpleNamespace(
        token_to_req=raw.token_to_req,
        seq_lens=seq_lens,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        num_actual_tokens=4,
        decode_query_len=2,
        num_prefills=0,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        storage_block_size=32,
    )
    main_target = SimpleNamespace(
        num_actual_tokens=4,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        c8_prefill_kv_length=None,
    )
    main_draft = SimpleNamespace(
        num_actual_tokens=4,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        c8_prefill_kv_length=None,
    )
    meta = {
        target.layer_name: main_target,
        draft.layer_name: main_draft,
        "raw": raw,
        "compressed": compressed,
    }
    adapter.prepare_attention_metadata(meta, full_graph=True)
    assert len(c8_qli_calls) == 1
    assert calls["gbsa"] == 1
    assert main_target.qsa_c8_gbsa_metadata.data_ptr() == main_draft.qsa_c8_gbsa_metadata.data_ptr()
    assert main_target.qsa_c8_gbsa_rows == 4
    qli_ptr = compressed.qsa_c8_lightning_v2_metadata.data_ptr()
    gbsa_ptr = main_target.qsa_c8_gbsa_metadata.data_ptr()
    torch.testing.assert_close(
        compressed.qsa_c8_lightning_v2_metadata,
        torch.tensor([2, 32, 2, 9], dtype=torch.int32),
    )

    seq_lens.copy_(torch.tensor([24, 28], dtype=torch.int32))
    adapter.prepare_attention_metadata(meta, full_graph=True)
    assert compressed.qsa_c8_lightning_v2_metadata.data_ptr() == qli_ptr
    assert main_target.qsa_c8_gbsa_metadata.data_ptr() == gbsa_ptr
    torch.testing.assert_close(
        compressed.qsa_c8_lightning_v2_metadata,
        torch.tensor([2, 32, 2, 13], dtype=torch.int32),
    )

    # Eager ragged prefill shares C8 QLI metadata across layers without polluting graph buffers.
    cached_buffers = len(adapter._metadata_buffers)
    prefill_compressed = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32),
        seq_lens=torch.tensor([32, 20], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
        num_actual_tokens=5,
        decode_query_len=0,
        max_query_len=3,
        num_prefills=2,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        storage_block_size=32,
    )
    prefill_meta = {
        target.layer_name: main_target,
        draft.layer_name: main_draft,
        "raw": raw,
        "compressed": prefill_compressed,
    }
    calls_before = len(c8_qli_calls)
    adapter.prepare_attention_metadata(prefill_meta, full_graph=False)
    assert len(c8_qli_calls) == calls_before + 1
    assert len(adapter._metadata_buffers) == cached_buffers
    torch.testing.assert_close(
        prefill_compressed.qsa_c8_lightning_v2_metadata,
        torch.tensor([2, 32, 3, 13], dtype=torch.int32),
    )


class _TwoLayerModel:
    def __init__(self, first, second):
        self.layers = (first, second)

    def modules(self):
        return iter(self.layers)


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


@pytest.mark.parametrize("axes", [1, 3])
def test_prepared_rotary_preserves_dynamic_token_axis(monkeypatch, axes):
    from vllm import triton_utils

    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    layer.rotary_emb = _RotaryDelegate()
    adapter = adapter_cls(_Model(layer))
    rotary = layer.rotary_emb
    compile_count = 0

    def backend(graph, _inputs):
        nonlocal compile_count
        compile_count += 1
        return graph.forward

    def rotate(positions, query, key):
        prepared = rotary._prepared_cos_sin.reshape(-1, query.shape[-1])
        return query + prepared[-query.shape[0] :], key + prepared[-key.shape[0] :]

    monkeypatch.setattr(rotary, "_forward_prepared", rotate)
    compiled = torch.compile(rotary, backend=backend, fullgraph=True)
    for num_tokens in (4, 7):
        positions = torch.arange(num_tokens)
        if axes == 3:
            positions = positions.expand(axes, -1)
        query = torch.ones((num_tokens, 4))
        key = torch.full_like(query, 2)
        adapter.prepare_positions(positions, num_tokens)
        torch._dynamo.mark_dynamic(positions, positions.ndim - 1)
        torch._dynamo.mark_dynamic(query, 0)
        torch._dynamo.mark_dynamic(key, 0)
        query_out, key_out = compiled(positions, query, key)
        torch.testing.assert_close(query_out, query)
        torch.testing.assert_close(key_out, key)
    assert compile_count == 1


@pytest.mark.parametrize("tokens", [1, 2, 7])
def test_mrope_slices_token_axis_and_keeps_fixed_address(tokens: int, monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls(_Model(layer))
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
    adapter = adapter_cls(_Model(layer))

    adapter.prepare_positions(torch.arange(8), 4)
    pointer = layer._qsa_prepared_cos_sin.data_ptr()
    adapter.prepare_positions(torch.arange(8) + 1, 4)

    assert layer._qsa_prepared_cos_sin.shape == (4, 8)
    assert layer._qsa_prepared_cos_sin.data_ptr() == pointer


def test_full_graph_metadata_uses_padded_geometry_and_fixed_address(monkeypatch):
    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls(_Model(layer))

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
    adapter.prepare_attention_metadata(metadata, full_graph=True)

    assert compressed.qsa_lightning_v2_metadata.data_ptr() == li_ptr
    assert main.qsa_gbsa_metadata.data_ptr() == gbsa_ptr
    assert not torch.equal(compressed.qsa_lightning_v2_metadata, first_li)
    assert not torch.equal(main.qsa_gbsa_metadata, first_gbsa)
    assert compressed.qsa_lightning_v2_metadata[0].item() == 2
    assert main.qsa_gbsa_metadata[0].item() == 4
    assert calls == {"li": 2, "gbsa": 2}


def test_full_graph_negative_padding_request_uses_last_sequence(monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    adapter = adapter_cls(_Model(layer))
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
    adapter = adapter_cls(_TwoLayerModel(first, second))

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

    assert calls == {"li": 1, "gbsa": 1}
    assert main1.qsa_gbsa_metadata.data_ptr() == main2.qsa_gbsa_metadata.data_ptr()
    assert first._qsa_prepared_cos_sin.data_ptr() == second._qsa_prepared_cos_sin.data_ptr()


def test_same_geometry_with_different_dynamic_tensors_does_not_share(monkeypatch):
    adapter_cls, calls = _load_adapter(monkeypatch)
    first = AscendQwen4ExpQSAAttention()
    second = AscendQwen4ExpQSAAttention()
    second.layer_name = "model.layers.1.self_attn"
    second.indexer.raw_key_cache = SimpleNamespace(prefix="raw2")
    second.indexer.compressed_key_cache = SimpleNamespace(prefix="compressed2")
    adapter = adapter_cls(_TwoLayerModel(first, second))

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

    assert calls == {"li": 2, "gbsa": 2}
    assert compressed1.qsa_lightning_v2_metadata.data_ptr() != compressed2.qsa_lightning_v2_metadata.data_ptr()
    assert main1.qsa_gbsa_metadata.data_ptr() != main2.qsa_gbsa_metadata.data_ptr()


def test_persistent_metadata_shape_error_names_operator_kind(monkeypatch):
    adapter_cls, _ = _load_adapter(monkeypatch)
    adapter = adapter_cls(_Model(AscendQwen4ExpQSAAttention()))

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
    adapter = adapter_cls(_Model(layer))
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
    adapter = adapter_cls(_Model(layer))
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


@pytest.mark.parametrize("c8_enabled", [False, True])
def test_full_graph_gbsa_reuses_persistent_buffer_when_live_requests_or_tensors_change(monkeypatch, c8_enabled):
    adapter_cls, calls = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    layer.c8_enabled = c8_enabled
    adapter = adapter_cls(_Model(layer))
    attr = "qsa_c8_gbsa_metadata" if c8_enabled else "qsa_gbsa_metadata"

    # Simulate ACLGraph capture with 4 dummy requests padded to 8 tokens.
    capture_raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32),
        logical_positions=torch.tensor([3, 4, 3, 4, 3, 4, 3, 4], dtype=torch.int32),
        seq_lens=torch.tensor([5, 5, 5, 5], dtype=torch.int32),
    )
    capture_main = SimpleNamespace(
        num_actual_tokens=8,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        qsa_request_plan=None,
        c8_prefill_kv_length=None,
    )
    adapter._prepare_gbsa(
        layer,
        capture_main,
        capture_raw,
        full_graph=True,
        quant_mode=7 if c8_enabled else 0,
        prepared_this_step={},
    )
    captured_buf = getattr(capture_main, attr)
    captured_ptr = captured_buf.data_ptr()
    captured_snapshot = captured_buf.clone()

    # Simulate live padded replay with only 3 active requests and fresh tensor
    # allocations (different storage pointers and seq_lens length) sharing the
    # same 8-token graph capture geometry.
    replay_raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2, -1, -1], dtype=torch.int32),
        logical_positions=torch.tensor([11, 12, 15, 16, 19, 20, -1, -1], dtype=torch.int32),
        seq_lens=torch.tensor([13, 17, 21], dtype=torch.int32),
    )
    replay_main = SimpleNamespace(
        num_actual_tokens=6,
        block_table=torch.zeros((3, 8), dtype=torch.int32),
        qsa_request_plan=None,
        c8_prefill_kv_length=None,
    )
    adapter._prepare_gbsa(
        layer,
        replay_main,
        replay_raw,
        full_graph=True,
        quant_mode=7 if c8_enabled else 0,
        prepared_this_step={},
    )
    replayed_buf = getattr(replay_main, attr)
    assert replayed_buf.data_ptr() == captured_ptr
    assert not torch.equal(replayed_buf, captured_snapshot)
    assert calls["gbsa"] == 2


@pytest.mark.parametrize("quantized", [False, True])
def test_full_graph_lightning_reuses_persistent_buffer_when_live_requests_or_tensors_change(monkeypatch, quantized):
    from vllm_ascend.models.qwen4_exp import lightning_indexer

    adapter_cls, calls = _load_adapter(monkeypatch)
    c8_qli_calls = []

    def c8_qli_metadata(**kwargs):
        c8_qli_calls.append(kwargs)
        return torch.tensor(
            [kwargs["batch_size"], kwargs["num_heads_q"], kwargs["max_seqlen_q"], int(kwargs["seqused_k"].sum())],
            dtype=torch.int32,
        )

    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", c8_qli_metadata, raising=False)
    monkeypatch.setattr(
        lightning_indexer,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _cap: True),
    )
    layer = AscendQwen4ExpQSAAttention()
    layer.indexer.c8_enabled = quantized
    adapter = adapter_cls(_Model(layer))
    attr = "qsa_c8_lightning_v2_metadata" if quantized else "qsa_lightning_v2_metadata"

    capture_compressed = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32),
        seq_lens=torch.tensor([16, 16, 16, 16], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32),
        num_actual_tokens=8,
        decode_query_len=2,
        num_prefills=0,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        storage_block_size=32,
    )
    adapter._prepare_lightning(
        layer,
        capture_compressed,
        full_graph=True,
        quantized=quantized,
        prepared_this_step={},
    )
    captured_buf = getattr(capture_compressed, attr)
    captured_ptr = captured_buf.data_ptr()
    captured_snapshot = captured_buf.clone()

    # Live padded replay with 3 active requests (6 live tokens padded to the
    # 8-token capture geometry) and fresh tensor allocations.
    replay_compressed = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2, -1, -1], dtype=torch.int32),
        seq_lens=torch.tensor([24, 28, 32], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        num_actual_tokens=6,
        decode_query_len=2,
        num_prefills=0,
        block_table=torch.zeros((3, 8), dtype=torch.int32),
        storage_block_size=32,
    )
    adapter._prepare_lightning(
        layer,
        replay_compressed,
        full_graph=True,
        quantized=quantized,
        prepared_this_step={},
    )
    replayed_buf = getattr(replay_compressed, attr)
    assert replayed_buf.data_ptr() == captured_ptr
    assert not torch.equal(replayed_buf, captured_snapshot)
    assert (len(c8_qli_calls) if quantized else calls["li"]) == 2


def test_model_state_prepare_attn_uses_full_graph_buffers_during_capture(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.models.qwen4_exp import model_state as model_state_mod

    seen: list[bool] = []
    dummy_metadata = {"layer": SimpleNamespace()}

    monkeypatch.setattr(
        model_state_mod.AscendMambaHybridModelState,
        "prepare_attn",
        lambda self, *args, **kwargs: dummy_metadata,
    )

    state = object.__new__(model_state_mod.AscendQwen4ExpModelState)
    state.qsa_prepared_input_adapter = SimpleNamespace(
        prepare_attention_metadata=lambda metadata, *, full_graph: seen.append(full_graph)
    )

    # Full graph capture passes CUDAGraphMode.NONE with for_capture=True.
    state.prepare_attn("batch", CUDAGraphMode.NONE, (), None, [], None, for_capture=True)
    # Positional for_capture=True (arg index 6) must also enable full_graph.
    state.prepare_attn("batch", CUDAGraphMode.NONE, (), None, [], None, True)
    # Full graph replay passes CUDAGraphMode.FULL with for_capture=False.
    state.prepare_attn("batch", CUDAGraphMode.FULL, (), None, [], None, for_capture=False)
    # Piecewise / eager passes CUDAGraphMode.NONE with for_capture=False.
    state.prepare_attn("batch", CUDAGraphMode.NONE, (), None, [], None, for_capture=False)

    assert seen == [True, True, True, False]


def test_full_graph_c8_gbsa_uses_persistent_request_cu_q_and_clamps_seqused_q(monkeypatch):
    seen_meta: list[dict] = []

    def capture_gbsa_metadata(sparse_idx, sparse_count, *args, **kwargs):
        seen_meta.append(kwargs)
        return torch.tensor([kwargs["max_seqlen_q"], int(kwargs["seqused_q"].sum())], dtype=torch.int32)

    adapter_cls, _ = _load_adapter(monkeypatch)
    layer = AscendQwen4ExpQSAAttention()
    layer.c8_enabled = True
    adapter = adapter_cls(_Model(layer))
    adapter._prepare_gbsa.__globals__["generic_block_sparse_attention_metadata"] = capture_gbsa_metadata

    # Capture: 4 dummy requests x 2 tokens = 8 tokens.
    capture_raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32),
        logical_positions=torch.tensor([3, 4, 3, 4, 3, 4, 3, 4], dtype=torch.int32),
        seq_lens=torch.tensor([5, 5, 5, 5], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32),
        max_query_len=2,
    )
    capture_main = SimpleNamespace(
        num_actual_tokens=8,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        max_query_len=2,
    )
    adapter._prepare_gbsa(layer, capture_main, capture_raw, full_graph=True, quant_mode=7, prepared_this_step={})
    cu_ptr = capture_main.qsa_request_cu_q.data_ptr()
    meta_ptr = capture_main.qsa_c8_gbsa_metadata.data_ptr()

    # Replay: 3 active requests + 1 padded request (seq_len=0, padded query_start_loc=8).
    replay_raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 1, 2, 2, -1, -1], dtype=torch.int32),
        logical_positions=torch.tensor([11, 12, 15, 16, 19, 20, -1, -1], dtype=torch.int32),
        seq_lens=torch.tensor([13, 17, 21, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32),
        max_query_len=2,
    )
    replay_main = SimpleNamespace(
        num_actual_tokens=6,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        max_query_len=2,
    )
    adapter._prepare_gbsa(layer, replay_main, replay_raw, full_graph=True, quant_mode=7, prepared_this_step={})

    assert replay_main.qsa_request_cu_q.data_ptr() == cu_ptr
    assert replay_main.qsa_request_cu_q.dtype == torch.int64
    assert replay_main.qsa_c8_gbsa_metadata.data_ptr() == meta_ptr
    assert seen_meta[-1]["max_seqlen_q"] == 2
    assert seen_meta[-1]["seqused_q"].tolist() == [2, 2, 2, 0]
    assert seen_meta[-1]["seqused_kv"].tolist() == [13, 17, 21, 0]
