# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.attention import glm53_index_stream as overlap
from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolMetadata

FLAG = "VLLM_ASCEND_SFA_KPOOL_INDEX_STREAM"


def test_disabled_setup_keeps_original_forward_without_importing_overlap(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert getattr(envs, FLAG) is False
    sfa = ast.parse(Path(sfa_v1.__file__).read_bytes())
    impl = next(node for node in sfa.body if isinstance(node, ast.ClassDef) and node.name == "AscendSFAImpl")
    init = next(node for node in impl.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    guard = next(node for node in init.body if isinstance(node, ast.If) and FLAG in ast.unparse(node.test))
    forward = overlap.AscendSFAImpl.forward
    layer = SimpleNamespace(forward=forward)
    exec(
        compile(ast.Module(body=[guard], type_ignores=[]), sfa_v1.__file__, "exec"),
        {"__builtins__": {}, "ascend_envs": envs, "self": layer},
    )
    assert layer.forward is forward
    original_forward = next(node for node in impl.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    assert FLAG not in ast.unparse(original_forward)
    assert "glm53_index_stream" not in ast.unparse(original_forward)


class _Tensor:
    def __init__(self, name, events, rows=4):
        self.name = name
        self.events = events
        self.shape = (rows,)

    def __getitem__(self, rows):
        return _Tensor(self.name, self.events, min(self.shape[0], rows.stop))

    def record_stream(self, stream):
        self.events.append(("record", self.name, stream.name))


class _Stream:
    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.event_count = 0

    def record_event(self):
        self.event_count += 1
        event = (self.name, self.event_count)
        self.events.append(("signal", event))
        return event

    def wait_event(self, event):
        self.events.append(("wait", self.name, event))

    def wait_stream(self, stream):
        self.events.append(("drain", self.name, stream.name))


@pytest.fixture
def layer(monkeypatch):
    events = []
    streams = {name: _Stream(name, events) for name in ("main", "index")}
    current_stream = streams["main"]
    device = SimpleNamespace(index=0)

    @contextmanager
    def stream_switch(stream):
        nonlocal current_stream
        prev = current_stream
        current_stream = stream
        try:
            yield
        finally:
            current_stream = prev

    def invoke(name, result):
        def call(*args, **kwargs):
            events.append((name, current_stream.name))
            return result

        return Mock(side_effect=call)

    new_stream = Mock(return_value=streams["index"])
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Stream=new_stream,
            current_device=lambda: device.index,
            current_stream=lambda: current_stream,
            stream=stream_switch,
        ),
        raising=False,
    )
    overlap._indexer_stream.cache_clear()
    monkeypatch.setattr(overlap, "get_forward_context", Mock())
    monkeypatch.setattr(overlap, "npu_stream_switch", stream_switch)
    monkeypatch.setattr(overlap, "wait_for_kv_layer_from_connector", invoke("connector", None))
    monkeypatch.setattr(overlap, "notify_kv_cache_written", invoke("notify", None))
    monkeypatch.setattr(overlap, "attention_transfer_window", nullcontext)
    monkeypatch.setattr(overlap, "maybe_save_kv_layer_to_connector", invoke("save", None))

    query = _Tensor("query", events)
    kv = _Tensor("kv_input", events)
    indices = _Tensor("indices", events)
    indexer_metadata = object.__new__(AscendIndexerKPoolMetadata)
    indexer_metadata.query_metadata = None
    indexer = invoke("indexer", indices)
    indexer.impl = object()
    monkeypatch.setattr(overlap, "IndexerWrapper", type(indexer))
    monkeypatch.setattr(overlap, "Glm5NextKPoolIndexerBackend", type(indexer.impl))
    impl = SimpleNamespace(
        forward=Mock(),
        indexer=indexer,
        preprocess_type=overlap.PreprocessType.NATIVE,
        skip_topk=False,
        q_lora_rank=3,
        kv_lora_rank=5,
        use_index_cache=True,
        g_proj=None,
        layer_name="test.sfa",
        fused_qkv_a_proj=invoke("qkv", (SimpleNamespace(split=lambda *args, **kwargs: (query, kv)),)),
        q_a_layernorm=invoke("norm", query),
        layerwise_kv_cache_hook=SimpleNamespace(wait_for_layer=invoke("layerwise", None)),
        _get_indexer_attn_metadata=Mock(return_value=indexer_metadata),
        _get_sfa_kv_slot_mapping=lambda metadata: metadata.slot_mapping,
        _compose_sfa_kv_cache=lambda cache: cache,
        exec_kv=invoke("kv", (1, 2, 3)),
        _q_proj_and_k_up_proj=invoke("q", (4, 5)),
        _store_parallel_kv=invoke("store", None),
        _update_indexcache_topk_indices=invoke("update_indexcache", None),
        _execute_sparse_flash_attention_process=invoke("attention", 6),
        _v_up_proj=invoke("value", 7),
        _finalize_o_proj=invoke("output", None),
    )
    metadata = SimpleNamespace(
        attn_state=overlap.AscendAttentionState.DecodeOnly,
        num_prefills=0,
        num_actual_tokens=2,
        cos=None,
        sin=None,
        slot_mapping=_Tensor("slots", events),
        cum_query_lens=object(),
        seq_lens=object(),
    )
    yield SimpleNamespace(
        impl=impl,
        metadata=metadata,
        indices=indices,
        events=events,
        invoke=invoke,
        device=device,
        new_stream=new_stream,
        args=("test.sfa", _Tensor("hidden", events), (object(),), metadata, _Tensor("output", events)),
    )
    overlap._indexer_stream.cache_clear()


@pytest.mark.parametrize("full_graph", [False, True])
def test_bound_forward_overlaps_indexer_and_joins_before_consumers(layer, full_graph):
    impl = layer.impl
    if full_graph:
        layer.metadata.attn_state = overlap.AscendAttentionState.SpecDecoding
        overlap.get_forward_context.return_value.cudagraph_runtime_mode = overlap.CUDAGraphMode.FULL

    overlap.bind_kpool_index_stream(impl)
    assert impl.forward(*layer.args) is layer.args[-1]
    layer.new_stream.assert_called_once_with(device=0)

    events = layer.events
    inputs_ready = ("main", 1)
    fork = events.index(("wait", "index", inputs_ready))
    join = events.index(("wait", "main", ("index", 1)))
    assert events[:4] == [("qkv", "main"), ("norm", "main"), ("connector", "main"), ("layerwise", "main")]
    ready = events.index(("signal", inputs_ready))
    assert ready < fork
    assert ("record", "hidden", "index") in events[:fork]
    assert ("record", "query", "index") in events[:fork]
    assert events[fork + 1 : fork + 4] == [
        ("indexer", "index"),
        ("signal", ("index", 1)),
        ("record", "indices", "main"),
    ]
    assert events[fork + 4 : join] == [("kv", "main"), ("q", "main"), ("store", "main")]
    assert events[join + 1 :] == [
        ("update_indexcache", "main"),
        ("notify", "main"),
        ("attention", "main"),
        ("value", "main"),
        ("output", "main"),
        ("save", "main"),
    ]
    assert impl.indexer.call_args.args[0] is impl.indexer.call_args.args[2]
    assert impl.indexer.call_args.args[0].shape == (4 if full_graph else 2,)
    assert impl._execute_sparse_flash_attention_process.call_args.args[3] is layer.indices


@pytest.mark.parametrize(
    "fallback", ["prefill", "gather", "skip_topk", "sequence_parallel", "stream_exhaustion", "fused_preprocess"]
)
def test_bound_forward_falls_back(layer, fallback):
    forward = layer.impl.forward
    sequence_parallel = fallback == "sequence_parallel"
    if fallback == "prefill":
        layer.metadata.num_prefills = 1
    elif fallback == "gather":
        layer.impl._get_indexer_attn_metadata.return_value.query_metadata = object()
    elif fallback == "skip_topk":
        layer.impl.skip_topk = True
    elif fallback == "fused_preprocess":
        layer.impl.preprocess_type = overlap.PreprocessType.PROLOG_V3
    elif fallback == "stream_exhaustion":
        layer.new_stream.side_effect = RuntimeError("stream limit")

    overlap.bind_kpool_index_stream(layer.impl)
    layer.impl.forward(*layer.args, sequence_parallel, 1.0)
    forward.assert_called_once_with(*layer.args, sequence_parallel, 1.0)
    assert not layer.events


def test_streams_are_shared_per_device(layer):
    overlap.bind_kpool_index_stream(layer.impl)
    second_layer = SimpleNamespace(**vars(layer.impl))
    overlap.bind_kpool_index_stream(second_layer)
    layer.new_stream.assert_called_once_with(device=0)
    layer.device.index = 1
    overlap.bind_kpool_index_stream(second_layer)
    layer.new_stream.assert_called_with(device=1)
    assert layer.new_stream.call_count == 2


@pytest.mark.parametrize("failure", ["indexer", "exec_kv"])
def test_failed_forward_joins_indexer_stream_before_main(layer, failure):
    impl = layer.impl
    getattr(impl, failure).side_effect = KeyboardInterrupt
    overlap.bind_kpool_index_stream(impl)

    with pytest.raises(KeyboardInterrupt):
        impl.forward(*layer.args)
    assert layer.events[-1] == ("drain", "main", "index")
    assert ("notify", "main") not in layer.events
