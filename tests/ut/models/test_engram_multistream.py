# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.engram import embedding, parallel
from vllm_ascend.models.deepseek_v41.engram.hixl import HixlEngram
from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram


def mock_engram_runtime(monkeypatch):
    calls: list[tuple[object, ...]] = []
    main = SimpleNamespace(
        name="main",
        wait_stream=lambda stream: calls.append(("join", stream.name)),
        wait_event=lambda event: calls.append(("wait_event", event)),
    )
    aux = SimpleNamespace(name="aux", wait_stream=lambda stream: calls.append(("reuse", stream.name)))
    current = [main]
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor="small")

    class Event:
        def record(self, stream):
            calls.append(("record", self, stream.name))

        def wait(self, stream):
            calls.append(("wait", self, stream.name))

        def reset(self, stream):
            calls.append(("reset", self, stream.name))

    @contextmanager
    def on_stream(stream):
        previous = current[0]
        current[0] = stream
        try:
            yield
        finally:
            current[0] = previous

    monkeypatch.setattr(torch.npu, "Event", Event)
    monkeypatch.setattr(torch.npu, "ExternalEvent", Event, raising=False)
    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: aux)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current[0])
    monkeypatch.setattr(torch.npu, "stream", on_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: calls.append(("retain", stream.name)))
    monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        model_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    )
    context.attn_metadata = {"swa": SimpleNamespace(query_start_loc=torch.tensor([0, 2]))}
    context.is_padding = None
    return calls, context, aux


@pytest.fixture
def runtime(monkeypatch):
    return mock_engram_runtime(monkeypatch)


def make_model():
    model = object.__new__(model_mod.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.decoder_replay_layers = None
    model._mtp_hidden_buffer = None
    model.has_engram, model.engram_dp_shared_memory = True, False
    model.hixl_engram = None
    model.engram_hash = Mock()
    model.engram_swa_prefix = "swa"
    model.engram_rotation = torch.eye(32)
    model.config = SimpleNamespace(engram_layer_ids=(1, 2), image_token_id=999)
    model.layers = [SimpleNamespace(engram=None)]
    for idx in (1, 2):
        layer = AscendEngram.__new__(AscendEngram)
        torch.nn.Module.__init__(layer)
        table = embedding.AscendParallelEngramEmbedding.__new__(embedding.AscendParallelEngramEmbedding)
        torch.nn.Module.__init__(table)
        table.layer_hash_index = idx - 1
        table.n_hash_cols, table.part_n_hash_cols, table.dim = 4, 4, 2
        table.dp_size, table.tp_size = 1, 1
        table.head_start = 0
        table.lookup = Mock(side_effect=lambda ids, rows, **kw: rows.copy_(ids.unsqueeze(-1)))
        layer.embed_tokens = table
        model.layers.append(SimpleNamespace(engram=layer))
    return model


def remote_backend(model, *, overlap=False):
    tables = {i: model.layers[i].engram.embed_tokens for i in model.local_engram_layer_ids}
    reader = Mock()
    reader.copy_hashes.side_effect = lambda ids, *layout: ids.numpy()
    for table in tables.values():
        table._remote_reader = reader
    return HixlEngram(reader, tables, model.engram_hash, 8, "cpu", overlap)


def batch():
    return SimpleNamespace(
        input_ids=torch.arange(2),
        positions=torch.arange(2),
        query_start_loc=torch.tensor([0, 2]),
        num_reqs=1,
        num_tokens=2,
        num_tokens_after_padding=4,
    )


@pytest.mark.parametrize("remote", [False, True])
def test_pp_engram_uses_global_hash_slot_for_the_local_table(runtime, monkeypatch, remote):
    model = make_model()
    model.layers[1] = PPMissingLayer()
    hashes = torch.stack((torch.full((2, 4), 11), torch.full((2, 4), 22)), dim=1)
    model.engram_hash.hash_tokens.return_value = hashes, torch.ones(2, dtype=torch.bool)
    history = torch.zeros((1, 1), dtype=torch.int64)
    step = batch()
    if remote:
        backend = remote_backend(model)
        backend.prepare(step, history, CUDAGraphMode.FULL, dummy=False)
        torch.testing.assert_close(backend.reader.copy_hashes.call_args.args[0], hashes[:, 1:2])
        rows = backend.embed(2, 2)
    else:
        monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda ids, **kw: ids)
        layer = model.layers[2].engram
        layer.init_staging(4, "cpu", None)
        _, gathered = model._prepare_engram(step.input_ids, step.positions, history)
        rows = layer.embed(2, gathered.shape[0])
    assert rows.shape == (2, 8) and rows.eq(22).all()


@pytest.mark.parametrize("enabled,mode", [(True, "NONE"), (True, "FULL"), (False, "FULL"), (True, "PIECEWISE")])
def test_preparation_stream_and_buffer_reuse(runtime, enabled, mode):
    calls, context, aux = runtime
    context.cudagraph_runtime_mode = getattr(CUDAGraphMode, mode)
    layer = make_model().layers[1].engram
    layer.init_staging(8, "cpu", aux if enabled else None)
    for value in (7, 9):
        layer.prepare_embeddings(torch.full((4, 4), value))
        rows = layer.embed(4, 4)
        assert rows.data_ptr() == layer.staged_rows.data_ptr()
        assert rows.eq(value).all()
    if enabled:
        assert calls.count(("record", layer._prefetch_done, "aux")) == 2
        assert calls.count(("wait_event", layer._prefetch_done)) == 2
    else:
        assert calls == []


def test_capacity_checked_before_submission(runtime):
    layer = make_model().layers[1].engram
    layer.init_staging(2, "cpu", runtime[2])
    with pytest.raises(ValueError, match="capacity"):
        layer.prepare_embeddings(torch.zeros((4, 4)))
    layer.embed_tokens.lookup.assert_not_called()
    assert not runtime[0]


@pytest.mark.parametrize("participates", [False, True])
def test_shared_direct_lookup_writes_contiguous_ids_and_clears_padding(runtime, participates):
    model = make_model()
    backend = remote_backend(model)
    hashes = torch.arange(16).reshape(2, 2, 4)
    model.engram_hash.hash_tokens.return_value = hashes, torch.ones(2, dtype=torch.bool)
    for rows in backend.rows.values():
        rows.fill_(42)
    backend.prepare(batch(), None, CUDAGraphMode.NONE, dummy=not participates)
    for layer, table in backend.tables.items():
        rows = backend.rows[layer]
        assert not rows[2:4].any() and rows[4:].eq(42).all()
        if participates:
            assert table.lookup.call_args.args[0].is_contiguous()
            assert rows[:2].view(2, 4, 2)[:, :, 0].eq(hashes[:, layer - 1]).all()
        else:
            table.lookup.assert_not_called()
            assert not rows[:2].any()


@pytest.mark.parametrize("idle", [False, True])
def test_dp_and_tp_exchange_after_each_layer_wait(runtime, monkeypatch, idle):
    calls, context, aux = runtime
    model = make_model()

    def gather(ids, dim):
        calls.append(("dp_hash",))
        assert torch.npu.current_stream().name == "main" and dim == 0
        return torch.cat((ids, ids))

    dp = SimpleNamespace(world_size=2, rank_in_group=0, device_group="edp", all_gather=gather)
    monkeypatch.setattr(parallel, "get_engram_dp_group", lambda: dp)
    monkeypatch.setattr(parallel, "engram_gathered_num_tokens", lambda *args: 4)

    def exchange(recv, staged, group):
        assert group == "edp" and torch.npu.current_stream().name == "main"
        calls.append(("dp_rows",))
        recv.copy_(staged)

    def tp_gather(rows, dim):
        assert torch.npu.current_stream().name == "main" and dim == 1
        calls.append(("tp_heads",))
        return torch.cat((rows, rows), dim=dim)

    monkeypatch.setattr(parallel.dist, "all_to_all_single", exchange)
    monkeypatch.setattr(embedding, "tensor_model_parallel_all_gather", tp_gather)
    for idx in (1, 2):
        layer = model.layers[idx].engram
        table = layer.embed_tokens
        table.dp_size, table.tp_size, table.part_n_hash_cols = 2, 2, 1
        table.lookup = lambda ids, out, idx=idx, **kw: out.fill_(idx)
        layer.init_staging(4, "cpu", aux)
    count = 1 if idle else 2
    context.attn_metadata["swa"].query_start_loc = torch.tensor([0] if idle else [0, count])
    model.engram_hash.hash_tokens.return_value = torch.ones(count, 2, 4), torch.ones(count, dtype=torch.bool)
    model.engram_hash.dummy_hashes.return_value = torch.full((count, 2, 4), -1), torch.zeros(count, dtype=torch.bool)
    mask, gathered = model._prepare_engram(torch.arange(count), torch.arange(count), torch.zeros(1, 2))
    assert mask.tolist() == [not idle] * count and gathered.shape[0] == 8
    for idx in (1, 2):
        rows = model.layers[idx].engram.embed(count, gathered.shape[0])
        assert rows.shape == (count, 8) and rows.eq(idx).all()
    work = [call[0] for call in calls if call[0] not in ("retain", "reuse")]
    assert work == ["dp_hash", "record", "record"] + ["wait_event", "dp_rows", "tp_heads"] * 2


def test_sp_row_copy_waits_for_its_table(runtime, monkeypatch):
    calls, _, _ = runtime
    model = make_model()
    model.use_sequence_parallel, model.engram_rotated = True, False
    model.hc_mult, model.aux_hidden_state_layers = 1, ()
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.norm = lambda values: values
    gates = {idx: model.layers[idx].engram for idx in (1, 2)}
    for gate in gates.values():
        gate.init_staging(4, "cpu", runtime[2])
        gate.forward = lambda hidden, *args: hidden
    model.engram_hash.hash_tokens.return_value = torch.ones(4, 2, 4), torch.ones(4, dtype=torch.bool)
    monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda ids, **kw: ids)

    def shard(tensor):
        for layer, gate in gates.items():
            if tensor.data_ptr() == gate.staged_rows.data_ptr():
                assert ("wait_event", gate._prefetch_done) in calls
                calls.append(("sp", layer))
        return tensor[:2].clone()

    class Layer:
        def __init__(self, layer):
            self.layer_idx = layer
            self.engram = gates[layer]

        def __call__(self, positions, hidden, pre_mix, *args, **kwargs):
            return hidden, pre_mix

        def hc_collapse(self, hidden, pre_mix):
            return hidden[:, 0]

    model.layers = [None, Layer(1), Layer(2)]
    model.start_layer, model.end_layer = 1, len(model.layers)
    monkeypatch.setattr(model_mod, "sp_shard", shard)
    monkeypatch.setattr(model_mod, "sp_all_gather", lambda values: torch.cat((values, values)))
    monkeypatch.setattr(model_mod.envs, "VLLM_MOE_SKIP_PADDING", False)
    model.forward(
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 8),
        lookback_token_ids=torch.zeros(2, 2),
    )
    assert ("sp", 1) in calls and ("sp", 2) in calls
