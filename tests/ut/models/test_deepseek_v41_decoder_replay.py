# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as replay_mod
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model, MHCMixes


@pytest.mark.parametrize(("pcp_size", "prefix_caching"), [(1, True), (2, True), (2, False)])
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_decoder_replay_with_parallel_layouts(pcp_size, prefix_caching, dp_size, pp_size, sequence_parallel):
    model = SimpleNamespace(
        config=SimpleNamespace(kv_source_layer_ids=[0], sliding_window=2, engram_layer_ids=[]),
        end_layer=3,
        decoder_replay_start=3,
        use_sequence_parallel=sequence_parallel,
        _run_replay_layers=lambda *states: states,
        topk_indices_buffer=torch.zeros(8, 2),
        candidate_indices_buffer=torch.zeros(8, 2),
        candidate_lengths_buffer=torch.zeros(8),
        topk_lengths_buffer=torch.zeros(8),
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=True, enable_prefix_caching=prefix_caching),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=pcp_size,
            data_parallel_size=dp_size,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        speculative_config=None,
        lora_config=None,
    )
    replay = replay_mod.make_decoder_replay(model, config)
    if sequence_parallel:
        assert replay is None
        assert model.decoder_replay_start == model.end_layer
        return
    assert replay is not None
    assert model.decoder_replay_start == 1


def test_packed_replay_compacts_sparse_lengths_with_indices(monkeypatch):
    buffers = [torch.arange(6) + offset for offset in (0, 10, 20, 30)]
    model = SimpleNamespace(
        config=SimpleNamespace(kv_source_layer_ids=[2], engram_layer_ids=[1], sliding_window=2),
        end_layer=5,
        use_sequence_parallel=False,
        topk_indices_buffer=buffers[0],
        candidate_indices_buffer=buffers[1],
        candidate_lengths_buffer=buffers[2],
        topk_lengths_buffer=buffers[3],
        _run_replay_layers=lambda hidden, optional, positions: (hidden,),
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=None,
        lora_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    replay = replay_mod.make_decoder_replay(model, config)
    assert replay is not None
    replay.rows = torch.tensor([4, 5])
    replay.num_actual_rows = 2
    replay.context_factory = nullcontext
    replay(torch.arange(6), None, torch.arange(6))
    for buffer, offset in zip(buffers, (0, 10, 20, 30)):
        assert buffer[:2].tolist() == [offset + 4, offset + 5]


def test_cut_layer_trim_writes_full_batch_before_replay():
    events: list[str | tuple[str, object]] = []

    class Context:
        def __enter__(self):
            events.append("replay_context")

        def __exit__(self, *args):
            return False

    def write_batch_kv(hidden, mix, positions, input_ids):
        events.append(("write_kv", positions.tolist()))

    def run_layers(hidden, mix, positions, input_ids):
        events.append(("replay", positions.tolist()))
        return hidden + 1, mix

    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [], write_batch_kv=write_batch_kv)
    replay.rows = torch.tensor([2, 3])
    replay.num_actual_rows = 2
    replay.context_factory = Context
    hidden = torch.zeros(4, 1)
    replay(hidden, hidden, torch.arange(4), torch.arange(4))

    assert events == [("write_kv", [0, 1, 2, 3]), "replay_context", ("replay", [2, 3])]


@pytest.mark.parametrize("owner", [True, False])
def test_pcp_cut_replay_passes_full_cache_source_and_compact_queries(monkeypatch, owner):
    hidden = torch.arange(6, dtype=torch.float32).reshape(6, 1)
    full_metadata = {"swa": object()}
    cut_inputs = (hidden + 10, MHCMixes(hidden + 20, hidden + 30, hidden + 40))
    events = []
    handoff = object()

    def prepare_attention(states, pre_mix):
        assert states is hidden and pre_mix is hidden
        events.append("prepare")
        return cut_inputs

    @contextmanager
    def replay_context():
        events.append("context")
        yield

    def run_cut(positions, states, mix, scaling, *, input_ids, next_layer, mhc_state, cache_source):
        events.append("cut")
        assert next_layer is run_follower
        assert cache_source.hidden_states is cut_inputs[0]
        assert cache_source.metadata_by_prefix is full_metadata
        expected = hidden[-2:] if owner else torch.zeros_like(hidden[-2:])
        torch.testing.assert_close(states, expected)
        x, mixes = mhc_state.attention_inputs
        assert isinstance(mixes, MHCMixes)
        for compact, original in zip((x, *mixes), (cut_inputs[0], *cut_inputs[1]), strict=True):
            torch.testing.assert_close(compact, original[-2:] if owner else torch.zeros_like(expected))
        mhc_state.attention_inputs = handoff
        return states, mix

    def run_follower(positions, states, mix, scaling, *, input_ids, next_layer, mhc_state, cache_source):
        events.append("follower")
        assert next_layer is None
        assert cache_source is None
        assert mhc_state.attention_inputs is handoff
        return states, mix

    run_cut.layer_idx = 0
    run_follower.layer_idx = 1
    model = SimpleNamespace(
        layers=[run_cut, run_follower], decoder_replay_start=0, end_layer=2, aux_hidden_state_layers=()
    )
    run_layers = partial(DeepseekV41Model._run_replay_layers, model)
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata=full_metadata))
    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [], prepare_cut_attention_inputs=prepare_attention)
    replay.rows = torch.tensor([4, 5], dtype=torch.int64) if owner else torch.empty(0, dtype=torch.int64)
    replay.num_actual_rows = replay.rows.numel()
    replay.num_padded_rows = 2
    replay.context_factory = replay_context

    replay(hidden, hidden, torch.arange(6), torch.arange(6))
    assert events == ["prepare", "context", "cut", "follower"]


@pytest.mark.parametrize(
    ("pcp_size", "ratio", "connector"), [(1, 2, False), (2, 1, False), (2, 2, False), (2, 1, True)]
)
def test_factory_trims_cut_source_outputs_that_replay_regenerates(pcp_size, ratio, connector):
    cut_writer = lambda *states: None
    first_swa_prefix = "model.layers.1.self_attn.swa_cache"
    buffers = [torch.empty(8, 2) for _ in range(4)]
    model = SimpleNamespace(
        config=SimpleNamespace(
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
            candidate_source_layer_id=1,
            compress_ratios=[0, ratio, 1, 1],
            engram_layer_ids=[],
            sliding_window=2,
        ),
        end_layer=4,
        use_sequence_parallel=False,
        layers=[
            SimpleNamespace(),
            SimpleNamespace(
                write_kv=cut_writer,
                _prepare_attention_input=lambda *_: None,
                self_attn=SimpleNamespace(v41_impl=SimpleNamespace(swa_prefix=first_swa_prefix)),
            ),
            SimpleNamespace(),
            SimpleNamespace(),
        ],
        topk_indices_buffer=buffers[0],
        candidate_indices_buffer=buffers[1],
        candidate_lengths_buffer=buffers[2],
        topk_lengths_buffer=buffers[3],
        _run_replay_layers=lambda *states: states,
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp_size,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        kv_transfer_config=object() if connector else None,
        speculative_config=None,
        lora_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )

    replay = replay_mod.make_decoder_replay(model, config)

    assert replay is not None
    if pcp_size > 1 and (ratio != 1 or connector):
        assert model.decoder_replay_start == 2
        assert replay.prepare_cut_attention_inputs is None
        return
    assert model.decoder_replay_start == 1
    assert replay.first_swa_prefix == first_swa_prefix
    assert replay.row_buffers == []
    if pcp_size > 1:
        assert replay.write_batch_kv is None
        assert replay.prepare_cut_attention_inputs is model.layers[1]._prepare_attention_input
    else:
        assert replay.write_batch_kv is cut_writer
        assert replay.first_swa_plan_ratios == (2,)
        assert replay.smla_plan_ratios == (1,)


def test_replay_scatter_preserves_row_zero_with_padding(monkeypatch):
    buffer = torch.arange(6).reshape(6, 1)
    hidden = torch.arange(6, dtype=torch.float32).reshape(6, 1)
    replay = replay_mod.AscendDecoderReplayLayers(
        2, lambda hidden, mix, positions, ids: (hidden + 10, mix, hidden + 20), [buffer]
    )
    replay.rows = torch.tensor([0, 4, 5, 0])
    replay.num_actual_rows = 3
    replay.context_factory = nullcontext
    output, mix, aux = replay(hidden, hidden, torch.arange(6), None)
    assert output[:, 0].tolist() == [10, 0, 0, 0, 14, 15]
    assert aux[:, 0].tolist() == [20, 0, 0, 0, 24, 25]
    assert mix[:, 0].tolist() == [0, 0, 0, 0, 4, 5]
    assert buffer[:4, 0].tolist() == [0, 4, 5, 0]


def test_pcp_replay_empty_owner_runs_padded_rows_without_scattering(monkeypatch):
    buffer = torch.arange(4).reshape(4, 1)

    def run_layers(hidden, mix, positions):
        assert hidden.shape[0] == 2
        assert not hidden.count_nonzero()
        assert not mix.count_nonzero()
        assert not positions.count_nonzero()
        return hidden + 1, mix

    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [buffer])
    replay.rows = torch.empty(0, dtype=torch.int64)
    replay.num_actual_rows = 0
    replay.num_padded_rows = 2
    replay.context_factory = nullcontext
    hidden, mix = replay(torch.arange(4).float().reshape(4, 1), torch.ones(4, 1), torch.arange(4))
    assert not hidden.count_nonzero()
    assert not mix.count_nonzero()
    assert buffer[:2, 0].tolist() == [0, 0]


def test_replay_without_rows_keeps_inputs():
    hidden = torch.arange(6)
    replay = replay_mod.AscendDecoderReplayLayers(2, lambda *states: states, [])
    assert replay(hidden, None) == (hidden, None)


def test_untrimmed_replica_enters_decoder_context_without_gathering():
    entered = []

    @contextmanager
    def decoder_context():
        entered.append(True)
        yield
        entered.append(False)

    hidden = torch.arange(6)

    def run_layers(*states):
        assert entered == [True]
        assert states[0] is hidden
        return states

    buffer = torch.arange(6)
    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [buffer])
    replay.context_factory = decoder_context
    assert replay(hidden, None) == (hidden, None)
    assert entered == [True, False]
    assert torch.equal(buffer, torch.arange(6))


@pytest.mark.parametrize(
    "num_layers,replay_start,selected",
    [(3, start, selected) for start in (0, 1, 2) for selected in ((), (0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2))]
    + [(40, start, (37, 38, 39)) for start in (37, 38, 39)],
)
@pytest.mark.parametrize("compacted", [False, True])
def test_model_replays_only_layers_after_kv_sources(monkeypatch, num_layers, replay_start, selected, compacted):
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    seen = []

    class Layer:
        engram = None

        def __init__(self, index):
            self.layer_idx = index

        def __call__(self, positions, hidden, mix, unused, input_ids, image_mask=None, **kwargs):
            seen.append((self.layer_idx, positions.tolist()))
            return hidden + 1, mix

        def write_kv(self, hidden, mix, positions, input_ids):
            seen.append((f"write_kv_{self.layer_idx}", positions.tolist()))

        @staticmethod
        def hc_collapse(hidden, mix):
            return hidden.mean(dim=1)

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.hc_mult = 1
    model.use_sequence_parallel = False
    model._mtp_hidden_buffer = None
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.layers = [Layer(i) for i in range(num_layers)]
    model.norm = lambda hidden: hidden
    model.end_layer = num_layers
    model.start_layer = 0
    model.needs_moe_input_ids = False
    model.decoder_replay_start = replay_start
    model.aux_hidden_state_layers = selected
    model.decoder_replay_layer_name = "decoder_replay"
    replay = replay_mod.AscendDecoderReplayLayers(
        2, model._run_replay_layers, [], write_batch_kv=model.layers[replay_start].write_kv
    )
    replay.rows = torch.tensor([2, 3]) if compacted else None
    replay.num_actual_rows = 2
    replay.context_factory = nullcontext
    model.decoder_replay_layers = replay

    context = SimpleNamespace(no_compile_layers={model.decoder_replay_layer_name: replay})
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        torch.ops.vllm, "dsv41_decoder_replay_forward", replay_mod.dsv41_decoder_replay_forward, raising=False
    )
    result = DeepseekV41Model.forward(
        model,
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 1),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )
    output, aux = result if selected else (result, [])
    all_rows = [0, 1, 2, 3]
    if compacted:
        expected: list[tuple[int | str, list[int]]] = [(i, all_rows) for i in range(replay_start)]
        expected += [(f"write_kv_{replay_start}", all_rows)]
        expected += [(i, [2, 3]) for i in range(replay_start, num_layers)]
    else:
        expected = [(i, all_rows) for i in range(num_layers)]
    assert seen == expected
    assert output[:, 0].tolist() == ([0, 0, num_layers + 1, num_layers + 1] if compacted else [num_layers + 1] * 4)
    assert len(aux) == len(selected)
    for actual, index in zip(aux, selected):
        values = [1 + index] * 4
        if compacted and index >= replay_start:
            values[:2] = [0, 0]
        assert actual[:, 0].tolist() == values

    # In particular, an ID equal to replay_start belongs to the replay suffix.
    # Compare its active rows directly with regular forward on the same input.
    model.decoder_replay_layers = None
    regular = model.forward(
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 1),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )
    regular_aux = regular[1] if selected else []
    for actual, reference, index in zip(aux, regular_aux, selected):
        rows = slice(2, None) if compacted and index >= replay_start else slice(None)
        torch.testing.assert_close(actual[rows], reference[rows])


@pytest.mark.parametrize("num_late_aux", [0, 3])
def test_skip_decoder_writes_cut_kv_and_zeros_late_aux(monkeypatch, num_late_aux):
    written: list[list[int]] = []
    replay = replay_mod.AscendDecoderReplayLayers(
        2,
        lambda *_: pytest.fail("decoder layers must not run when skip_decoder is True"),
        [],
        write_batch_kv=lambda _h, _m, pos, _ids: written.append(pos.tolist()),
    )
    replay.skip_decoder = True
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={"r": replay}))
    hidden, pre_mix, pos = torch.ones(4, 2, 3), torch.ones(4, 2), torch.arange(4)

    out_hidden, out_mix, *late_aux = replay_mod.dsv41_decoder_replay_forward(
        hidden, pre_mix, pos, pos, num_late_aux, "r", torch.zeros(4, dtype=torch.bool)
    )

    assert written == [[0, 1, 2, 3]]
    assert out_hidden.shape == hidden.shape and out_hidden.count_nonzero() == 0
    assert out_mix.shape == pre_mix.shape and out_mix.count_nonzero() == 0
    assert len(late_aux) == num_late_aux
    assert all(t.shape == (4, 3) and t.count_nonzero() == 0 for t in late_aux)
