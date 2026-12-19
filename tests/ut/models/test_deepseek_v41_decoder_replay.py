# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as replay_mod
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model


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


def test_factory_trims_cut_source_outputs_that_replay_regenerates():
    cut_writer = lambda *states: None
    first_swa_prefix = "model.layers.1.self_attn.swa_cache"
    buffers = [torch.empty(8, 2) for _ in range(4)]
    model = SimpleNamespace(
        config=SimpleNamespace(
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
            candidate_source_layer_id=1,
            compress_ratios=[0, 2, 1, 1],
            engram_layer_ids=[],
            sliding_window=2,
        ),
        end_layer=4,
        use_sequence_parallel=False,
        layers=[
            SimpleNamespace(),
            SimpleNamespace(
                write_kv=cut_writer,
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
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        speculative_config=None,
        lora_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )

    replay = replay_mod.make_decoder_replay(model, config)

    assert replay is not None
    assert model.decoder_replay_start == 1
    assert replay.write_batch_kv is cut_writer
    assert replay.first_swa_prefix == first_swa_prefix
    assert replay.first_swa_plan_ratios == (2,)
    assert replay.smla_plan_ratios == (1,)
    assert replay.row_buffers == []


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


def test_piecewise_replay_batch_follows_the_graph_token_count(monkeypatch):
    graph_tokens = [2048]
    replay = replay_mod.AscendDecoderReplayLayers(2, lambda *states: states, [])
    monkeypatch.setattr(replay_mod, "in_piecewise_cudagraph", lambda: True)
    monkeypatch.setattr(
        replay_mod,
        "get_forward_context",
        lambda: SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=graph_tokens[0])),
    )

    # Capture and replay agree on the graph's size, not on the live replay batch.
    replay.trim_threshold = 768
    assert replay.uses_replay_batch()
    graph_tokens[0] = 512
    assert not replay.uses_replay_batch()
    replay.trim_threshold = None
    assert not replay.uses_replay_batch()

    # Outside a graph the answer follows the replay batch the model state set.
    monkeypatch.setattr(replay_mod, "in_piecewise_cudagraph", lambda: False)
    assert not replay.uses_replay_batch()
    replay.rows = torch.tensor([0, 1])
    assert replay.uses_replay_batch()


def test_piecewise_break_writes_fixed_output_buffers():
    def run_layers(hidden, pre_mix, positions, input_ids):
        return hidden + 1, pre_mix + 2

    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [])
    replay.context_factory = nullcontext
    hidden = torch.arange(8).float().reshape(4, 2)
    pre_mix = torch.zeros(4, 1)
    positions = torch.arange(4)

    replay.rows = torch.tensor([2, 3])
    replay.num_actual_rows = 2
    first = replay._run_in_graph_break(hidden, pre_mix, positions, None)
    addresses = [out.data_ptr() for out in first]
    torch.testing.assert_close(first[0], torch.tensor([[0.0, 0.0], [0.0, 0.0], [5.0, 6.0], [7.0, 8.0]]))
    torch.testing.assert_close(first[1], torch.tensor([[0.0], [0.0], [2.0], [2.0]]))

    # A second step reuses the same buffers: the next graph segment reads them.
    replay.rows = torch.tensor([0, 1])
    second = replay._run_in_graph_break(hidden, pre_mix, positions, None)
    assert [out.data_ptr() for out in second] == addresses
    torch.testing.assert_close(second[0], torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]))


def _piecewise_replay_inputs(breakable: bool):
    model = SimpleNamespace(
        config=SimpleNamespace(kv_source_layer_ids=[0], sliding_window=2, engram_layer_ids=[]),
        end_layer=3,
        decoder_replay_start=3,
        use_sequence_parallel=False,
        _run_replay_layers=lambda *states: states,
        topk_indices_buffer=torch.zeros(8, 2),
        candidate_indices_buffer=torch.zeros(8, 2),
        candidate_lengths_buffer=torch.zeros(8),
        topk_lengths_buffer=torch.zeros(8),
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            use_breakable_cudagraph=breakable,
        ),
        speculative_config=None,
        lora_config=None,
    )
    return model, config


@pytest.mark.parametrize(("breakable", "kept"), [(True, True), (False, False)])
def test_piecewise_replay_needs_breakable_capture(breakable, kept):
    model, config = _piecewise_replay_inputs(breakable)
    replay = replay_mod.make_decoder_replay(model, config)
    assert (replay is not None) is kept


@pytest.mark.parametrize(("pcp_size", "expected"), [(1, 768), (2, None)])
def test_trim_threshold_gate_excludes_prefill_context_parallelism(pcp_size, expected):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(
        model=SimpleNamespace(requires_raw_input_tokens=True),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_decoder_replay=True,
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                decoder_replay_trim_threshold=768,
                max_cudagraph_capture_size=512,
                decoder_replay_cudagraph_capture_sizes=[],
            ),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=pcp_size,
                data_parallel_size=1,
            ),
            lora_config=None,
            model_config=SimpleNamespace(enable_prompt_embeds=False),
        ),
    )
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


def _gate_state(**overrides):
    state = SimpleNamespace(
        max_num_reqs=16,
        model=SimpleNamespace(requires_raw_input_tokens=True),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_decoder_replay=True,
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                decoder_replay_trim_threshold=768,
                max_cudagraph_capture_size=512,
                decoder_replay_cudagraph_capture_sizes=[],
            ),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                data_parallel_size=1,
                tensor_parallel_size=8,
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
            lora_config=None,
            model_config=SimpleNamespace(enable_prompt_embeds=False),
        ),
    )
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


@pytest.mark.parametrize(
    ("enable_ep", "comm_type", "expected"),
    [
        (False, None, 768),
        # DP=1 does not mean there is no EP MoE; the selector decides.
        (True, "MC2", 768),
        (True, "ALLGATHER", 768),
        (True, "ALLTOALL", None),
        (True, None, None),
    ],
)
def test_trim_threshold_gate_expert_parallel_checks_selected_comm_method(monkeypatch, enable_ep, comm_type, expected):
    from vllm_ascend.ascend_forward_context import MoECommType
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    monkeypatch.setattr(
        "vllm_ascend.ascend_forward_context.select_moe_comm_method",
        lambda width, config: None if comm_type is None else MoECommType[comm_type],
    )
    state = _gate_state()
    state.vllm_config.parallel_config.enable_expert_parallel = enable_ep
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


@pytest.mark.parametrize(("capturable", "expected"), [(True, 768), (False, None)])
def test_trim_threshold_gate_requires_capturable_engram_lookups(capturable, expected):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    inner = SimpleNamespace(has_engram=True, can_capture_engram_producer=lambda: capturable)
    state = _gate_state(model=SimpleNamespace(model=inner, requires_raw_input_tokens=True))
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


def test_trim_threshold_gate_reads_engram_state_from_the_inner_model():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    # The outer CausalLM wrapper has no `has_engram` attribute; a missing read
    # would silently treat an uncapturable Engram producer as capturable.
    inner = SimpleNamespace(has_engram=True, can_capture_engram_producer=lambda: False)
    state = _gate_state(
        model=SimpleNamespace(
            model=inner,
            supports_engram_graph_producer=False,
            requires_raw_input_tokens=True,
        )
    )
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold is None


@pytest.mark.parametrize(("dp_size", "expected"), [(1, 768), (2, None)])
def test_trim_threshold_gate_excludes_data_parallelism(dp_size, expected):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(
        model=SimpleNamespace(requires_raw_input_tokens=True),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_decoder_replay=True,
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                decoder_replay_trim_threshold=768,
                max_cudagraph_capture_size=512,
                decoder_replay_cudagraph_capture_sizes=[],
            ),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                data_parallel_size=dp_size,
            ),
            lora_config=None,
            model_config=SimpleNamespace(enable_prompt_embeds=False),
        ),
    )
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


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


def test_capture_inner_cudagraphs_needs_a_replay_state():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    assert AscendModelState.capture_inner_cudagraphs(SimpleNamespace(), None, None, None, None, None) is None


def test_capture_inner_cudagraphs_skips_without_trim_threshold():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(decoder_replay_state=SimpleNamespace(layers=SimpleNamespace(trim_threshold=None)))

    assert AscendModelState.capture_inner_cudagraphs(state, None, None, None, None, None) is None


def test_trim_threshold_must_exceed_the_replay_window():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(
        model=SimpleNamespace(requires_raw_input_tokens=True),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_decoder_replay=True,
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                decoder_replay_trim_threshold=64,
            ),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                data_parallel_size=1,
                tensor_parallel_size=8,
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
            lora_config=None,
            model_config=SimpleNamespace(enable_prompt_embeds=False),
        ),
    )
    layers = SimpleNamespace(window=128, trim_threshold=None)

    with pytest.raises(ValueError, match="must exceed the replay window"):
        AscendModelState._initialize_replay_trim_threshold(state, layers)


def test_piecewise_break_skips_at_replay_time():
    calls = []

    def run_layers(hidden, pre_mix, positions, input_ids):
        calls.append(1)
        return hidden + 1, pre_mix + 2

    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [])
    replay.context_factory = nullcontext
    hidden = torch.arange(8).float().reshape(4, 2)
    pre_mix = torch.zeros(4, 1)
    positions = torch.arange(4)
    replay.rows = torch.tensor([2, 3])
    replay.num_actual_rows = 2
    first = replay._run_in_graph_break(hidden, pre_mix, positions, None)
    addresses = [out.data_ptr() for out in first]
    assert len(calls) == 1

    # The break is an eager callable replayed every step: a skip decided at
    # replay time must not fall through into _run_replay.
    replay.skip_decoder = True
    second = replay._run_in_graph_break(hidden, pre_mix, positions, None)

    assert len(calls) == 1
    assert [out.data_ptr() for out in second] == addresses
    torch.testing.assert_close(second[0], torch.zeros(4, 2))
    torch.testing.assert_close(second[1], torch.zeros(4, 1))


def test_capture_inner_cudagraphs_skips_when_no_graph_reaches_the_threshold(monkeypatch):
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(
        decoder_replay_state=SimpleNamespace(layers=SimpleNamespace(trim_threshold=768, window=128)),
        max_num_reqs=16,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                max_cudagraph_capture_size=512,
                decoder_replay_cudagraph_capture_sizes=None,
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
            parallel_config=SimpleNamespace(tensor_parallel_size=8, use_sequence_parallel_moe=False),
        ),
    )
    manager = SimpleNamespace()
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph.DecoderReplayAclGraphManager",
        manager,
    )

    AscendModelState.capture_inner_cudagraphs(state, None, None, None, None, None)

    assert not hasattr(state.decoder_replay_state, "graphs")


def test_capture_inner_cudagraphs_keeps_graphs_for_steps_beyond_the_capture_range(monkeypatch):
    from unittest.mock import Mock

    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(
        decoder_replay_state=SimpleNamespace(layers=SimpleNamespace(trim_threshold=768, window=128)),
        max_num_reqs=16,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                max_cudagraph_capture_size=512,
                decoder_replay_cudagraph_capture_sizes=None,
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
            parallel_config=SimpleNamespace(tensor_parallel_size=8, use_sequence_parallel_moe=False),
        ),
    )
    manager_class = Mock()
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph.DecoderReplayAclGraphManager",
        manager_class,
    )

    AscendModelState.capture_inner_cudagraphs(
        state,
        SimpleNamespace(input_ids=torch.zeros(1, dtype=torch.int32)),
        None,
        None,
        None,
        None,
    )

    manager_class.assert_called_once()
    assert state.decoder_replay_state.graphs is manager_class.return_value


def test_trim_threshold_gate_requires_raw_input_tokens():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    # Without the declaration the runner may pass input_ids=None (e.g. non-first
    # PP ranks); the replay graph's fixed input_ids buffer must not stand in.
    for model in (SimpleNamespace(requires_raw_input_tokens=False), SimpleNamespace()):
        state = _gate_state(model=model)
        layers = SimpleNamespace(window=128, trim_threshold=None)

        AscendModelState._initialize_replay_trim_threshold(state, layers)

        assert layers.trim_threshold is None


def test_replay_graph_is_not_used_without_input_ids():
    from unittest.mock import Mock

    calls = []

    def run_layers(hidden, pre_mix, positions, input_ids):
        calls.append(input_ids)
        return hidden + 1, pre_mix + 2

    replay = replay_mod.AscendDecoderReplayLayers(2, run_layers, [])
    replay.context_factory = nullcontext
    replay.rows = torch.tensor([0, 1])
    replay.num_actual_rows = 2
    replay.num_padded_rows = 2
    replay.run_graph = Mock()
    hidden = torch.zeros(2, 2)
    pre_mix = torch.zeros(2, 1)
    positions = torch.arange(2)

    outputs = replay._run_replay((hidden, pre_mix, positions, None))

    replay.run_graph.assert_not_called()
    assert calls == [None]
    torch.testing.assert_close(outputs[0], torch.ones(2, 2))


@pytest.mark.parametrize(
    ("vision_n_layers", "mega", "expected"),
    [(0, True, False), (2, False, False), (2, True, True)],
)
def test_make_decoder_replay_flags_the_image_token_mask(monkeypatch, vision_n_layers, mega, expected):
    import vllm_ascend.ascend_config as ascend_config

    model, config = _piecewise_replay_inputs(True)
    model.config.vision_n_layers = vision_n_layers
    monkeypatch.setattr(ascend_config, "is_deepgemm_mega_moe_requested", lambda vllm_config=None: mega)

    replay = replay_mod.make_decoder_replay(model, config)

    assert replay is not None
    assert replay.image_token_mask_replay is expected


def test_capture_inner_cudagraphs_skips_when_the_tail_takes_an_image_token_mask(monkeypatch):
    from unittest.mock import Mock

    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = SimpleNamespace(
        decoder_replay_state=SimpleNamespace(
            layers=SimpleNamespace(trim_threshold=768, window=128, image_token_mask_replay=True)
        ),
        max_num_reqs=16,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_breakable_cudagraph=True,
                max_cudagraph_capture_size=512,
                decoder_replay_cudagraph_capture_sizes=None,
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
            parallel_config=SimpleNamespace(tensor_parallel_size=8, use_sequence_parallel_moe=False),
        ),
    )
    manager = Mock()
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph.DecoderReplayAclGraphManager",
        manager,
    )

    AscendModelState.capture_inner_cudagraphs(state, None, None, None, None, None)

    manager.assert_not_called()
    assert not hasattr(state.decoder_replay_state, "graphs")


def test_trim_threshold_gate_excludes_the_image_token_mask_replay():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = _gate_state()
    layers = SimpleNamespace(window=128, trim_threshold=None, image_token_mask_replay=True)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold is None


def test_trim_threshold_gate_respects_cudagraph_decoder_replay():
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    state = _gate_state()
    state.vllm_config.compilation_config.cudagraph_decoder_replay = False
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold is None


def test_graph_uses_replay_batch_starts_at_the_threshold():
    replay = replay_mod.AscendDecoderReplayLayers(2, lambda *states: states, [])

    assert not replay.graph_uses_replay_batch(8)

    replay.trim_threshold = 8

    assert not replay.graph_uses_replay_batch(7)
    assert replay.graph_uses_replay_batch(8)


@pytest.mark.parametrize(
    ("max_prefill", "prefill_sizes", "max_batch", "threshold", "expected"),
    [
        (256, [128, 256], 512, 768, True),
        (512, [128, 256, 512], 512, 768, False),
        (1024, [128, 256, 512, 1024], 1024, 768, True),
        (768, [128, 256, 512, 768], 768, 768, True),
        (0, [], 512, 768, True),
        (None, [], 512, 768, True),
    ],
)
def test_capture_inner_cudagraphs_uses_the_prefill_capture_range(
    monkeypatch, max_prefill, prefill_sizes, max_batch, threshold, expected
):
    from unittest.mock import Mock

    from vllm_ascend.worker.v2.model_states.default import AscendModelState

    # Decode uses FULL graphs (up to 512) while prefill uses PIECEWISE graphs
    # (up to max_prefill). A prefill beyond the prefill range runs eagerly and
    # can still use the replay graphs.
    compilation = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        use_breakable_cudagraph=True,
        max_cudagraph_capture_size=max(512, max_prefill or 0),
        max_prefill_cudagraph_capture_tokens=max_prefill,
        prefill_cudagraph_capture_token_sizes=prefill_sizes,
        decoder_replay_cudagraph_capture_sizes=None,
    )
    state = SimpleNamespace(
        decoder_replay_state=SimpleNamespace(layers=SimpleNamespace(trim_threshold=threshold, window=128)),
        max_num_reqs=16,
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            compilation_config=compilation,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batch),
            parallel_config=SimpleNamespace(tensor_parallel_size=8, use_sequence_parallel_moe=False),
        ),
    )
    manager_class = Mock()
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph.DecoderReplayAclGraphManager",
        manager_class,
    )

    AscendModelState.capture_inner_cudagraphs(
        state,
        SimpleNamespace(input_ids=torch.zeros(1, dtype=torch.int32)),
        None,
        None,
        None,
        None,
    )

    if expected:
        manager_class.assert_called_once()
        assert state.decoder_replay_state.graphs is manager_class.return_value
    else:
        manager_class.assert_not_called()
        assert not hasattr(state.decoder_replay_state, "graphs")
