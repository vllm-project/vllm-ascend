# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as replay_mod
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_state import build_replay_exchange_plans
from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41LLMForCausalLM, DeepseekV41Model


def _replay_test_layers(model):
    cut = max(model.config.kv_source_layer_ids)
    topology = model_mod.build_layer_plan(
        SimpleNamespace(
            num_hidden_layers=model.end_layer,
            compress_ratios=[0] * cut + [1] * (model.end_layer - cut),
            kv_source_layer_ids=[cut],
            index_source_layer_ids=model.config.index_source_layer_ids,
            candidate_source_layer_id=model.config.candidate_source_layer_id,
            engram_layer_ids=[],
            candidate_topk_blocks=1,
            candidate_block_size=2,
            index_topk=2,
        )
    )

    layers = []
    for role in topology.layers:
        impl = SimpleNamespace(
            swa_prefix=f"layer{role.layer_idx}.swa",
            long_kv_source_prefix=f"layer{cut}.long" if role.has_long_context else None,
            index_k_source_prefix=f"layer{cut}.index" if role.has_long_context else None,
        )
        layers.append(SimpleNamespace(self_attn=SimpleNamespace(topology=topology, v41_impl=impl)))
    return layers


@pytest.mark.parametrize(("pcp_size", "prefix_caching"), [(1, True), (2, True), (2, False)])
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_decoder_replay_with_parallel_layouts(pcp_size, prefix_caching, dp_size, pp_size, sequence_parallel):
    model = SimpleNamespace(
        config=SimpleNamespace(
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0],
            candidate_source_layer_id=0,
            sliding_window=2,
            engram_layer_ids=[0],
        ),
        end_layer=3,
        decoder_replay_start=3,
        use_sequence_parallel=sequence_parallel,
        _run_replay_layers=lambda *states: states,
        topk_indices_buffer=torch.zeros(8, 2),
        candidate_indices_buffer=torch.zeros(8, 2),
        candidate_lengths_buffer=torch.zeros(8),
        topk_lengths_buffer=torch.zeros(8),
    )
    model.layers = _replay_test_layers(model)
    config = SimpleNamespace(
        use_v2_model_runner=True,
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
    if sequence_parallel and pp_size > 1:
        assert replay is None
        assert model.decoder_replay_start == model.end_layer
        return
    assert replay is not None
    assert model.decoder_replay_start == 1
    assert [id(buf) for buf in replay.row_buffers] == [
        id(model.topk_indices_buffer),
        id(model.candidate_indices_buffer),
        id(model.candidate_lengths_buffer),
        id(model.topk_lengths_buffer),
    ]


@pytest.mark.parametrize(
    ("pcp_size", "adaptive"),
    [(1, False), (2, False), (1, True)],
)
def test_sp_decoder_replay_supports_dspark(pcp_size, adaptive):
    model = SimpleNamespace(
        config=SimpleNamespace(
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0, 1],
            candidate_source_layer_id=0,
            sliding_window=128,
            engram_layer_ids=[],
        ),
        end_layer=3,
        use_sequence_parallel=True,
        _run_replay_layers=lambda *states: states,
        topk_indices_buffer=torch.empty(8, 2),
        candidate_indices_buffer=torch.empty(8, 2),
        candidate_lengths_buffer=torch.empty(8),
        topk_lengths_buffer=torch.empty(8),
    )
    model.layers = _replay_test_layers(model)
    cut = model.layers[0]
    cut.write_kv = lambda *args: None
    cut.self_attn.v41_impl = SimpleNamespace(swa_prefix="model.layers.0.self_attn.swa_cache")
    config = SimpleNamespace(
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        speculative_config=SimpleNamespace(
            draft_model_config=None, enable_adaptive_verification=adaptive, use_dspark=lambda: True
        ),
        lora_config=None,
    )
    replay = replay_mod.make_decoder_replay(model, config)
    assert replay is not None
    assert replay.sequence_parallel
    if pcp_size == 1:
        assert model.decoder_replay_start == 0
        assert replay.write_batch_kv is cut.write_kv
        assert replay.first_swa_prefix == cut.self_attn.v41_impl.swa_prefix
        assert replay.row_buffers == []
    else:
        assert model.decoder_replay_start == 1
        assert replay.write_batch_kv is None
        assert replay.pcp_tail_cache_names == {"layer1.swa", "layer2.swa", "layer0.long", "layer0.index"}
        tail = model.layers[1].self_attn.topology.layers[1:]
        assert replay.smla_compress_ratios == tuple(dict.fromkeys(role.compress_ratio for role in tail))
        assert replay.indexer_compress_ratios == {role.compress_ratio for role in tail if role.is_index_source}
        assert [id(buf) for buf in replay.row_buffers] == [
            id(model.topk_indices_buffer),
            id(model.candidate_indices_buffer),
            id(model.candidate_lengths_buffer),
            id(model.topk_lengths_buffer),
        ]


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
    assert replay.smla_compress_ratios == (1,)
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


@pytest.fixture
def replay_cpu_kernel():
    library = torch.library.Library("vllm", "IMPL", "CPU")
    library.impl("dsv41_decoder_replay_forward", replay_mod.dsv41_decoder_replay_forward)
    try:
        yield
    finally:
        library._destroy()


@pytest.fixture(params=[False, True], ids=["non_sp", "sp"])
def compiled_replay_model(monkeypatch, request, replay_cpu_kernel):
    # Dynamo initializes accelerator stream state before tracing. This fixture
    # uses only CPU tensors, even when the suite registers a mock NPU backend.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)

    class Layer(torch.nn.Module):
        engram = None

        def __init__(self, index):
            super().__init__()
            self.layer_idx = index
            self.weight = torch.nn.Parameter(torch.eye(3) * (index + 2), requires_grad=False)

        def forward(self, positions, hidden, mix, unused, input_ids, *, mhc_state=None, next_layer=None):
            return torch.nn.functional.linear(hidden, self.weight), mix + 1

        @staticmethod
        def hc_collapse(hidden, mix):
            return hidden.mean(dim=1)

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(vision_n_layers=0)
    model.hc_mult = 1
    model.use_sequence_parallel = request.param
    model._mtp_hidden_buffer = None
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.layers = torch.nn.ModuleList(Layer(i) for i in range(3))
    model.norm = torch.nn.Identity()
    model.end_layer = 3
    model.start_layer = 0
    model.decoder_replay_start = 1
    model.decoder_replay_layer_name = "decoder_replay"
    # Include the zero-based replay boundary itself in compiled coverage.
    model.aux_hidden_state_layers = (0, 1, 2)
    replay = replay_mod.AscendDecoderReplayLayers(2, model._run_replay_layers, [])
    replay.sequence_parallel = model.use_sequence_parallel
    model.decoder_replay_layers = replay
    forward_context = SimpleNamespace(no_compile_layers={model.decoder_replay_layer_name: replay})
    monkeypatch.setattr(replay_mod, "get_forward_context", lambda: forward_context)
    # One-rank SP isolates the compile dispatch. Multi-rank data movement is
    # covered separately by the real Gloo tests.
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(model_mod.envs, "VLLM_MOE_SKIP_PADDING", False)
    monkeypatch.setattr(model_mod, "sp_shard", lambda tensor: tensor.clone())
    monkeypatch.setattr(model_mod, "sp_all_gather", lambda tensor: tensor.clone())
    monkeypatch.setattr(replay_mod, "get_tp_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(torch.distributed, "all_to_all_single", lambda output, source, **kwargs: output.copy_(source))
    graphs, compiled_calls = [], []

    def backend(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    # Match vLLM's unguarded dispatch: the custom op must read runtime state
    # without relying on guards or recompilation of the surrounding graph.
    compiled = torch.compile(
        model.forward,
        backend=backend,
        fullgraph=True,
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )

    def compiled_entry(self, *args, **kwargs):
        compiled_calls.append(True)
        return compiled(*args, **kwargs)

    # Use the production outer forward with a real compiled backbone entry.
    monkeypatch.setattr(DeepseekV41Model, "__call__", compiled_entry)
    causal = SimpleNamespace(model=model, use_flashmla=False)
    embeddings = torch.arange(18, dtype=torch.float32).reshape(6, 3)

    def forward(**kwargs):
        return AscendDeepseekV41LLMForCausalLM.forward(
            causal,
            torch.arange(6),
            torch.arange(6),
            inputs_embeds=embeddings,
            engram_lookups={},
            engram_mask=torch.empty(0, dtype=torch.bool),
            **kwargs,
        )

    try:
        yield SimpleNamespace(
            model=model, replay=replay, forward=forward, graphs=graphs, calls=compiled_calls, embeddings=embeddings
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("replay_enabled", [False, True])
def test_decode_keeps_encoder_in_graph_with_opaque_replay_tail(compiled_replay_model, replay_enabled):
    case = compiled_replay_model
    if not replay_enabled:
        case.model.decoder_replay_layers = None
    output, aux = case.forward()
    torch.testing.assert_close(output, case.embeddings * 24)
    torch.testing.assert_close(aux[0], case.embeddings)
    torch.testing.assert_close(aux[1], case.embeddings * 2)
    torch.testing.assert_close(aux[2], case.embeddings * 6)
    assert len(case.graphs) == 1
    # The prefix stays visible to FX; only the decoder tail is opaque when
    # bounded replay is enabled, matching the existing non-SP implementation.
    linears = [node for node in case.graphs[0].graph.nodes if node.target == torch.nn.functional.linear]
    replay_ops = [node for node in case.graphs[0].graph.nodes if "dsv41_decoder_replay_forward" in str(node.target)]
    assert len(linears) == (case.model.decoder_replay_start if replay_enabled else len(case.model.layers))
    assert len(replay_ops) == int(replay_enabled)


def test_capture_engram_inputs_keep_compiled_entry(compiled_replay_model):
    case = compiled_replay_model
    entered = []

    @contextmanager
    def captured_engram_inputs(ids, positions, lookback, offsets, valid_tokens):
        entered.append((offsets.tolist(), valid_tokens.item()))
        yield {"engram_lookups": {}, "engram_mask": torch.empty(0, dtype=torch.bool)}

    case.model.captured_engram_inputs = captured_engram_inputs
    output, _ = case.forward(engram_query_start_loc=torch.tensor([0, 6]), engram_valid_token_count=torch.tensor(6))
    torch.testing.assert_close(output, case.embeddings * 24)
    assert entered == [([0, 6], 6)]
    assert len(case.calls) == 1
    assert sum(node.target == torch.nn.functional.linear for node in case.graphs[0].graph.nodes) == 1


def test_compiled_entry_reads_each_replay_plan_and_peer_context(compiled_replay_model):
    case = compiled_replay_model
    case.forward()  # compile ordinary warmup/decode with no replay plan
    contexts = []

    @contextmanager
    def decoder_context():
        contexts.append("enter")
        try:
            yield
        finally:
            contexts.append("exit")

    for call_count, (offsets, kept, rows) in enumerate(
        (([0, 6], [2], [4, 5]), ([0, 1, 6], [1, 2], [0, 4, 5])), start=2
    ):
        case.replay.rows = torch.tensor(rows)
        case.replay.num_actual_rows = len(rows)
        case.replay.context_factory = decoder_context
        if case.model.use_sequence_parallel:
            case.replay.exchange_plans = build_replay_exchange_plans(
                np.array(offsets), np.insert(np.cumsum(kept), 0, 0), 6, len(rows), 1, 0, case.replay.rows, None
            )
            case.replay.sp_replay_positions = torch.tensor(rows)
            case.replay.sp_replay_input_ids = torch.tensor(rows)
        output, aux = case.forward()
        expected = torch.zeros_like(case.embeddings)
        expected[rows] = case.embeddings[rows] * 24
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(aux[0], case.embeddings)
        torch.testing.assert_close(aux[1], expected / 12)
        torch.testing.assert_close(aux[2], expected / 4)
        assert len(case.calls) == call_count
        assert len(case.graphs) == 1
    assert contexts == ["enter", "exit", "enter", "exit"]

    # An untrimmed DP peer must enter its decoder context too, even without
    # local rows to compact. The same compiled prefix enters the custom op,
    # which resolves the current context rather than the warmup metadata.
    case.replay.rows = None
    case.replay.exchange_plans = ()
    case.replay.sp_replay_input_ids = None
    output, _ = case.forward()
    torch.testing.assert_close(output, case.embeddings * 24)
    assert len(case.calls) == 4
    assert contexts[-2:] == ["enter", "exit"]

    # prepare() clears this context for the next ordinary decode/capture.
    case.replay.context_factory = None
    output, _ = case.forward()
    torch.testing.assert_close(output, case.embeddings * 24)
    assert len(case.calls) == 5
    assert len(case.graphs) == 1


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
