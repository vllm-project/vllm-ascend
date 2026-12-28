# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode, KVTransferConfig

import vllm_ascend.ascend_config as ascend_config
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as replay_mod
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model, MHCMixes
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def _pool_transfer(role="kv_producer", pool_layerwise=True):
    connectors = [
        {
            "kv_connector": name,
            "kv_role": role,
            "kv_connector_extra_config": {"use_layerwise": use_layerwise},
        }
        for name, use_layerwise in (("MooncakeConnectorV2", True), ("AscendStoreConnector", pool_layerwise))
    ]
    return KVTransferConfig(
        kv_connector="MultiConnector", kv_role="kv_both", kv_connector_extra_config={"connectors": connectors}
    )


def _replay_layout(pcp_size, dcp_size, prefix_caching, dp_size, pp_size, sequence_parallel):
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
            tensor_parallel_size=1,
            decode_context_parallel_size=dcp_size,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE if dcp_size > 1 else CUDAGraphMode.FULL_DECODE_ONLY
        ),
        speculative_config=None,
        lora_config=None,
    )
    return model, config


@pytest.mark.parametrize(("pcp_size", "prefix_caching"), [(1, True), (2, True), (2, False)])
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_decoder_replay_with_parallel_layouts(pcp_size, prefix_caching, dp_size, pp_size, sequence_parallel):
    model, config = _replay_layout(pcp_size, 1, prefix_caching, dp_size, pp_size, sequence_parallel)
    replay = replay_mod.make_decoder_replay(model, config)
    if sequence_parallel:
        assert replay is None
        assert model.decoder_replay_start == model.end_layer
        return
    assert replay is not None
    assert model.decoder_replay_start == 1


def test_decoder_replay_detects_early_aux_at_capture_time():
    model, config = _replay_layout(1, 1, False, 1, 1, False)
    model.aux_hidden_state_layers = (0,)
    replay = replay_mod.make_decoder_replay(model, config)

    assert replay is not None
    assert replay.has_early_aux()

    # Aux selection is set after model construction; the predicate must read it
    # at capture time rather than caching the initial value.
    model.aux_hidden_state_layers = (1,)
    assert not replay.has_early_aux()


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({}, None),
        ({"tensor_parallel_size": 2}, "TP=1"),
        ({"pipeline_parallel_size": 2}, "PP=1"),
        ({"prefill_context_parallel_size": 4}, "PCP=DCP"),
        ({"pool_only": True}, "pure P-to-D producer"),
        ({"role": "kv_consumer"}, "pure P-to-D producer"),
        ({"role": "kv_both"}, "pure P-to-D producer"),
        ({"pool_layerwise": False}, "layerwise KV pooling"),
        ({"eager": False}, "enforce_eager"),
        ({"sequence_parallel": True}, "sequence parallelism"),
        ({"use_ubatching": True}, "microbatching"),
    ],
)
def test_decoder_replay_dcp_producer(overrides, reason, monkeypatch):
    model, config = _replay_layout(2, 2, False, 2, 1, overrides.get("sequence_parallel", False))
    for key in ("tensor_parallel_size", "pipeline_parallel_size", "prefill_context_parallel_size", "use_ubatching"):
        if key in overrides:
            setattr(config.parallel_config, key, overrides[key])
    config.model_config.enforce_eager = overrides.get("eager", True)
    config.kv_transfer_config = _pool_transfer(
        role=overrides.get("role", "kv_producer"), pool_layerwise=overrides.get("pool_layerwise", True)
    )
    if overrides.get("pool_only"):
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"use_layerwise": True},
        )
    warnings = []
    monkeypatch.setattr(replay_mod.logger, "warning_once", lambda fmt, msg: warnings.append(msg))
    replay = replay_mod.make_decoder_replay(model, config)
    if reason is None:
        assert replay is not None
        assert model.decoder_replay_start == 1
    else:
        assert replay is None
        assert model.decoder_replay_start == model.end_layer
        assert reason in warnings[0]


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


def _make_replay_model(monkeypatch, num_layers, replay_start, selected, compacted, cross_layer_fusion=False):
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    seen = []
    fused_layers = []

    class Layer:
        engram = None

        def __init__(self, index):
            self.layer_idx = index

        fuse = cross_layer_fusion

        def __call__(self, positions, hidden, mix, unused, input_ids, image_mask=None, *, next_layer, mhc_state):
            seen.append((self.layer_idx, positions.tolist()))
            if mhc_state.attention_inputs is not None:
                fused_layers.append(self.layer_idx)
            hidden = hidden + 1
            mhc_state.attention_inputs = (
                (hidden, MHCMixes(mix, mix, mix)) if next_layer is not None and next_layer.fuse else None
            )
            return hidden, mix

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
    replay = replay_mod.AscendDecoderReplayLayers(
        2, model._run_replay_layers, [], write_batch_kv=model.layers[replay_start].write_kv
    )
    replay.rows = torch.tensor([2, 3]) if compacted else None
    replay.num_actual_rows = 2
    replay.context_factory = nullcontext
    model.decoder_replay_layers = replay

    return model, seen, fused_layers


def _forward_replay_model(model):
    return model.forward(
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 1),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )


def test_replay_checks_auxiliary_output_count(monkeypatch):
    model, _, _ = _make_replay_model(monkeypatch, 1, 0, (0,), False)
    model.decoder_replay_layers.run_layers = lambda hidden, mix, positions, input_ids: (hidden, mix)
    with pytest.raises(RuntimeError, match="returned 0 auxiliary outputs, expected 1"):
        _forward_replay_model(model)


def test_replay_compacts_image_mask_with_input_ids(monkeypatch):
    model, _, _ = _make_replay_model(monkeypatch, 1, 0, (), True)
    model.needs_moe_input_ids = True
    mask = torch.tensor([False, True, True, False])
    monkeypatch.setattr(model_mod, "prepare_mega_gate_image_mask", lambda ids, config: mask)

    def run_layers(hidden, mix, positions, input_ids, image_token_mask):
        assert input_ids.tolist() == [2, 3]
        assert image_token_mask.tolist() == [True, False]
        return hidden, mix

    model.decoder_replay_layers.run_layers = run_layers
    _forward_replay_model(model)


@pytest.mark.parametrize(
    "num_layers,replay_start,selected",
    [(3, start, selected) for start in (0, 1, 2) for selected in ((), (0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2))]
    + [(40, start, (37, 38, 39)) for start in (37, 38, 39)],
)
@pytest.mark.parametrize("compacted", [False, True])
@pytest.mark.parametrize("cross_layer_fusion", [False, True])
def test_model_replays_only_layers_after_kv_sources(
    monkeypatch, num_layers, replay_start, selected, compacted, cross_layer_fusion
):
    model, seen, fused_layers = _make_replay_model(
        monkeypatch, num_layers, replay_start, selected, compacted, cross_layer_fusion
    )
    result = _forward_replay_model(model)
    output, aux = result if selected else (result, [])
    all_rows = [0, 1, 2, 3]
    if compacted:
        expected: list[tuple[int | str, list[int]]] = [(i, all_rows) for i in range(replay_start)]
        expected += [(f"write_kv_{replay_start}", all_rows)]
        expected += [(i, [2, 3]) for i in range(replay_start, num_layers)]
    else:
        expected = [(i, all_rows) for i in range(num_layers)]
    assert seen == expected
    assert fused_layers == [i for i in range(1, num_layers) if cross_layer_fusion and i != replay_start]
    assert output[:, 0].tolist() == ([0, 0, num_layers + 1, num_layers + 1] if compacted else [num_layers + 1] * 4)
    assert len(aux) == len(selected)
    for actual, index in zip(aux, selected):
        values = [1 + index] * 4
        if compacted and index >= replay_start:
            values[:2] = [0, 0]
        assert actual[:, 0].tolist() == values

    # In particular, an ID equal to replay_start belongs to the replay suffix.
    # Compare its active rows directly with the unfused forward on the same input.
    model.decoder_replay_layers = None
    for layer in model.layers:
        layer.fuse = False
    regular = _forward_replay_model(model)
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
    graph_tokens[0] = 768
    assert replay.uses_replay_batch()
    graph_tokens[0] = 767
    assert not replay.uses_replay_batch()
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
    torch.testing.assert_close(first[0], torch.tensor([[0.0, 0.0], [0.0, 0.0], [5.0, 6.0], [7.0, 8.0]]))
    torch.testing.assert_close(first[1], torch.tensor([[0.0], [0.0], [2.0], [2.0]]))

    # A second step reuses the same buffers: the next graph segment reads them.
    replay.rows = torch.tensor([0, 1])
    second = replay._run_in_graph_break(hidden, pre_mix, positions, None)
    assert [out.data_ptr() for out in second] == addresses
    torch.testing.assert_close(second[0], torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]))

    # A skip decided at replay time must also stay inside the break: the layers
    # do not run, and the fixed buffers are zeroed in place.
    replay.skip_decoder = True
    third = replay._run_in_graph_break(hidden, pre_mix, positions, None)
    assert [out.data_ptr() for out in third] == addresses
    assert all(not out.count_nonzero() for out in third)
    assert len(calls) == 2


def _piecewise_replay_inputs(breakable: bool):
    model, config = _replay_layout(1, 1, False, 1, 1, False)
    # Only the PIECEWISE/breakable fields differ from the shared layout.
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        use_breakable_cudagraph=breakable,
    )
    return model, config


@pytest.mark.parametrize(("breakable", "kept"), [(True, True), (False, False)])
def test_piecewise_replay_needs_breakable_capture(breakable, kept):
    model, config = _piecewise_replay_inputs(breakable)
    replay = replay_mod.make_decoder_replay(model, config)
    assert (replay is not None) is kept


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
    ("mutate", "expected"),
    [
        pytest.param(lambda state, layers: None, 768, id="enabled"),
        pytest.param(
            lambda state, layers: setattr(state.vllm_config.parallel_config, "prefill_context_parallel_size", 2),
            None,
            id="pcp",
        ),
        pytest.param(
            lambda state, layers: setattr(state.vllm_config.parallel_config, "data_parallel_size", 2),
            None,
            id="dp",
        ),
        pytest.param(
            lambda state, layers: setattr(state.vllm_config.compilation_config, "cudagraph_decoder_replay", False),
            None,
            id="decoder-replay-off",
        ),
        pytest.param(
            lambda state, layers: setattr(layers, "image_token_mask_replay", True), None, id="image-token-mask"
        ),
        pytest.param(lambda state, layers: setattr(state, "model", SimpleNamespace()), None, id="no-raw-input-tokens"),
    ],
)
def test_trim_threshold_gate_basic_exclusions(mutate, expected):
    state = _gate_state()
    layers = SimpleNamespace(window=128, trim_threshold=None)
    mutate(state, layers)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


@pytest.mark.parametrize(
    ("enable_ep", "comm_type", "replay_sizes", "expected", "captured_width"),
    [
        (False, None, [], 768, None),
        # DP=1 does not mean there is no EP MoE; the selector decides.
        (True, "MC2", [], 768, 512),
        (True, "ALLGATHER", [], 768, 512),
        (True, "ALLTOALL", [], None, 512),
        (True, None, [], None, 512),
        # An explicit replay bucket wider than the model graph is part of the
        # width the selector is asked about.
        (True, "MC2", [1024], 768, 1024),
        (True, "ALLTOALL", [1024], None, 1024),
    ],
)
def test_trim_threshold_gate_expert_parallel_checks_selected_comm_method(
    monkeypatch, enable_ep, comm_type, replay_sizes, expected, captured_width
):
    seen_widths = []

    def select(width, config):
        seen_widths.append(width)
        return None if comm_type is None else MoECommType[comm_type]

    monkeypatch.setattr("vllm_ascend.ascend_forward_context.select_moe_comm_method", select)
    state = _gate_state()
    state.vllm_config.parallel_config.enable_expert_parallel = enable_ep
    state.vllm_config.compilation_config.decoder_replay_cudagraph_capture_sizes = replay_sizes
    if replay_sizes:
        state.vllm_config.scheduler_config.max_num_batched_tokens = max(512, max(replay_sizes))
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected
    assert seen_widths == ([] if captured_width is None else [captured_width])


def test_trim_threshold_gate_uses_prefill_capture_range_for_expert_parallel(monkeypatch):
    seen_widths = []

    def select(width, config):
        seen_widths.append(width)
        return MoECommType.MC2 if width <= 1024 else MoECommType.ALLTOALL

    monkeypatch.setattr("vllm_ascend.ascend_forward_context.select_moe_comm_method", select)
    state = _gate_state()
    compilation = state.vllm_config.compilation_config
    compilation.max_cudagraph_capture_size = 2048
    compilation.max_prefill_cudagraph_capture_tokens = 1024
    compilation.decoder_replay_cudagraph_capture_sizes = [512, 1024]
    state.vllm_config.scheduler_config.max_num_batched_tokens = 2048
    state.max_num_reqs = 2048
    state.vllm_config.parallel_config.enable_expert_parallel = True
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    # The old gate used the 2048 FULL capture width and would pick AlltoAllV;
    # the prefill width is 1024, which is graph-safe and above the threshold.
    assert layers.trim_threshold == 768
    assert seen_widths == [1024]


@pytest.mark.parametrize(("capturable", "expected"), [(True, 768), (False, None)])
def test_trim_threshold_gate_requires_capturable_engram_lookups(capturable, expected):
    inner = SimpleNamespace(has_engram=True, can_capture_engram_producer=lambda: capturable)
    state = _gate_state(model=SimpleNamespace(model=inner, requires_raw_input_tokens=True))
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


@pytest.mark.parametrize(("capturable", "expected"), [(True, 768), (False, None)])
def test_trim_threshold_gate_reads_engram_attributes_through_vl_wrapper(capturable, expected):
    inner = SimpleNamespace(has_engram=True, can_capture_engram_producer=lambda: capturable)
    # The vision-language wrapper nests the language-model wrapper under
    # `language_model`; it has no `.model` attribute of its own.
    vl_wrapper = SimpleNamespace(
        language_model=SimpleNamespace(model=inner),
        requires_raw_input_tokens=True,
    )
    state = _gate_state(model=vl_wrapper)
    layers = SimpleNamespace(window=128, trim_threshold=None)

    AscendModelState._initialize_replay_trim_threshold(state, layers)

    assert layers.trim_threshold == expected


@pytest.mark.parametrize("num_late_aux", [0, 3])
def test_skip_decoder_writes_cut_kv_and_zeros_late_aux(monkeypatch, num_late_aux):
    selected = tuple(range(num_late_aux))
    model, seen, _ = _make_replay_model(monkeypatch, 3, 0, selected, False)
    model.decoder_replay_layers.skip_decoder = True
    monkeypatch.setattr(model_mod, "prepare_mega_gate_image_mask", lambda *_: torch.zeros(4, dtype=torch.bool))

    result = _forward_replay_model(model)
    output, late_aux = result if selected else (result, [])

    assert seen == [("write_kv_0", [0, 1, 2, 3])]
    assert output.shape == (4, 1) and output.count_nonzero() == 0
    assert len(late_aux) == num_late_aux
    assert all(t.shape == (4, 1) and t.count_nonzero() == 0 for t in late_aux)


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(SimpleNamespace(), id="no-replay-state"),
        pytest.param(SimpleNamespace(decoder_replay_state=SimpleNamespace(layers=None)), id="no-layers"),
        pytest.param(
            SimpleNamespace(decoder_replay_state=SimpleNamespace(layers=SimpleNamespace(trim_threshold=None))),
            id="no-threshold",
        ),
    ],
)
def test_capture_inner_cudagraphs_skips_without_a_replay_batch(state):
    assert AscendModelState.capture_inner_cudagraphs(state, None, None, None, None, None) is None


def test_trim_threshold_must_exceed_the_replay_window():
    state = _gate_state()
    state.vllm_config.compilation_config.decoder_replay_trim_threshold = 64
    layers = SimpleNamespace(window=128, trim_threshold=None)

    with pytest.raises(ValueError, match="must exceed the replay window"):
        AscendModelState._initialize_replay_trim_threshold(state, layers)


def test_replay_graph_is_not_used_without_input_ids():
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
    model, config = _piecewise_replay_inputs(True)
    model.config.vision_n_layers = vision_n_layers
    monkeypatch.setattr(ascend_config, "is_deepgemm_mega_moe_requested", lambda vllm_config=None: mega)

    replay = replay_mod.make_decoder_replay(model, config)

    assert replay is not None
    assert replay.image_token_mask_replay is expected


@pytest.mark.parametrize(
    ("max_prefill", "prefill_sizes", "max_batch", "threshold", "expected"),
    [
        (256, [128, 256], 512, 768, True),
        (512, [128, 256, 512], 512, 768, False),
        (768, [128, 256, 512, 768], 768, 768, True),
        (0, [], 512, 768, True),
        (None, [], 512, 768, True),
        (None, None, 512, 768, False),
        (None, None, 2048, 768, True),
    ],
)
def test_capture_inner_cudagraphs_uses_the_prefill_capture_range(
    monkeypatch, max_prefill, prefill_sizes, max_batch, threshold, expected
):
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
        assert state.decoder_replay_state.layers.rows is None
        assert state.decoder_replay_state.layers.context_factory is None
        assert state.decoder_replay_state.layers.num_padded_rows is None
    else:
        manager_class.assert_not_called()
        assert not hasattr(state.decoder_replay_state, "graphs")
