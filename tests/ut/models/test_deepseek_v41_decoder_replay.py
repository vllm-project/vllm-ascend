# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode, KVTransferConfig

from vllm_ascend.models.deepseek_v41 import decoder_replay_layers as replay_mod
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model, MHCMixes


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
    ("num_layers", "window", "block_size", "prefix_caching", "has_dspark", "drop_eagle", "expected"),
    [
        pytest.param(20, 128, 128, True, False, False, (2688, 2413, 2413), id="dsv41-flash-no-draft"),
        pytest.param(20, 128, 128, True, True, False, (2816, 2413, 2540), id="dsv41-flash-standalone-dspark"),
        pytest.param(20, 128, 128, False, False, False, (2560, 2413, 2413), id="dsv41-flash-no-prefix-cache"),
        pytest.param(20, 128, 128, False, True, False, (2688, 2413, 2540), id="dsv41-flash-no-prefix-cache-dspark"),
        pytest.param(20, 128, 128, True, True, True, (2944, 2413, 2540), id="dsv41-flash-pd-consumer-dspark"),
        pytest.param(1, 128, 128, True, False, False, (256, 0, 0), id="single-decoder-layer"),
    ],
)
def test_compute_lossless_decoder_replay_window(
    num_layers, window, block_size, prefix_caching, has_dspark, drop_eagle, expected
):
    result = replay_mod.compute_lossless_decoder_replay_window(
        num_layers,
        window,
        block_size,
        enable_prefix_caching=prefix_caching,
        has_dspark_draft=has_dspark,
        drop_eagle_block=drop_eagle,
    )
    assert result == expected
    replay_window, target_warmup, draft_warmup = result
    assert replay_window % block_size == 0
    assert replay_window >= num_layers * (window - 1) + 1
    if has_dspark:
        assert replay_window >= (num_layers + 1) * (window - 1)
    if prefix_caching:
        contiguous_blocks = (window - 1 + block_size - 1) // block_size + int(drop_eagle)
        # Every prompt remainder must retain >= contiguous_blocks exact cached tail blocks
        # for both target decoder SWA and DSpark draft SWA groups.
        for remainder in range(block_size):
            prompt_len = 30000 - (30000 % block_size) + remainder
            win_start = prompt_len - replay_window
            num_full_blocks = prompt_len // block_size
            for warmup in (target_warmup, draft_warmup):
                first_exact_block = (win_start + warmup + block_size - 1) // block_size
                assert num_full_blocks - first_exact_block >= contiguous_blocks


def test_make_decoder_replay_lossless_opt_in_and_pcp_guard():
    def _build_model():
        return SimpleNamespace(
            config=SimpleNamespace(
                num_hidden_layers=40,
                kv_source_layer_ids=[2, 8, 14, 20],
                engram_layer_ids=[1, 14],
                sliding_window=128,
            ),
            start_layer=0,
            end_layer=40,
            decoder_replay_start=40,
            use_sequence_parallel=False,
            _run_replay_layers=lambda *states: states,
            topk_indices_buffer=torch.zeros(8, 2),
            candidate_indices_buffer=torch.zeros(8, 2),
            candidate_lengths_buffer=torch.zeros(8),
            topk_lengths_buffer=torch.zeros(8),
        )

    def _build_config(*, enable_lossless: bool, pcp_size: int = 1, with_dspark: bool = False):
        speculative_config = None
        if with_dspark:
            speculative_config = SimpleNamespace(
                use_dspark=lambda: True,
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(sliding_window=128, layer_types=["sliding_attention"] * 3)
                ),
            )
        return SimpleNamespace(
            additional_config={"enable_lossless_decoder_replay": enable_lossless},
            cache_config=SimpleNamespace(
                swa_bounded_replay=False,
                enable_prefix_caching=True,
                block_size=128,
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=pcp_size,
                data_parallel_size=1,
                decode_context_parallel_size=1,
                use_ubatching=False,
                use_sequence_parallel_moe=False,
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
            speculative_config=speculative_config,
            kv_transfer_config=None,
            lora_config=None,
        )

    # Disabled by default when swa_bounded_replay=False.
    assert replay_mod.make_decoder_replay(_build_model(), _build_config(enable_lossless=False)) is None

    # Opt-in lossless replay without draft derives W_dec=2688, and with DSpark derives W_dec=2816.
    replay_no_draft = replay_mod.make_decoder_replay(_build_model(), _build_config(enable_lossless=True))
    assert replay_no_draft is not None
    assert replay_no_draft.lossless is True
    assert replay_no_draft.window == 2688
    assert replay_no_draft.swa_window == 128

    replay_dspark = replay_mod.make_decoder_replay(
        _build_model(), _build_config(enable_lossless=True, with_dspark=True)
    )
    assert replay_dspark is not None
    assert replay_dspark.lossless is True
    assert replay_dspark.window == 2816
    assert replay_dspark.swa_window == 128

    # PCP > 1 stays disabled for lossless replay until PCP prompt-end tracking is added.
    assert replay_mod.make_decoder_replay(_build_model(), _build_config(enable_lossless=True, pcp_size=2)) is None


def test_skip_all_writes_cut_layer_kv_and_skips_decoder_layers():
    events: list[str] = []

    def write_kv(hidden, pre_mix, positions, input_ids):
        events.append(f"write_kv:{positions.numel()}")

    def run_layers(*states):
        events.append("run_layers")
        return states

    replay = replay_mod.AscendDecoderReplayLayers(
        2816,
        run_layers,
        [],
        write_batch_kv=write_kv,
        swa_window=128,
        lossless=True,
    )
    replay.skip_decoder = True

    hidden = torch.ones(6, 4, 8)
    pre_mix = torch.ones(6, 4)
    positions = torch.arange(6)
    outputs = replay.forward(hidden, pre_mix, positions, positions, num_late_aux=3, image_token_mask=None)

    assert events == ["write_kv:6"]
    assert len(outputs) == 5
    assert outputs[0].shape == (6, 4, 8) and not outputs[0].count_nonzero()
    assert outputs[1].shape == (6, 4) and not outputs[1].count_nonzero()
    for aux in outputs[2:]:
        assert aux.shape == (6, 8) and not aux.count_nonzero()


@pytest.mark.parametrize("int8_long_kv", [False, True])
def test_cache_config_splits_unaligned_encoder_and_decoder_swa_groups(monkeypatch, int8_long_kv):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

    from vllm_ascend.core.kv_cache_interface import get_lossless_decoder_replay_bounds
    from vllm_ascend.models.deepseek_v41 import cache_config as cache_mod

    monkeypatch.setattr(cache_mod, "uses_a5_packed_cache", lambda: False)
    layer_configs = {
        "model.layers.0.self_attn.long_kv_cache": FullAttentionManager.layer_config(
            cache_mod.make_mla_cache_spec(block_size=128, head_size=512, compress_ratio=2, int8_long_kv=int8_long_kv)
        ),
        "model.layers.0.self_attn.indexer.k_cache": FullAttentionManager.layer_config(
            cache_mod.make_index_cache_spec(block_size=128, head_size=128, compress_ratio=2)
        ),
        "model.layers.1.self_attn.long_kv_cache": FullAttentionManager.layer_config(
            cache_mod.make_mla_cache_spec(block_size=128, head_size=512, compress_ratio=1, int8_long_kv=int8_long_kv)
        ),
        "model.layers.1.self_attn.indexer.k_cache": FullAttentionManager.layer_config(
            cache_mod.make_index_cache_spec(block_size=128, head_size=128, compress_ratio=1)
        ),
        # Cut=1 with 2 KV sources (or 2 INT8 slots) means layer 0 (encoder) and
        # layer 1 (decoder) land in the same SWA row/pair and must be separated
        # into uniform groups.
        "model.layers.0.self_attn.swa_cache": cache_mod.make_swa_cache_spec(
            block_size=128, window_size=128, head_size=512, dtype=torch.bfloat16, cache_dtype="auto"
        ),
        "model.layers.1.self_attn.swa_cache": cache_mod.make_swa_cache_spec(
            block_size=128,
            window_size=128,
            head_size=512,
            dtype=torch.bfloat16,
            cache_dtype="auto",
            lossless_decoder_replay_window=384,
            lossless_decoder_warmup_tokens=0,
        ),
    }
    groups = cache_mod.group_layer_configs(layer_configs)
    swa_groups = [group for group in groups if issubclass(group.manager_cls, SlidingWindowManager)]
    assert [set(group.layer_names) for group in swa_groups] == [
        {"model.layers.0.self_attn.swa_cache"},
        {"model.layers.1.self_attn.swa_cache"},
    ]
    assert [get_lossless_decoder_replay_bounds(group.kv_cache_specs) for group in swa_groups] == [
        (0, 0),
        (384, 0),
    ]
    assert cache_mod.get_deepseek_v41_pool_bytes_per_block(groups) > 0
