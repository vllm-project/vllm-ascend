# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.compilation import breakable_cudagraph
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode

from vllm_ascend import ascend_config
from vllm_ascend.device import device_config
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.engram import model_state as state_mod
from vllm_ascend.ops.triton import engram_lookback


@pytest.fixture
def runtime(monkeypatch):
    calls: list[tuple[object, ...]] = []
    main = SimpleNamespace(
        name="main",
        wait_stream=lambda stream: calls.append(("join", stream.name)),
        wait_event=lambda event: calls.append(("wait_event", event)),
    )
    aux = SimpleNamespace(name="aux", wait_stream=lambda stream: calls.append(("reuse", stream.name)))
    current = [main]
    # V2 prepares outside any forward context; forward-consumer tests flip
    # this to True to emulate the model running under set_forward_context.
    context_available = [False]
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
    monkeypatch.setattr(torch.npu, "ExternalEvent", Event)
    monkeypatch.setattr(torch.npu, "Stream", lambda **kwargs: aux)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: current[0])
    monkeypatch.setattr(torch.npu, "stream", on_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: calls.append(("retain", stream.name)))
    monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: context_available[0])
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        model_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    )
    return calls, context, aux, context_available


def make_model():
    model = object.__new__(model_mod.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.has_engram, model.engram_dp_shared_memory = True, True
    model._engram_overlap_enabled = True
    model._engram_input_buffers, model._engram_prepare_stream = None, None
    model._engram_edp_buffer, model._engram_use_packed_wkv = None, False
    model._engram_capture_stream, model._engram_capture_events = None, None
    model._engram_graph_events = {}
    model._engram_max_tokens = 8
    model._mtp_hidden_buffer = None
    model.decoder_replay_layers = None
    model.engram_rotation = torch.eye(32)
    model.config = SimpleNamespace(engram_layer_ids=(1, 2), image_token_id=999)
    model.layers = [
        SimpleNamespace(engram=SimpleNamespace(embed_tokens=SimpleNamespace(n_hash_cols=4, dim=2))) for _ in range(3)
    ]
    return model


@pytest.mark.parametrize("mode", ["supported", "not_implemented", "legacy_host", "legacy_hbm"])
def test_engram_deep_ep_host_storage(monkeypatch, mode):
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import EngramEpdBuffer

    host = mode != "legacy_hbm"
    group = SimpleNamespace(world_size=8, device_group=object())
    tables = [
        SimpleNamespace(
            _engram_dp_group=group,
            n_hash_cols=24,
            dim=256,
            storage_dtype=torch.float8_e4m3fn,
            cpu_offload=host,
            part_num_embeddings=32,
            weight=torch.zeros(32, 256, dtype=torch.float8_e4m3fn),
            _release_edp_source_storage=Mock(),
        )
        for _ in range(2)
    ]
    allocator = Mock()
    allocator.get_storage_size_hint.return_value = (4096, 16384)
    allocator.get_theoretical_config.return_value = (1, 2, False)
    monkeypatch.setitem(
        sys.modules, "deep_ep", SimpleNamespace(EngramBuffer=allocator, get_physical_domain_size=lambda _: (1, 8))
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0, synchronize=Mock()), raising=False)
    device = torch.device
    monkeypatch.setattr(torch, "device", lambda kind, *_: device("meta" if kind == "npu" else kind))
    gather = Mock(return_value=[object(), object()])
    monkeypatch.setattr(EngramEpdBuffer, "_gather_scales", gather)
    if mode in ("not_implemented", "legacy_host"):
        allocator.side_effect = (
            NotImplementedError
            if mode == "not_implemented"
            else TypeError("__init__() got an unexpected keyword argument 'use_cpu_rdma_storage'")
        )
        with pytest.raises(RuntimeError, match="use_cpu_rdma_storage=True"):
            EngramEpdBuffer(tables, max_tokens=16)
        gather.assert_not_called()
        for table in tables:
            table._release_edp_source_storage.assert_not_called()
        return
    if mode == "legacy_hbm":
        runtime = Mock()
        allocator.side_effect = [
            TypeError("__init__() got an unexpected keyword argument 'use_cpu_rdma_storage'"),
            runtime,
        ]
        buf = EngramEpdBuffer(tables, max_tokens=16)
        assert allocator.call_count == 2
        assert "use_cpu_rdma_storage" not in allocator.call_args.kwargs
        buf.close()
        runtime.destroy.assert_called_once_with()
        return

    buf = EngramEpdBuffer(tables, max_tokens=16)
    assert allocator.call_args.kwargs["use_cpu_rdma_storage"] is True
    gather.assert_called_once_with(device("meta"))
    write = allocator.return_value.write.call_args
    assert write.kwargs["sfs"] is gather.return_value
    for shard, table in zip(write.args[0], tables, strict=True):
        assert shard.data_ptr() == table.weight.data_ptr()
        table._release_edp_source_storage.assert_called_once_with()
    buf.close()
    allocator.return_value.destroy.assert_called_once_with()


def test_engram_rejects_multiple_scaleup_domains_before_buffer_allocation(monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import EngramEpdBuffer

    device_group = object()
    group = SimpleNamespace(world_size=16, device_group=device_group)
    table = SimpleNamespace(_engram_dp_group=group, n_hash_cols=2, dim=64, storage_dtype=torch.bfloat16)
    topology = Mock(return_value=(2, 8))
    allocator = Mock()
    monkeypatch.setitem(
        sys.modules, "deep_ep", SimpleNamespace(EngramBuffer=allocator, get_physical_domain_size=topology)
    )

    with pytest.raises(ValueError, match="one DeepEP scale-up domain"):
        EngramEpdBuffer([table], max_tokens=8)

    topology.assert_called_once_with(device_group)
    allocator.get_storage_size_hint.assert_not_called()
    allocator.assert_not_called()


@pytest.mark.parametrize("is_checkpoint_format", [True, False])
def test_hbm_engram_rejects_weight_reload_before_consuming_weights(is_checkpoint_format):
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    model = make_model()
    model.validate_weight_reload()
    model._engram_edp_buffer = object()
    checkpoint = Mock()
    reload_args = dict(weights_iterator=checkpoint, weights_path=None, is_checkpoint_format=is_checkpoint_format)
    with pytest.raises(RuntimeError, match="Cross-DP Engram does not support weight reload"):
        reload_weights(SimpleNamespace(), model, **reload_args)
    assert not checkpoint.mock_calls


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_overlapped_modes_publish_events_on_the_aux_stream(runtime, mode):
    calls, _, aux, _ = runtime
    model = make_model()
    model.prepare_engram = Mock()

    def prepare(tokens, positions, lookback, query, slots, blocks, **kwargs):
        assert torch.npu.current_stream().name == "aux"
        assert kwargs["output_tokens"] == 4
        assert slots is None and blocks is None

    model.prepare_engram.side_effect = prepare
    first = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32),
        torch.arange(4),
        4,
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 4]),
        cg_mode=mode,
    )
    assert model._engram_prepare_stream is aux
    assert calls.count(("reuse", "main")) == 1
    assert first["engram_pending"] is not None and first["engram_mask_ready_event"] is not None
    external = mode == CUDAGraphMode.FULL
    assert first.get("engram_graph_events", False) is external

    second = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32),
        torch.arange(4),
        4,
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 4]),
        cg_mode=mode,
    )
    assert (first["engram_pending"] is second["engram_pending"]) == external
    assert (first["engram_mask_ready_event"] is second["engram_mask_ready_event"]) == external
    assert first["engram_lookups"] is second["engram_lookups"]


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, None])
def test_non_overlappable_modes_stay_synchronous(runtime, mode):
    calls, _, _, _ = runtime
    model = make_model()
    model.prepare_engram = Mock(return_value=None)

    def prepare(tokens, positions, lookback, query, slots, blocks, **kwargs):
        assert torch.npu.current_stream().name == "main"
        assert kwargs["ready_events"] is None and kwargs["mask_ready_event"] is None

    model.prepare_engram.side_effect = prepare
    result = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32),
        torch.arange(4),
        4,
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 4]),
        cg_mode=mode,
    )
    assert model._engram_prepare_stream is None
    assert "engram_pending" not in result and "engram_mask_ready_event" not in result
    assert "engram_graph_events" not in result


def test_dummy_steps_zero_buffers_and_skip_hashing(runtime):
    calls, _, _, _ = runtime
    model = make_model()
    model.engram_hash = Mock()
    model.engram_hash.use_slot_cache = False
    model.engram_hash.ensure_cache.return_value = True
    binding = model.prime_engram_v2_graph_inputs(4)
    for tensor in (*binding["engram_lookups"].values(), binding["engram_mask"]):
        tensor.fill_(7)
    calls.clear()
    result = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32),
        torch.arange(4),
        4,
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 4]),
        cg_mode=CUDAGraphMode.FULL,
        force_dummy=True,
    )
    model.engram_hash.assert_not_called()
    for tensor in (*result["engram_lookups"].values(), result["engram_mask"]):
        assert not tensor[:4].any()
    # publish_mask records the mask first, then each layer's rows land.
    assert calls == [("reuse", "main")] + [("retain", "aux")] * 3 + [
        ("record", result["engram_mask_ready_event"], "aux"),
    ] + [("record", event, "aux") for event in result["engram_pending"].values()]


def test_capacity_is_checked_before_submission(runtime):
    calls, _, _, _ = runtime
    model = make_model()
    model.prepare_engram = Mock()
    with pytest.raises(ValueError, match="capacity"):
        model.prepare_engram_inputs(
            torch.arange(9),
            torch.arange(9),
            9,
            torch.full((2, 2), -1, dtype=torch.int32),
            torch.tensor([0, 9]),
            cg_mode=CUDAGraphMode.FULL,
        )
    model.prepare_engram.assert_not_called()


def test_failed_producer_resets_primed_bucket_events(runtime):
    calls, _, _, _ = runtime
    model = make_model()
    binding = model.prime_engram_v2_graph_inputs(4)
    calls.clear()
    model.prepare_engram = Mock(side_effect=RuntimeError("lookup failed"))
    with pytest.raises(RuntimeError, match="lookup failed"):
        model.prepare_engram_inputs(
            torch.ones(4, dtype=torch.int32),
            torch.arange(4),
            4,
            torch.full((2, 2), -1, dtype=torch.int32),
            torch.tensor([0, 4]),
            cg_mode=CUDAGraphMode.FULL,
        )
    join = calls.index(("join", "aux"))
    assert calls[join + 1 :] == [
        ("reset", event, "main") for event in (binding["engram_mask_ready_event"], *binding["engram_pending"].values())
    ]


def test_prime_registers_and_seeds_one_event_pair_per_bucket(runtime):
    calls, _, _, _ = runtime
    model = make_model()
    first = model.prime_engram_v2_graph_inputs(4)
    seeded = len(calls)
    replay = model.prime_engram_v2_graph_inputs(4)
    assert len(calls) == seeded * 2
    other = model.prime_engram_v2_graph_inputs(8)
    assert first["engram_pending"] is replay["engram_pending"]
    assert first["engram_mask_ready_event"] is replay["engram_mask_ready_event"]
    assert other["engram_mask_ready_event"] is not first["engram_mask_ready_event"]
    assert first["engram_lookups"] is other["engram_lookups"]


def test_retire_resets_all_captured_events(runtime):
    calls, context, aux, context_available = runtime
    model = make_model()
    model._engram_prepare_stream = aux
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    context_available[0] = True
    v1 = model.prepare_engram_graph_inputs(4)
    context_available[0] = False
    v2 = model.prime_engram_v2_graph_inputs(4)
    calls.clear()
    model.retire_engram_lookups(reset_events=True)
    expected = [
        event
        for binding in (v1, v2)
        for event in (binding["engram_mask_ready_event"], *binding["engram_pending"].values())
    ]
    assert calls == [("join", "aux")] + [("reset", event, "main") for event in expected]


@pytest.mark.parametrize("mode,waits", [(CUDAGraphMode.FULL, True), (CUDAGraphMode.NONE, False)])
def test_forward_only_waits_external_events_on_full_runs(runtime, monkeypatch, mode, waits):
    calls, context, _, context_available = runtime
    context.cudagraph_runtime_mode = mode
    context_available[0] = True
    model = make_model()
    model.use_sequence_parallel, model.engram_rotated = False, False
    model.hc_mult, model.aux_hidden_state_layers = 1, ()
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.norm = lambda values: values
    binding = model.prime_engram_v2_graph_inputs(4)
    events = {layer: torch.npu.Event() for layer in (1, 2)}

    class Layer:
        def __init__(self, layer):
            self.layer_idx = layer
            self.engram = lambda hidden, *args: hidden

        def __call__(self, positions, hidden, pre_mix, *args, **kwargs):
            return hidden, pre_mix

        def hc_collapse(self, hidden, pre_mix):
            return hidden[:, 0]

    model.layers = [Layer(1), Layer(2)]
    model.start_layer, model.end_layer = 0, len(model.layers)
    model.forward(
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 8),
        engram_lookups=binding["engram_lookups"],
        engram_mask=binding["engram_mask"],
        engram_pending=events,
        engram_graph_events=True,
        engram_mask_ready_event=binding["engram_mask_ready_event"],
    )
    wait_names = [call for call in calls if call[0] in ("wait", "wait_event")]
    assert bool(wait_names) is waits


def make_state(model, monkeypatch):
    monkeypatch.setattr("vllm_ascend.ops.triton.engram_lookback._gather_lookback_kernel", MagicMock())
    monkeypatch.setattr(
        state_mod, "triton", SimpleNamespace(next_power_of_2=lambda value: 1 << (value - 1).bit_length())
    )
    state = object.__new__(state_mod.EngramModelState)
    state.vllm_config = SimpleNamespace()
    state.max_num_reqs, state.device = 4, torch.device("cpu")
    state.rope_state = None
    state.supports_mm_inputs = False
    state.prompt_embeds_state = None
    state.decoder_replay_state = None
    state.model = model
    state.lookback_token_ids = torch.full((4, 2), -1, dtype=torch.int32)
    state._cg_mode = CUDAGraphMode.FULL
    return state


def test_state_gathers_lookback_and_overlaps_engram(runtime, monkeypatch):
    calls, _, _, _ = runtime
    model = make_model()
    state = make_state(model, monkeypatch)
    window = state.lookback_token_ids
    window.fill_(-5)

    def gather(lookback, idx_mapping, num_computed, all_token_ids, stride, num_reqs, **kwargs):
        assert torch.npu.current_stream().name == "main"
        lookback.fill_(3)
        assert num_reqs == 2

    engram_lookback._gather_lookback_kernel.__getitem__.side_effect = lambda grid: gather
    input_batch = SimpleNamespace(
        input_ids=torch.ones(4, dtype=torch.int32),
        positions=torch.arange(4),
        num_tokens=4,
        num_reqs=2,
        num_tokens_after_padding=4,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4]),
        is_dummy=False,
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.zeros(4, 8, dtype=torch.int32)),
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([2, 4, 0, 0], dtype=torch.int32)),
    )
    model.prepare_engram_inputs = Mock(return_value={"engram_lookups": {"l": "buf"}})
    result = state.prepare_inputs(input_batch, req_states)
    model.prepare_engram_inputs.assert_not_called()
    forward_kwargs: dict[str, object] = {}
    state._prepare_engram_before_forward(model, (), forward_kwargs)
    assert forward_kwargs == {"engram_lookups": {"l": "buf"}}
    assert not state.has_pending_engram
    state._prepare_engram_before_forward(model, (), forward_kwargs)
    with pytest.raises(AssertionError):
        state.prepare_engram()
    model.prepare_engram_inputs.assert_called_once()
    assert window[0].tolist() == [3, 3]
    assert result["lookback_token_ids"] is window
    _, kwargs = model.prepare_engram_inputs.call_args
    assert kwargs["input_ids"].tolist() == input_batch.input_ids.tolist()
    assert kwargs["padded_tokens"] == 4 and kwargs["lookback_token_ids"] is window
    assert kwargs["query_start_loc"].tolist() == input_batch.query_start_loc.tolist()
    assert kwargs["cg_mode"] == CUDAGraphMode.FULL and kwargs["force_dummy"] is False
    assert kwargs["token_indices"] is None


def test_state_dummy_capture_primes_and_refills_window(runtime, monkeypatch):
    model = make_model()
    state = make_state(model, monkeypatch)
    model.prime_engram_v2_graph_inputs = Mock(return_value={"engram_lookups": {}, "engram_mask": "mask"})
    model.prepare_engram_graph_inputs = Mock(side_effect=AssertionError("duplicate parent preparation"))
    state.lookback_token_ids.fill_(3)
    result = state.prepare_dummy_inputs(2, 4)
    assert (state.lookback_token_ids == -1).all()
    assert result["lookback_token_ids"] is state.lookback_token_ids
    model.prime_engram_v2_graph_inputs.assert_called_once_with(4)
    assert result["engram_mask"] == "mask"


def test_state_without_engram_window_is_passthrough(runtime, monkeypatch):
    model = make_model()
    state = make_state(model, monkeypatch)
    state.lookback_token_ids = None
    assert state.prepare_inputs(SimpleNamespace(), SimpleNamespace()) == {}
    assert state.prepare_dummy_inputs(1, 1) == {}


@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_producer_stages_fixed_coordinates_without_external_submission(runtime, monkeypatch, dummy, mode):
    model = make_model()
    state = make_state(model, monkeypatch)
    state._cg_mode = mode
    query = torch.full((5,), -99, dtype=torch.int32)
    valid = torch.tensor([-99], dtype=torch.int32)
    state._engram_graph_inputs = dict(engram_query_start_loc=query, engram_valid_token_count=valid)
    model.prepare_engram_inputs = Mock(side_effect=AssertionError("graph-external producer"))
    model.prime_engram_v2_graph_inputs = Mock(side_effect=AssertionError("external event"))
    batch = SimpleNamespace(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
        idx_mapping=torch.tensor([2, 0]),
        num_reqs=2,
        num_tokens=3,
        num_tokens_after_padding=4,
        is_dummy=dummy,
        query_start_loc=torch.tensor([0, 2, 3, 4]),  # final entry is FIA padding
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.zeros(4, 8)), num_computed_tokens=SimpleNamespace(gpu=torch.zeros(4))
    )
    result = state.prepare_engram_inputs(batch, req_states)
    assert result["engram_query_start_loc"] is query
    assert query.tolist() == ([0] * 5 if dummy else [0, 2, 3, 3, 3])
    assert valid.tolist() == ([0] if dummy else [3])
    captured = state.prepare_engram_dummy_inputs(4, 8)
    assert captured["engram_query_start_loc"] is query
    assert captured["engram_valid_token_count"] is valid
    assert query.tolist() == [0] * 5 and valid.tolist() == [0]
    assert (state.lookback_token_ids == -1).all()


def test_graph_capable_state_keeps_eager_preparation(runtime, monkeypatch):
    model = make_model()
    state = make_state(model, monkeypatch)
    state._engram_graph_inputs = {"unused": torch.zeros(1)}
    state._cg_mode = CUDAGraphMode.NONE
    model.prepare_engram_inputs = Mock(return_value={"legacy": True})
    batch = SimpleNamespace(
        input_ids=torch.arange(2),
        positions=torch.arange(2),
        idx_mapping=torch.tensor([0]),
        num_tokens=2,
        num_reqs=1,
        num_tokens_after_padding=2,
        query_start_loc=torch.tensor([0, 2]),
        is_dummy=False,
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.zeros(4, 8)), num_computed_tokens=SimpleNamespace(gpu=torch.zeros(4))
    )
    result = state.prepare_engram_inputs(batch, req_states)
    assert "unused" not in result
    model.prepare_engram_inputs.assert_not_called()
    assert state.prepare_engram()["legacy"] is True
    model.prepare_engram_inputs.assert_called_once()


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("indices", [[0, 1, 8, 9], []])
def test_pcp_global_history_feeds_local_padded_lookup_buffers(runtime, monkeypatch, overlap, indices):
    calls, _, _, context_available = runtime
    model = make_model()
    model._engram_overlap_enabled = overlap
    model.engram_hash = Mock(use_slot_cache=False, lookback_depth=2)
    model.engram_hash.ensure_cache.return_value = True
    model._engram_max_tokens = 8
    state = make_state(model, monkeypatch)
    state._cg_mode = CUDAGraphMode.NONE
    history = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=history),
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([3, 0, 5, 0])),
    )
    global_batch = SimpleNamespace(
        input_ids=torch.tensor([10, 999, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]),
        positions=torch.tensor([5, 6, 7, 8, 9, 10, 11, 12, 3, 4, 5, 6]),
        idx_mapping=torch.tensor([2, 0]),
        query_start_loc=torch.tensor([0, 8, 12]),
        num_tokens=12,
        num_reqs=2,
    )
    token_indices = torch.tensor(indices, dtype=torch.int64)
    state.pcp_context = SimpleNamespace(global_batch=global_batch, local_token_indices=token_indices)
    local_batch = SimpleNamespace(
        num_tokens_after_padding=6,
        is_dummy=False,
    )

    def gather(window, mapping, computed, tokens, stride, num_reqs, **kwargs):
        assert num_reqs == 2
        window.fill_(-1)
        for row, req in enumerate(mapping):
            cursor = int(computed[req])
            window[row].copy_(tokens[req, cursor - 2 : cursor].flip(0))

    engram_lookback._gather_lookback_kernel.__getitem__.side_effect = lambda grid: gather
    hashes = torch.arange(12 * 2 * 4).reshape(12, 2, 4)

    def hash_ids(tokens, positions, query, dead, lookback, *args):
        torch.testing.assert_close(tokens, global_batch.input_ids)
        torch.testing.assert_close(query, global_batch.query_start_loc)
        torch.testing.assert_close(lookback[:2], torch.tensor([[20, 19], [2, 1]], dtype=torch.int32))
        calls.append(("global_hash",))
        return hashes

    model.engram_hash.side_effect = hash_ids
    monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda ids, **kwargs: ids)
    for slot, layer in enumerate((1, 2)):
        table = model.layers[layer].engram.embed_tokens
        table.dp_size, table.tp_size = 1, 1
        table.lookup = lambda ids, output: output.copy_(ids[:, :, None].expand(-1, -1, 2))
    result = state.prepare_engram_inputs(local_batch, req_states)
    model.engram_hash.assert_not_called()
    context_available[0] = True
    result.update(state.prepare_engram())
    expected_hashes = hashes.index_select(0, token_indices)
    for slot, layer in enumerate((1, 2)):
        rows = result["engram_lookups"][layer]
        expected = expected_hashes[:, slot, :, None].expand(-1, -1, 2).flatten(1).bfloat16()
        torch.testing.assert_close(rows[: len(indices)], expected)
        assert not rows[len(indices) : 6].any()
    expected_mask = (global_batch.input_ids != 999).index_select(0, token_indices)
    torch.testing.assert_close(result["engram_mask"][: len(indices)], expected_mask)
    assert not result["engram_mask"][len(indices) : 6].any()
    assert calls.count(("global_hash",)) == 1
    pointers = [tensor.data_ptr() for tensor in result["engram_lookups"].values()]
    # Verification may roll the device cursor back; the next step must reread it.
    req_states.num_computed_tokens.gpu[2] = 3
    model.engram_hash.side_effect = lambda *args: hashes
    state.finish_execution(failed=False)
    context_available[0] = False
    replay = state.prepare_engram_inputs(local_batch, req_states)
    context_available[0] = True
    replay.update(state.prepare_engram())
    assert state.lookback_token_ids[0].tolist() == [18, 17]
    assert [tensor.data_ptr() for tensor in replay["engram_lookups"].values()] == pointers


@pytest.mark.parametrize("failure", [None, "producer", "consumer"])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_producer_waits_and_joins_in_the_correct_segment(runtime, monkeypatch, failure, mode):
    calls, context, aux, _ = runtime
    context.cudagraph_runtime_mode = mode
    # CPU graph doubles exercise stream ordering with super-kernel optimization disabled.
    monkeypatch.setattr(
        ascend_config,
        "_ASCEND_CONFIG",
        SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False), eplb_config=None),
    )
    monkeypatch.setattr(breakable_cudagraph, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(breakable_cudagraph, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        breakable_cudagraph,
        "weak_ref_tensor",
        lambda value: value.detach() if isinstance(value, torch.Tensor) else value,
    )
    monkeypatch.setattr(
        torch.cuda,
        "CUDAGraph",
        lambda: SimpleNamespace(capture_begin=lambda: None, capture_end=lambda: None, replay=lambda: None),
    )
    model = make_model()
    valid = torch.tensor([0], dtype=torch.int32)
    input_ids, positions, lookback, query = torch.arange(4), torch.arange(4), torch.full((4, 2), -1), torch.zeros(5)
    capture = BreakableCUDAGraphCapture()
    phases: list[tuple[str, bool]] = []
    main = torch.npu.current_stream()
    original_join = main.wait_stream
    original_wait = main.wait_event

    def join(stream):
        phases.append(("join", capture._capturing))
        original_join(stream)

    def wait(event):
        phases.append(("wait", capture._capturing))
        original_wait(event)

    monkeypatch.setattr(main, "wait_stream", join)
    monkeypatch.setattr(main, "wait_event", wait)

    def produce(*args, **kwargs):
        phases.append(("producer", capture._capturing))
        assert torch.npu.current_stream() is aux
        if failure == "producer":
            raise RuntimeError("producer")
        kwargs["mask_output_buffer"].copy_(torch.arange(8) < kwargs["valid_token_count"])
        kwargs["mask_ready_event"].record(aux)
        for event in kwargs["ready_events"].values():
            event.record(aux)

    model.prepare_engram = Mock(side_effect=produce)

    def run():
        with capture, model.captured_engram_inputs(input_ids, positions, lookback, query, valid) as inputs:
            model_mod.AscendParallelEngramEmbedding.wait_lookup(inputs["engram_mask_ready_event"])
            model_mod.AscendParallelEngramEmbedding.wait_lookup(inputs["engram_pending"][1])
            if failure == "consumer":
                raise RuntimeError("consumer")
            model_mod.AscendParallelEngramEmbedding.wait_lookup(inputs["engram_pending"][2])

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
    else:
        run()
    in_graph = mode == CUDAGraphMode.FULL
    waits = 0 if failure == "producer" else 2 if failure == "consumer" else 3
    assert phases == [("producer", in_graph)] + [("wait", in_graph)] * waits + [("join", in_graph)]
    assert calls[0] == ("reuse", "main") and calls[-1] == ("join", "aux")
    if failure is None and not in_graph:
        valid.fill_(3)
        phases.clear()
        capture.replay()
        assert phases == [("producer", False), *[("wait", False)] * 3, ("join", False)]
        _, mask = model._get_engram_input_buffers()
        assert mask.tolist() == [True, True, True, False, False, False, False, False]


@pytest.mark.parametrize(
    "valid_count,expected", [(0, [False] * 4), (2, [True, False, False, False]), (4, [True, False, True, True])]
)
def test_graph_producer_device_count_masks_padding_and_idle_ranks(runtime, monkeypatch, valid_count, expected):
    model = make_model()
    state = Mock(use_slot_cache=False, lookback_depth=2)
    state.ensure_cache.return_value = True
    state.return_value = torch.zeros(4, 2, 4, dtype=torch.int64)
    model.engram_hash = state
    for layer in model.layers:
        table = layer.engram.embed_tokens
        table.dp_size = table.tp_size = 1
        table.lookup = lambda indices, out: out.zero_()
    monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda hashes, **kwargs: hashes)
    buffers, mask = model._get_engram_input_buffers()
    model.prepare_engram(
        torch.tensor([12, 999, 13, 14]),
        torch.arange(4),
        torch.full((4, 2), -1),
        torch.tensor([0, 2, 4, 4, 4]),
        output_buffers=buffers,
        mask_output_buffer=mask,
        output_tokens=4,
        valid_token_count=torch.tensor([valid_count]),
    )
    assert mask[:4].tolist() == expected
    assert state.call_args.args[3].tolist() == [not value for value in expected]


@pytest.mark.parametrize("device_type", ["A2", "A3", "A5"])
def test_graph_producer_capability_excludes_slot_cache_and_collectives(runtime, monkeypatch, device_type):
    monkeypatch.setattr(
        device_config,
        "get_device_config",
        lambda: device_config.DeviceConfig(_device_type=getattr(device_config.AscendDeviceType, device_type)),
    )
    model = make_model()
    model.engram_offload_pool = None
    model.use_sequence_parallel = False
    model.engram_hash = SimpleNamespace(use_slot_cache=False)
    group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: group)
    for layer in model.layers:
        layer.engram.embed_tokens.dp_size = layer.engram.embed_tokens.tp_size = 1
        layer.engram.embed_tokens.edp_row_sharded = False
    assert model.can_capture_engram_producer()
    model._engram_overlap_enabled = False
    assert not model.can_capture_engram_producer()
    model._engram_overlap_enabled = True
    model._engram_remote_reader = object()
    assert not model.can_capture_engram_producer()
    model._engram_remote_reader = None
    for owner, field, disabled_value in (
        (model, "has_engram", False),
        (model, "use_sequence_parallel", True),
        (model.engram_hash, "use_slot_cache", True),
        (group, "world_size", 2),
        (model.layers[1].engram.embed_tokens, "dp_size", 2),
        (model.layers[1].engram.embed_tokens, "tp_size", 2),
    ):
        old = getattr(owner, field)
        setattr(owner, field, disabled_value)
        assert not model.can_capture_engram_producer(), field
        setattr(owner, field, old)
    model.engram_offload_pool = object()
    model.layers[1].engram.embed_tokens.tp_size = 4
    assert model.can_capture_engram_producer()
    model.engram_offload_pool = None
    for layer in model.layers:
        layer.engram.embed_tokens.tp_size = 4
        layer.engram.embed_tokens._codes_uva = object()
    assert not model.can_capture_engram_producer()
    model.layers[1].engram.embed_tokens._codes_uva = None
    assert not model.can_capture_engram_producer()

    for layer in model.layers:
        layer.engram.embed_tokens.tp_size = 1
        layer.engram.embed_tokens._codes_uva = None
        layer.engram.embed_tokens.dp_size, layer.engram.embed_tokens.edp_row_sharded = 16, True
    assert not model.can_capture_engram_producer()
    model._engram_edp_buffer = object()
    model._engram_overlap_enabled = False
    assert model.can_capture_engram_producer()


def test_single_stream_hbm_engram_direct_packed_and_fused_hash(runtime, monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import hash_state
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import EngramEpdBuffer

    calls, _, _, _ = runtime
    # 1) Direct-packed DeepEP fetch returns zero-copy MXFP8/E8M0 views.
    buf = object.__new__(EngramEpdBuffer)
    buf._closed, buf.tables, buf.max_tokens, buf.num_heads, buf.hidden = False, (None, None), 8, 2, 64
    raw_v = [torch.zeros((4, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
    raw_s = [torch.full((4, 2), 0x7F7F, dtype=torch.int16) for _ in range(2)]
    buf.runtime = Mock()
    buf.runtime.fetch.return_value = [(lambda v=v, s=s: (v, s)) for v, s in zip(raw_v, raw_s, strict=True)]
    fake_ids = SimpleNamespace(
        ndim=3, shape=(2, 4, 2), dtype=torch.int32, device=SimpleNamespace(type="npu"), is_contiguous=lambda: True
    )
    fetched = buf.fetch(fake_ids, direct_packed=True)
    for slot, (v, s) in enumerate(fetched):
        assert v.data_ptr() == raw_v[slot].data_ptr() and s.data_ptr() == raw_s[slot].data_ptr()
        assert s.shape == (4, 2, 2) and s.dtype == torch.uint8

    # 2) Single-stream in-graph capture runs on main stream, fused layer-first hash, zero staging buffers.
    state = object.__new__(hash_state.AscendNgramHashState)
    torch.nn.Module.__init__(state)
    state.use_slot_cache, state.lookback_depth, state.pad_id = False, 2, 2
    state.swa_cache_module = SimpleNamespace(block_size=128)
    state.multipliers = torch.ones((2, 4), dtype=torch.int64)
    state.primes = torch.ones((2, 3, 2), dtype=torch.int64)
    state.offsets = torch.zeros((2, 3, 2), dtype=torch.int64)
    state.token_map = torch.arange(16, dtype=torch.int32)
    state.ensure_cache = lambda: True

    hash_launch = Mock()
    monkeypatch.setattr(hash_state, "_REQUEST_INDEX", Mock())
    monkeypatch.setattr(hash_state, "_HASH_IDS", hash_launch)
    monkeypatch.setattr(model_mod, "engram_dead_mask", Mock(side_effect=AssertionError("eager mask")))

    model = make_model()
    model._engram_overlap_enabled, model._engram_use_packed_wkv = False, True
    model.engram_hash = state
    model._engram_edp_buffer = Mock(fetch=Mock(return_value=fetched))
    valid = torch.tensor([3], dtype=torch.int32)
    with model.captured_engram_inputs(
        torch.arange(4, dtype=torch.int32),
        torch.arange(4),
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 3, 3], dtype=torch.int32),
        valid,
    ) as inputs:
        assert set(inputs) == {"engram_lookups", "engram_mask"}
    hkw, _ = hash_launch.call_args.args
    assert hkw["FUSED_DEAD_MASK"] and hkw["HAS_VALID_COUNT"] and hkw["WRITE_MASK"] and hkw["LAYER_FIRST"]
    assert hkw["BLOCKED_MASK"]
    assert tuple(model._engram_edp_buffer.fetch.call_args.args[0].shape) == (2, 4, 6)
    assert model._engram_edp_buffer.fetch.call_args.kwargs["direct_packed"] is True
    assert model._engram_capture_stream is None and model._engram_input_buffers is None and calls == []


@pytest.mark.parametrize("dummy,ends", [(True, [0, 4]), (False, [0])])
def test_noncollective_idle_rank_publishes_padded_hbm_gate_inputs(runtime, dummy, ends):
    model = make_model()
    model.engram_hash = Mock(use_slot_cache=False)
    model._engram_overlap_enabled = False
    model._engram_edp_buffer = Mock()
    model._engram_use_packed_wkv = True
    for layer in model.layers:
        layer.engram.embed_tokens.dim = 64
    buffers, mask = model._get_engram_input_buffers()
    mask.zero_()
    for values, scales in buffers.values():
        values.view(torch.uint8).fill_(13)
        scales.fill_(99)

    result = model.prepare_engram_inputs(
        torch.arange(4),
        torch.arange(4),
        4,
        query_start_loc=torch.tensor(ends),
        cg_mode=CUDAGraphMode.NONE,
        force_dummy=dummy,
    )

    model._engram_edp_buffer.fetch.assert_not_called()
    assert result["engram_mask"][:4].all() and not result["engram_mask"][4:].any()
    for values, scales in result["engram_lookups"].values():
        assert values.shape[0] >= 4 and scales.shape[0] >= 4
        assert (values[:4].view(torch.uint8) == 0).all() and (scales[:4] == 127).all()
        assert (values[4:].view(torch.uint8) == 13).all() and (scales[4:] == 99).all()


def test_mask_wait_is_delayed_past_early_layer_compute(runtime):
    calls, _, _, _ = runtime
    model = make_model()
    model.use_sequence_parallel, model.engram_rotated = False, False
    model.hc_mult, model.aux_hidden_state_layers = 1, ()
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.norm = lambda values: values
    buffers, mask = model._get_engram_input_buffers()
    mask_event = torch.npu.Event()

    class Layer:
        def __init__(self, index):
            self.layer_idx = index
            self.engram = (lambda hidden, *args: hidden) if index else None

        def __call__(self, positions, hidden, pre_mix, *args, **kwargs):
            calls.append(("layer", self.layer_idx))
            return hidden, pre_mix

        def hc_collapse(self, hidden, pre_mix):
            return hidden[:, 0]

    model.layers = [Layer(0), Layer(1), Layer(2)]
    model.start_layer, model.end_layer = 0, len(model.layers)
    model.forward(
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 8),
        engram_lookups=buffers,
        engram_mask=mask,
        engram_mask_ready_event=mask_event,
    )
    assert calls.index(("layer", 0)) < calls.index(("wait_event", mask_event)) < calls.index(("layer", 1))
    assert calls.count(("wait_event", mask_event)) == 1


def test_v2_full_lookup_uses_capture_bucket_events_inside_forward_context(runtime):
    calls, context, _, available = runtime
    model = make_model()
    binding = model.prime_engram_v2_graph_inputs(4)
    available[0] = True
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    model.prepare_engram = Mock(return_value=({}, torch.zeros(2, dtype=torch.bool)))
    result = model.prepare_engram_inputs(torch.arange(2), torch.arange(2), 4, cg_mode=CUDAGraphMode.FULL)
    assert result["engram_pending"] is binding["engram_pending"]
    assert result["engram_mask_ready_event"] is binding["engram_mask_ready_event"]
    assert model.prepare_engram.call_args.kwargs["ready_events"] is binding["engram_pending"]


def test_dsv41_engram_wait_op_waits_and_handles_empty_or_missing_context(runtime):
    calls, context, _, context_available = runtime
    assert hasattr(torch.ops.vllm, "dsv41_engram_wait")
    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    expected = hidden.clone()
    model_mod.dsv41_engram_wait_fake(hidden, "model.pw_engram_wait", 1)

    # Eager call with no active forward context is a safe no-op.
    context_available[0] = False
    model_mod.dsv41_engram_wait(hidden, "model.pw_engram_wait", 1)
    assert calls == []

    # Active forward context with missing or empty state is a safe no-op.
    context_available[0] = True
    context.no_compile_layers = {}
    model_mod.dsv41_engram_wait(hidden, "model.pw_engram_wait", 1)
    context.no_compile_layers["model.pw_engram_wait"] = {}
    model_mod.dsv41_engram_wait(hidden, "model.pw_engram_wait", 1)
    assert calls == []

    # Populated PIECEWISE wait state waits mask + layer 1 once, then layer 2 only.
    mask_ev, ev1, ev2 = torch.npu.Event(), torch.npu.Event(), torch.npu.Event()
    state = {"mask": mask_ev, 1: ev1, 2: ev2}
    context.no_compile_layers["model.pw_engram_wait"] = state
    model_mod.dsv41_engram_wait(hidden, "model.pw_engram_wait", 1)
    assert calls == [("wait_event", mask_ev), ("wait_event", ev1)]
    assert list(state) == [2]

    model_mod.dsv41_engram_wait(hidden, "model.pw_engram_wait", 2)
    assert calls == [("wait_event", mask_ev), ("wait_event", ev1), ("wait_event", ev2)]
    assert state == {}
    torch.testing.assert_close(hidden, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "mode,breakable,pp_size,sp,overlap,expect_pw_mode,expect_registered",
    [
        (CUDAGraphMode.PIECEWISE, False, 1, False, True, True, True),
        (CUDAGraphMode.FULL_AND_PIECEWISE, False, 1, False, True, True, True),
        (CUDAGraphMode.PIECEWISE, False, 1, False, False, True, False),
        (CUDAGraphMode.PIECEWISE, True, 1, False, True, False, False),
        (CUDAGraphMode.PIECEWISE, False, 2, False, True, False, False),
        (CUDAGraphMode.PIECEWISE, False, 1, True, True, False, False),
        (CUDAGraphMode.FULL_DECODE_ONLY, False, 1, False, True, False, False),
    ],
)
def test_init_piecewise_engram_wait_guards(
    monkeypatch, mode, breakable, pp_size, sp, overlap, expect_pw_mode, expect_registered
):
    model = make_model()
    model.use_sequence_parallel = sp
    model._engram_overlap_enabled = overlap
    monkeypatch.setattr(model_mod, "is_breakable_cudagraph_enabled", lambda _cfg: breakable)
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: SimpleNamespace(world_size=pp_size))
    static_ctx: dict[str, object] = {}
    vc = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=mode, static_forward_context=static_ctx),
    )

    model._init_piecewise_engram_wait(vc, "model")

    assert model._pw_engram_mode is expect_pw_mode
    assert model._has_full_cudagraphs is mode.has_full_cudagraphs()
    if expect_registered:
        assert model.pw_engram_wait_layer_name == "model.pw_engram_wait"
        assert static_ctx["model.pw_engram_wait"] is model._pw_engram_wait_state
    else:
        assert model.pw_engram_wait_layer_name is None
        assert static_ctx == {}


@pytest.mark.parametrize("overlap_enabled", [True, False])
def test_piecewise_engram_overlap_prepares_on_aux_without_event_kwargs(runtime, monkeypatch, overlap_enabled):
    calls, context, aux, context_available = runtime
    model = make_model()
    model.use_sequence_parallel = False
    model.engram_offload_pool = None
    model.engram_hash = SimpleNamespace(use_slot_cache=False)
    for layer in model.layers:
        layer.engram.embed_tokens.dp_size = layer.engram.embed_tokens.tp_size = 1
        layer.engram.embed_tokens.edp_row_sharded = False
    model._engram_overlap_enabled = overlap_enabled
    monkeypatch.setattr(model_mod, "is_breakable_cudagraph_enabled", lambda _cfg: False)
    static_ctx: dict[str, object] = {}
    vc = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            static_forward_context=static_ctx,
        ),
    )
    model._init_piecewise_engram_wait(vc, "model")

    # Non-breakable PIECEWISE disables in-graph producer capture and omits ExternalEvents.
    assert not model.can_capture_engram_producer()
    primed = model.prime_engram_v2_graph_inputs(4)
    assert set(primed) == {"engram_lookups", "engram_mask"}

    context_available[0] = True
    context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    assert model._can_overlap_engram_preparation() is overlap_enabled

    seen_events: list[tuple[Any, Any]] = []

    def prepare(tokens, positions, lookback, query, slots, blocks, **kwargs):
        assert torch.npu.current_stream().name == ("aux" if overlap_enabled else "main")
        seen_events.append((kwargs["mask_ready_event"], kwargs["ready_events"]))

    model.prepare_engram = Mock(side_effect=prepare)
    first = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32),
        torch.arange(4),
        4,
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 4]),
        cg_mode=CUDAGraphMode.PIECEWISE,
    )
    second = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32),
        torch.arange(4),
        4,
        torch.full((2, 2), -1, dtype=torch.int32),
        torch.tensor([0, 4]),
        cg_mode=CUDAGraphMode.PIECEWISE,
    )
    # Dynamo kwargs remain fixed to {engram_lookups, engram_mask} in both steps.
    assert set(first) == set(second) == {"engram_lookups", "engram_mask"}
    if overlap_enabled:
        assert model._engram_prepare_stream is aux
        assert seen_events[0][0] is seen_events[1][0]
        assert seen_events[0][1] is seen_events[1][1]
        assert model._pw_engram_wait_state["mask"] is seen_events[1][0]
        assert model._pw_engram_wait_state[1] is seen_events[1][1][1]
        assert model._pw_engram_wait_state[2] is seen_events[1][1][2]
        model.retire_engram_lookups()
        assert model._pw_engram_wait_state == {}
        assert calls[-1] == ("join", "aux")
    else:
        assert model._engram_prepare_stream is None
        assert seen_events == [(None, None), (None, None)]
        assert model._pw_engram_wait_state == {}


def test_full_and_piecewise_keeps_external_events_for_full_and_clears_pw_state(runtime, monkeypatch):
    _, _, aux, _ = runtime
    model = make_model()
    model.use_sequence_parallel = False
    monkeypatch.setattr(model_mod, "is_breakable_cudagraph_enabled", lambda _cfg: False)
    vc = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            static_forward_context={},
        ),
    )
    model._init_piecewise_engram_wait(vc, "model")

    primed = model.prime_engram_v2_graph_inputs(4)
    assert primed["engram_graph_events"] is True
    assert primed["engram_pending"] is not None

    model.prepare_engram = Mock()
    pw_res = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32), torch.arange(4), 4, cg_mode=CUDAGraphMode.PIECEWISE
    )
    assert set(pw_res) == {"engram_lookups", "engram_mask"}
    assert model._engram_prepare_stream is aux
    assert set(model._pw_engram_wait_state) == {"mask", 1, 2}

    full_res = model.prepare_engram_inputs(
        torch.ones(4, dtype=torch.int32), torch.arange(4), 4, cg_mode=CUDAGraphMode.FULL
    )
    assert full_res["engram_graph_events"] is True
    assert model._pw_engram_wait_state == {}


def test_piecewise_forward_invokes_wait_op_before_each_engram_layer(runtime, monkeypatch):
    calls, context, _, context_available = runtime
    context_available[0] = True
    context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    model = make_model()
    model.use_sequence_parallel, model.engram_rotated = False, False
    model.hc_mult, model.aux_hidden_state_layers = 1, ()
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.norm = lambda values: values
    monkeypatch.setattr(model_mod, "is_breakable_cudagraph_enabled", lambda _cfg: False)
    static_ctx: dict[str, object] = {}
    vc = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.PIECEWISE,
            static_forward_context=static_ctx,
        ),
    )
    model._init_piecewise_engram_wait(vc, "model")
    context.no_compile_layers = static_ctx

    mask_ev, ev1, ev2 = torch.npu.Event(), torch.npu.Event(), torch.npu.Event()
    model._pw_engram_wait_state.update({"mask": mask_ev, 1: ev1, 2: ev2})
    buffers, mask = model._get_engram_input_buffers()
    mask[:4] = True

    class Layer:
        def __init__(self, index):
            self.layer_idx = index
            self.engram: Any = self._run_engram if index in (1, 2) else None

        def _run_engram(self, hidden, lookup, active_mask, rotation):
            assert hidden.shape[0] == lookup.shape[0] == active_mask.shape[0] == 4
            calls.append(("engram", self.layer_idx))
            return hidden + self.layer_idx

        def __call__(self, positions, hidden, pre_mix, *args, **kwargs):
            calls.append(("layer", self.layer_idx))
            return hidden, pre_mix

        def hc_collapse(self, hidden, pre_mix):
            return hidden[:, 0]

    model.layers = [Layer(0), Layer(1), Layer(2)]
    model.start_layer, model.end_layer = 0, len(model.layers)
    # CPU UTs cannot dispatch PrivateUse1 custom ops directly; bind the registered
    # op attribute to the real Python op implementation for end-to-end ordering verification.
    monkeypatch.setattr(torch.ops.vllm, "dsv41_engram_wait", model_mod.dsv41_engram_wait)

    out = model.forward(
        torch.arange(4),
        torch.arange(4),
        None,
        inputs_embeds=torch.ones(4, 8),
        engram_lookups=buffers,
        engram_mask=mask,
    )
    assert calls == [
        ("layer", 0),
        ("wait_event", mask_ev),
        ("wait_event", ev1),
        ("engram", 1),
        ("layer", 1),
        ("wait_event", ev2),
        ("engram", 2),
        ("layer", 2),
    ]
    assert model._pw_engram_wait_state == {}
    torch.testing.assert_close(out, torch.full((4, 8), 4.0))
