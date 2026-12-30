# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.compilation import breakable_cudagraph
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

from tests.ut.models.test_engram_multistream import make_model, mock_engram_runtime, remote_backend
from vllm_ascend import ascend_config
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.engram import hash_state, hixl
from vllm_ascend.models.deepseek_v41.engram import model_state as state_mod
from vllm_ascend.models.deepseek_v41.engram.hash_state import AscendNgramHashState
from vllm_ascend.ops.triton import engram_lookback


@pytest.fixture
def runtime(monkeypatch):
    calls, context, aux = mock_engram_runtime(monkeypatch)
    monkeypatch.setattr(hixl, "get_forward_context", lambda: context)
    context.graph = SimpleNamespace(capture_resources={})
    monkeypatch.setattr(
        hixl,
        "get_capture_resource",
        lambda key, factory: UpdatableGraph.get_capture_resource(context.graph, key, factory),
    )
    context.attn_metadata["swa"].query_start_loc = torch.tensor([0, 2, 4])
    context.is_padding = torch.zeros(4, dtype=torch.bool)
    return calls, context, aux


def make_hixl(*, dispatched=False):
    model = make_model()
    model.engram_hash.hash_tokens.return_value = torch.ones(2, 2, 4, dtype=torch.int32), torch.ones(2, dtype=torch.bool)
    backend = remote_backend(model, overlap=True)
    if dispatched:
        backend.graph_events = hixl.get_capture_resource(backend, backend._new_graph_events)
    return backend


def make_batch():
    return SimpleNamespace(
        num_tokens=2,
        num_tokens_after_padding=4,
        input_ids=torch.arange(4),
        positions=torch.arange(4),
        num_reqs=1,
        query_start_loc=torch.tensor([0, 2, 4]),
        idx_mapping=torch.tensor([0]),
        is_dummy=False,
    )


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
    calls, _, aux = runtime
    backend = make_hixl(dispatched=mode == CUDAGraphMode.FULL)
    backend.prepare(make_batch(), None, mode, dummy=False)
    events = backend.graph_events if mode == CUDAGraphMode.FULL else backend.eager_events
    assert backend.stream is aux
    assert ("reuse", "main") in calls and ("retain", "aux") in calls
    assert [call for call in calls if call[0] == "record"] == [("record", event, "aux") for event in events.values()]
    assert backend.mask[:4].tolist() == [True, True, False, False]
    for rows in backend.rows.values():
        assert rows[:2].all() and not rows[2:4].any()


@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, None])
def test_non_overlappable_modes_stay_synchronous(runtime, mode):
    backend = make_hixl()
    backend.prepare(make_batch(), None, mode, dummy=False)
    assert runtime[0] == []
    assert backend.rows[1][:2].all()


def test_dummy_steps_zero_buffers_and_skip_hashing(runtime):
    backend = make_hixl(dispatched=True)
    backend.mask.fill_(True)
    backend.rows[1].fill_(9)
    backend.prepare(make_batch(), None, CUDAGraphMode.FULL, dummy=True)
    backend.hash_state.hash_tokens.assert_not_called()
    backend.reader.copy_hashes.assert_not_called()
    assert not backend.mask[:4].any() and backend.mask[4:].all()
    assert not backend.rows[1][:4].any() and backend.rows[1][4:].eq(9).all()


def test_capacity_is_checked_before_submission(runtime):
    backend = make_hixl()
    batch = make_batch()
    batch.num_tokens_after_padding = 9
    with pytest.raises(ValueError, match="capacity"):
        backend.prepare(batch, None, CUDAGraphMode.FULL, dummy=False)
    assert runtime[0] == []


def test_failed_producer_drains_only_published_events(runtime):
    calls = runtime[0]
    backend = make_hixl(dispatched=True)
    event = backend.graph_events[1]
    backend.tables[2].lookup.side_effect = RuntimeError("producer")
    with pytest.raises(RuntimeError, match="producer"):
        backend.prepare(make_batch(), None, CUDAGraphMode.FULL, dummy=False)
    backend.finish(failed=True)
    assert calls[-3:] == [("join", "aux"), ("wait", event, "main"), ("reset", event, "main")]


def test_capture_creates_unsignaled_events_per_layer_and_graph(runtime):
    calls, context, _ = runtime
    backend = make_hixl()
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    backend.embed(1, 4)
    events = context.graph.capture_resources[backend]
    backend.embed(2, 4)
    context.graph = SimpleNamespace(capture_resources={})
    backend.embed(1, 4)
    next_events = context.graph.capture_resources[backend]
    assert not any(call[0] == "record" for call in calls)
    assert [call[1] for call in calls if call[0] == "wait"] == [events[1], events[2], next_events[1]]
    assert events[1] is not next_events[1]


def test_failed_execution_drains_only_unconsumed_events(runtime):
    calls, context, _ = runtime
    backend = make_hixl(dispatched=True)
    event = backend.graph_events[2]
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    backend.prepare(make_batch(), None, CUDAGraphMode.FULL, dummy=False)
    backend.embed(1, 4)
    calls.clear()
    backend.finish(failed=True)
    assert calls == [("join", "aux"), ("wait", event, "main"), ("reset", event, "main")]


@pytest.mark.parametrize("mode,waits", [(CUDAGraphMode.FULL, True), (CUDAGraphMode.PIECEWISE, False)])
def test_forward_only_waits_external_events_on_full_runs(runtime, mode, waits):
    calls, context, _ = runtime
    backend = make_hixl()
    context.cudagraph_runtime_mode = mode
    calls.clear()
    backend.embed(1, 4)
    if waits:
        event = context.graph.capture_resources[backend][1]
        assert calls == [("wait", event, "main"), ("reset", event, "main")]
    else:
        assert not context.graph.capture_resources and not calls


def make_state(monkeypatch, backend=None):
    monkeypatch.setattr("vllm_ascend.ops.triton.engram_lookback._gather_lookback_kernel", MagicMock())
    monkeypatch.setattr(
        state_mod, "triton", SimpleNamespace(next_power_of_2=lambda value: 1 << (value - 1).bit_length())
    )
    state = object.__new__(state_mod.EngramModelState)
    state.rope_state = None
    state.engram_model = SimpleNamespace(hixl_engram=backend)
    state.lookback_token_ids = torch.full((4, 2), -1, dtype=torch.int32)
    state._cg_mode = CUDAGraphMode.FULL
    return state


def test_state_gathers_lookback_before_hixl_lookup(runtime, monkeypatch):
    backend = make_hixl(dispatched=True)
    state = make_state(monkeypatch, backend)
    step = make_batch()
    reqs = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=torch.arange(32).view(4, 8)))

    def gather(window, mapping, query, positions, *args, **kwargs):
        assert torch.npu.current_stream().name == "main"
        assert query is step.query_start_loc and positions is step.positions
        window.fill_(3)

    engram_lookback._gather_lookback_kernel.__getitem__.return_value = gather
    assert state.prepare_inputs(step, reqs) == {}
    args = backend.hash_state.hash_tokens.call_args.args
    assert args[3] is state.lookback_token_ids and args[3].eq(3).all()
    assert args[2].tolist() == [0, 2]
    assert backend.mask[:4].tolist() == [True, True, False, False]


def test_state_dummy_capture_clears_mask_and_refills_window(runtime, monkeypatch):
    backend = make_hixl()
    state = make_state(monkeypatch, backend)
    state.lookback_token_ids.fill_(42)
    backend.mask.fill_(True)
    assert state.prepare_dummy_inputs(2, 4) == {}
    assert not backend.graph_events and not backend.mask[:4].any()
    assert state.lookback_token_ids.eq(-1).all()


def test_state_without_engram_window_is_passthrough(runtime, monkeypatch):
    state = make_state(monkeypatch)
    state.lookback_token_ids = None
    assert state.prepare_inputs(None, None) == {}
    assert state.prepare_dummy_inputs(1, 2) == {}


@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_producer_reuses_only_history(runtime, monkeypatch, dummy, mode):
    state = make_state(monkeypatch)
    state._cg_mode = mode
    captured = state.prepare_dummy_inputs(2, 4)
    step = make_batch()
    step.is_dummy = dummy
    reqs = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=torch.arange(32).view(4, 8)))
    inputs = state.prepare_inputs(step, reqs)
    assert set(inputs) == {"lookback_token_ids"}
    assert inputs["lookback_token_ids"] is captured["lookback_token_ids"]
    assert not runtime[0]


@pytest.mark.parametrize("indices", [[0, 1, 8, 9], []])
def test_pcp_history_uses_local_segment_positions(runtime, monkeypatch, indices):
    state = make_state(monkeypatch)
    step = make_batch()
    step.num_tokens = len(indices)
    step.positions = torch.tensor(indices)
    step.query_start_loc = torch.tensor([0, 2, 4])
    step.num_reqs = 2
    step.idx_mapping = torch.tensor([1, 1])
    reqs = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=torch.arange(32).view(2, 16)))
    inputs = state.prepare_inputs(step, reqs)
    launch = engram_lookback._gather_lookback_kernel.__getitem__.return_value
    if indices:
        args = launch.call_args.args
        assert args[1] is step.idx_mapping and args[2] is step.query_start_loc
        assert args[3][args[2][:-1]].tolist() == [0, 8]
        assert args[4] is reqs.all_token_ids.gpu
    else:
        launch.assert_not_called()
        assert inputs["lookback_token_ids"].eq(-1).all()


@pytest.mark.parametrize("failure", [None, "producer", "consumer"])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_layer_prefetch_and_wait_run_in_the_correct_segment(runtime, monkeypatch, failure, mode):
    calls, context, aux = runtime
    context.cudagraph_runtime_mode = mode
    # CPU graph doubles exercise stream ordering with super-kernel optimization disabled.
    monkeypatch.setattr(
        ascend_config,
        "_ASCEND_CONFIG",
        SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False), eplb_config=None),
    )
    monkeypatch.setattr(breakable_cudagraph, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(breakable_cudagraph, "get_forward_context", lambda: context)

    monkeypatch.setattr(breakable_cudagraph, "weak_ref_tensor", lambda value: value)
    monkeypatch.setattr(
        torch.cuda,
        "CUDAGraph",
        lambda: SimpleNamespace(capture_begin=lambda: None, capture_end=lambda: None, replay=lambda: None),
    )
    capture = BreakableCUDAGraphCapture()
    phases = []
    main = torch.npu.current_stream()

    def lookup(ids, rows, *, background):
        phases.append(("producer", capture._capturing))
        assert torch.npu.current_stream() is aux and background
        if failure == "producer":
            raise RuntimeError("producer")
        rows.copy_(ids.unsqueeze(-1))

    model = make_model()
    model._engram_prefetch_stream = aux
    layer = model.layers[1].engram
    layer.embed_tokens.lookup = lookup
    layer.init_staging(4, "cpu", aux)
    monkeypatch.setattr(main, "wait_event", lambda event: phases.append(("wait", capture._capturing)))
    ids = torch.ones(4, 4, dtype=torch.int32)

    def forward(*args, **kwargs):
        layer.prepare_embeddings(ids)
        if failure == "consumer":
            raise RuntimeError("consumer")
        return layer.embed(4, 4)

    model.forward = forward
    wrapper = SimpleNamespace(model=model, use_flashmla=False)
    expected = pytest.raises(RuntimeError, match=failure) if failure else nullcontext()
    with expected, capture:
        model_mod.AscendDeepseekV41LLMForCausalLM.forward(wrapper, ids, None)
    if failure:
        assert calls[-1] == ("join", "aux")
    in_graph = mode == CUDAGraphMode.FULL
    assert phases == [("producer", in_graph)] + ([("wait", in_graph)] if failure is None else [])
    assert calls[0] == ("reuse", "main")
    if failure is None and not in_graph:
        ids.fill_(3)
        phases.clear()
        capture.replay()
        assert phases == [("producer", False), ("wait", False)]
        assert layer.staged_rows.eq(3).all()


@pytest.mark.parametrize(
    "valid_count,expected", [(0, [False] * 4), (2, [True, False, False, False]), (4, [True, False, True, True])]
)
def test_graph_producer_masks_padding_and_idle_ranks(runtime, monkeypatch, valid_count, expected):
    model = make_model()
    for layer_id in model.local_engram_layer_ids:
        model.layers[layer_id].engram.init_staging(4, "cpu", None)
    state = model.engram_hash
    state.hash_tokens = AscendNgramHashState.hash_tokens.__get__(state)
    state.return_value = torch.zeros(4, 2, 4, dtype=torch.int32)
    context = runtime[1]
    context.is_padding = torch.arange(4) >= valid_count
    monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda ids, **kwargs: ids)
    mask, _ = model._prepare_engram(
        torch.tensor([1, IMAGE_SENTINEL_BASE_ID, 2, 3]), torch.arange(4), torch.full((2, 2), -1)
    )
    assert mask.tolist() == expected
    assert state.call_args.args[3].tolist() == [not keep for keep in expected]


def test_single_stream_hbm_engram_direct_packed_and_fused_hash(runtime, monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import EngramEpdBuffer

    calls, context, _ = runtime
    buf = object.__new__(EngramEpdBuffer)
    buf._closed, buf.max_tokens, buf.num_heads, buf.hidden = False, 8, 2, 64
    raw_v = [torch.zeros((4, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
    raw_s = [torch.full((4, 2), 0x7F7F, dtype=torch.int16) for _ in range(2)]
    buf.runtime = Mock()
    buf.runtime.fetch.return_value = [(lambda v=v, s=s: (v, s)) for v, s in zip(raw_v, raw_s, strict=True)]

    state = object.__new__(AscendNgramHashState)
    torch.nn.Module.__init__(state)
    state.lookback_depth, state.pad_id = 1, 2
    state.multipliers = torch.ones((2, 2), dtype=torch.int64)
    state.primes = torch.ones((2, 1, 2), dtype=torch.int64)
    state.offsets = torch.zeros((2, 1, 2), dtype=torch.int64)
    state.token_map = torch.arange(16, dtype=torch.int32)
    state.ensure_cache = lambda: True

    monkeypatch.setattr(hash_state, "_REQUEST_INDEX", Mock())
    monkeypatch.setattr(hash_state, "_HASH_IDS", Mock())
    model = make_model()
    model.engram_hash = state
    monkeypatch.setattr(hash_state, "image_sentinel_mask", Mock(side_effect=AssertionError("eager mask")))
    model._engram_use_packed_wkv = True
    buf.tables = tuple(SimpleNamespace(layer_hash_index=i) for i in range(2))
    buf.init_staging("cpu", packed=True, overlap=False)

    # Only substitute the device check. Exercise fetch's real layout checks.
    class DeviceIds(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    model._engram_edp_buffer = buf
    context.is_padding[3] = True
    _, hashes = model._prepare_engram(
        torch.arange(4, dtype=torch.int32).as_subclass(DeviceIds),
        torch.arange(4),
        torch.full((2, 1), -1, dtype=torch.int32),
    )
    hkw, _ = hash_state._HASH_IDS.call_args.args
    assert hkw["FUSED_DEAD_MASK"] and hkw["HAS_PADDING"] and hkw["WRITE_MASK"] and hkw["LAYER_FIRST"]
    assert hkw["is_padding_ptr"] is context.is_padding
    assert hkw["BLOCKED_MASK"]
    assert hashes.shape == (2, 4, buf.num_heads)
    for slot in range(2):
        values, scales = buf.embed(slot, 4)
        assert values.data_ptr() == raw_v[slot].data_ptr() and scales.data_ptr() == raw_s[slot].data_ptr()
        assert scales.shape == (4, 2, 2) and scales.dtype == torch.uint8
    assert calls == []


@pytest.mark.parametrize("dummy,ends", [(True, [0, 4]), (False, [0])])
def test_noncollective_idle_rank_publishes_padded_hbm_gate_inputs(runtime, dummy, ends):
    model = make_model()
    model.engram_hash.ensure_cache.return_value = not dummy
    model.engram_hash.dummy_hashes.return_value = torch.full((4, 2, 2), -1), torch.zeros(4, dtype=torch.bool)
    model._engram_edp_buffer = Mock(tables=[SimpleNamespace(layer_hash_index=i) for i in range(2)])
    model._engram_use_packed_wkv = True
    runtime[1].attn_metadata["swa"].query_start_loc = torch.tensor(ends)
    mask, _ = model._prepare_engram(torch.arange(4), torch.arange(4), None)
    assert mask.all()
    assert model._engram_edp_buffer.prepare_embeddings.call_args.args[0].eq(0).all()
    model.engram_hash.assert_not_called()


def test_lookup_wait_is_delayed_past_early_layer_compute(runtime):
    calls, context, _ = runtime
    model = make_model()
    model.use_sequence_parallel, model.engram_rotated = False, False
    model.hc_mult, model.aux_hidden_state_layers = 1, ()
    model.shared_attention_state = SimpleNamespace(reset=lambda: None)
    model.norm = lambda values: values
    model.hixl_engram = make_hixl()
    model.hixl_engram.prepare(make_batch(), None, context.cudagraph_runtime_mode, dummy=False)
    event = model.hixl_engram.eager_events[1]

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
    )
    assert calls.index(("layer", 0)) < calls.index(("wait_event", event)) < calls.index(("layer", 1))
    assert calls.count(("wait_event", event)) == 1


def test_v2_full_lookup_uses_selected_graph_events(runtime, monkeypatch):
    calls, context, _ = runtime
    backend = make_hixl()
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    rows = backend.embed(1, 4)
    event = context.graph.capture_resources[backend][1]
    assert calls == [("wait", event, "main"), ("reset", event, "main")]
    calls.clear()
    state = make_state(monkeypatch, backend)
    state.select_full_graph(context.graph)
    backend.prepare(make_batch(), None, CUDAGraphMode.FULL, dummy=False)
    assert rows.data_ptr() == backend.rows[1].data_ptr()
    assert ("record", event, "aux") in calls
