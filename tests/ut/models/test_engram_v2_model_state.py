# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.compilation import breakable_cudagraph
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

from vllm_ascend import ascend_config
from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.engram import hixl
from vllm_ascend.models.deepseek_v41.engram import model_state as state_mod
from vllm_ascend.models.deepseek_v41.engram.hash_state import AscendNgramHashState
from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram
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
    monkeypatch.setattr(hixl, "get_forward_context", lambda: context)
    context.attn_metadata = {"swa": SimpleNamespace(query_start_loc=torch.tensor([0, 2, 4]))}
    context.is_padding = torch.zeros(4, dtype=torch.bool)
    monkeypatch.setattr(
        model_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    )
    return calls, context, aux, context_available


def make_model():
    model = object.__new__(model_mod.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.has_engram, model.engram_dp_shared_memory = True, True
    model.engram_swa_prefix = "swa"
    model.hixl_engram = None
    model._mtp_hidden_buffer = None
    model.decoder_replay_layers = None
    model.engram_rotation = torch.eye(32)
    model.config = SimpleNamespace(engram_layer_ids=(1, 2), image_token_id=999)
    model.layers = [
        SimpleNamespace(engram=Mock(embed_tokens=SimpleNamespace(layer_hash_index=i - 1))) for i in range(3)
    ]
    return model


def make_hixl():
    reader = Mock()
    reader.copy_hashes.side_effect = lambda ids, *_: ids.numpy()
    tables = {
        i: SimpleNamespace(
            _remote_reader=reader,
            layer_hash_index=i - 1,
            n_hash_cols=4,
            part_n_hash_cols=4,
            head_start=0,
            dim=2,
            tp_size=1,
            dp_size=1,
            lookup=Mock(side_effect=lambda ids, rows, **kw: rows.fill_(1)),
        )
        for i in (1, 2)
    }
    state = Mock()
    state.hash_tokens.return_value = torch.ones(2, 2, 4, dtype=torch.int32), torch.ones(2, dtype=torch.bool)
    return hixl.HixlEngram(reader, tables, state, 8, "cpu", True)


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
    calls, _, aux, _ = runtime
    backend = make_hixl()
    backend.prepare(make_batch(), None, mode, dummy=False)
    events = backend.graph_events[4] if mode == CUDAGraphMode.FULL else backend.eager_events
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
    backend = make_hixl()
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


def test_failed_producer_resets_primed_bucket_events(runtime):
    calls = runtime[0]
    backend = make_hixl()
    backend.prime(4)
    backend.tables[2].lookup.side_effect = RuntimeError("producer")
    with pytest.raises(RuntimeError, match="producer"):
        backend.prepare(make_batch(), None, CUDAGraphMode.FULL, dummy=False)
    assert calls[-3:] == [("join", "aux"), *(("reset", event, "main") for event in backend.graph_events[4].values())]


def test_prime_registers_and_seeds_one_event_per_layer_and_bucket(runtime):
    calls = runtime[0]
    backend = make_hixl()
    backend.prime(4)
    events = backend.graph_events[4]
    assert calls == [("record", event, "main") for event in events.values()]
    backend.prime(4)
    backend.prime(8)
    assert backend.graph_events[4] is events
    assert events[1] is not backend.graph_events[8][1]


def test_retire_resets_all_captured_events(runtime):
    calls = runtime[0]
    backend = make_hixl()
    backend.prime(4)
    backend.prime(8)
    calls.clear()
    backend.finish(failed=False)
    assert calls == [("join", "aux")]
    backend.finish(failed=True)
    assert calls[2:] == [
        ("reset", event, "main") for bucket in backend.graph_events.values() for event in bucket.values()
    ]


@pytest.mark.parametrize("mode,waits", [(CUDAGraphMode.FULL, True), (CUDAGraphMode.PIECEWISE, False)])
def test_forward_only_waits_external_events_on_full_runs(runtime, mode, waits):
    calls, context, _, _ = runtime
    backend = make_hixl()
    backend.prime(4)
    context.cudagraph_runtime_mode = mode
    calls.clear()
    backend.embed(1, 4)
    event = backend.graph_events[4][1]
    assert calls == ([("wait", event, "main"), ("reset", event, "main")] if waits else [])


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


def test_state_gathers_lookback_before_hixl_lookup(runtime, monkeypatch):
    model = make_model()
    model.hixl_engram = make_hixl()
    state = make_state(model, monkeypatch)
    step = make_batch()
    reqs = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=torch.arange(32).view(4, 8)))

    def gather(window, mapping, query, positions, *args, **kwargs):
        assert torch.npu.current_stream().name == "main"
        assert query is step.query_start_loc and positions is step.positions
        window.fill_(3)

    engram_lookback._gather_lookback_kernel.__getitem__.return_value = gather
    assert state.prepare_inputs(step, reqs) == {}
    args = model.hixl_engram.hash_state.hash_tokens.call_args.args
    assert args[3] is state.lookback_token_ids and args[3].eq(3).all()
    assert args[2].tolist() == [0, 2]
    assert model.hixl_engram.mask[:4].tolist() == [True, True, False, False]


def test_state_dummy_capture_primes_and_refills_window(runtime, monkeypatch):
    model = make_model()
    model.hixl_engram = make_hixl()
    state = make_state(model, monkeypatch)
    state.lookback_token_ids.fill_(42)
    assert state.prepare_dummy_inputs(2, 4) == {}
    assert 4 in model.hixl_engram.graph_events
    assert state.lookback_token_ids.eq(-1).all()


def test_state_without_engram_window_is_passthrough(runtime, monkeypatch):
    state = make_state(make_model(), monkeypatch)
    state.lookback_token_ids = None
    assert state.prepare_inputs(None, None) == {}
    assert state.prepare_dummy_inputs(1, 2) == {}


@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE])
def test_graph_producer_reuses_only_history(runtime, monkeypatch, dummy, mode):
    state = make_state(make_model(), monkeypatch)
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
    state = make_state(make_model(), monkeypatch)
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
    capture = BreakableCUDAGraphCapture()
    phases = []
    main = torch.npu.current_stream()

    def lookup(ids, rows, *, background):
        phases.append(("producer", capture._capturing))
        assert torch.npu.current_stream() is aux and background
        if failure == "producer":
            raise RuntimeError("producer")
        rows.copy_(ids.unsqueeze(-1))

    layer = AscendEngram.__new__(AscendEngram)
    torch.nn.Module.__init__(layer)
    layer.embed_tokens = SimpleNamespace(
        dp_size=1,
        part_n_hash_cols=2,
        dim=1,
        lookup=lookup,
        wait_lookup=model_mod.AscendParallelEngramEmbedding.wait_lookup,
        gather_rows=lambda rows, count: rows[:count],
    )
    layer.init_staging(4, "cpu", aux)
    monkeypatch.setattr(main, "wait_event", lambda event: phases.append(("wait", capture._capturing)))
    ids = torch.ones(4, 2, dtype=torch.int32)

    def run():
        with capture:
            layer.prepare_embeddings(ids)
            layer.embed(4, 4)
            if failure == "consumer":
                raise RuntimeError("consumer")

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
    else:
        run()
    in_graph = mode == CUDAGraphMode.FULL
    assert phases == [("producer", in_graph)] + ([("wait", in_graph)] if failure != "producer" else [])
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
    state = Mock()
    state.hash_tokens = AscendNgramHashState.hash_tokens.__get__(state)
    state.return_value = torch.zeros(4, 2, 4, dtype=torch.int32)
    model.engram_hash = state
    context = runtime[1]
    context.is_padding = torch.arange(4) >= valid_count
    monkeypatch.setattr(model_mod, "gather_engram_hashes", lambda ids, **kwargs: ids)
    mask, _ = model._prepare_engram(
        torch.tensor([1, IMAGE_SENTINEL_BASE_ID, 2, 3]), torch.arange(4), torch.full((2, 2), -1)
    )
    assert mask.tolist() == expected
    assert state.call_args.args[3].tolist() == [not keep for keep in expected]


def test_only_hixl_uses_external_lookup():
    wrapper = model_mod.AscendDeepseekV41LLMForCausalLM.__new__(model_mod.AscendDeepseekV41LLMForCausalLM)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = make_model()
    assert wrapper.hixl_engram is None
    wrapper.model.hixl_engram = object()
    assert wrapper.hixl_engram is wrapper.model.hixl_engram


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
    state.lookback_depth, state.pad_id = 2, 2
    state.multipliers = torch.ones((2, 4), dtype=torch.int64)
    state.primes = torch.ones((2, 3, 2), dtype=torch.int64)
    state.offsets = torch.zeros((2, 3, 2), dtype=torch.int64)
    state.token_map = torch.arange(16, dtype=torch.int32)
    state.ensure_cache = lambda: True

    hash_launch = Mock()
    monkeypatch.setattr(hash_state, "_REQUEST_INDEX", Mock())
    monkeypatch.setattr(hash_state, "_HASH_IDS", hash_launch)
    monkeypatch.setattr(hash_state, "image_sentinel_mask", Mock(side_effect=AssertionError("eager mask")))
    model = make_model()
    model._engram_use_packed_wkv = True
    model.engram_hash = state
    buf.tables = tuple(SimpleNamespace(layer_hash_index=i) for i in range(2))
    buf.init_staging("cpu", packed=True, overlap=False)
    buf.fetch = Mock(return_value=fetched)
    model._engram_edp_buffer = buf
    runtime[1].is_padding[3] = True
    model._prepare_engram(
        torch.arange(4, dtype=torch.int32), torch.arange(4), torch.full((2, 2), -1, dtype=torch.int32)
    )
    hkw, _ = hash_launch.call_args.args
    assert hkw["FUSED_DEAD_MASK"] and hkw["HAS_PADDING"] and hkw["WRITE_MASK"] and hkw["LAYER_FIRST"]
    assert hkw["is_padding_ptr"] is runtime[1].is_padding
    assert hkw["BLOCKED_MASK"]
    assert tuple(buf.fetch.call_args.args[0].shape) == (2, 4, 6)
    assert buf.fetch.call_args.kwargs["direct_packed"] is True
    assert buf.embed(1, 4)[0].data_ptr() == raw_v[1].data_ptr()
    assert calls == []


@pytest.mark.parametrize("dummy,ends", [(True, [0, 4]), (False, [0])])
def test_noncollective_idle_rank_publishes_padded_hbm_gate_inputs(runtime, dummy, ends):
    model = make_model()
    model.engram_hash = Mock()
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
    calls, context, _, _ = runtime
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


def test_v2_full_lookup_uses_capture_bucket_events_inside_forward_context(runtime):
    calls, context, _, available = runtime
    backend = make_hixl()
    backend.prime(4)
    event = backend.graph_events[4][1]
    calls.clear()
    backend.prepare(make_batch(), None, CUDAGraphMode.FULL, dummy=False)
    available[0] = True
    context.cudagraph_runtime_mode = CUDAGraphMode.FULL
    rows = backend.embed(1, 4)
    assert rows.data_ptr() == backend.rows[1].data_ptr()
    assert calls.index(("record", event, "aux")) < calls.index(("wait", event, "main"))
    assert calls[-1] == ("reset", event, "main")
