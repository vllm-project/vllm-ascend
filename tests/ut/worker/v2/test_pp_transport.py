# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from weakref import ref

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.sequence import IntermediateTensors

from vllm_ascend.worker.v2 import pp_transport
from vllm_ascend.worker.v2.pp_transport import (
    PPRecvRuntime,
    PPSendRuntime,
    resolve_spec_pp_support,
)


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY])
@pytest.mark.parametrize("updatable", [False, True])
def test_worker_preserves_graph_send_overlap_through_capture_replay_and_trimming(monkeypatch, mode, updatable):
    """Preserve graph and eager sends across replay, fallback, and output trimming."""
    from vllm_ascend.worker import worker as worker_mod
    from vllm_ascend.worker.v2 import aclgraph_utils as graph_mod

    ops = Mock()
    npu = SimpleNamespace(
        Stream=Mock(return_value=ops.send_stream),
        ExternalEvent=Mock(side_effect=[ops.first_event, ops.second_event]),
        is_current_stream_capturing=lambda: True,
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    config = SimpleNamespace(
        speculative_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(enable_sleep_mode=False),
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
    )
    manager = graph_mod.ModelAclGraphManager.__new__(graph_mod.ModelAclGraphManager)
    manager.is_last_pp_rank = False
    manager.ubatch_runner = None
    manager.cudagraph_mode = mode
    manager.vllm_config = config
    manager.update_stream = Mock()
    manager._pp_send_runtime = None
    manager._pp_send_events = {}
    runner = SimpleNamespace(
        cudagraph_manager=None,
        is_pooling_model=False,
        model_state=SimpleNamespace(attn_metadata={}),
        attn_groups=[],
    )
    manager.model_runner = runner
    runner.initialize_kv_cache = Mock(side_effect=lambda *args, **kwargs: setattr(runner, "cudagraph_manager", manager))
    worker = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    worker.model_runner = runner
    worker.vllm_config = config
    worker.cache_config = SimpleNamespace()
    worker.device = torch.device("cpu")
    worker.profiler = None
    worker._pp_send_runtime = None
    worker._pp_send_work = []
    monkeypatch.setattr(worker, "log_memory_stats", Mock())
    monkeypatch.setattr(worker_mod, "plan_layerwise_cache_reuse", lambda *args: None)
    monkeypatch.setattr(worker_mod, "ensure_kv_transfer_initialized", Mock())
    worker.initialize_from_config(
        SimpleNamespace(needs_kv_cache_zeroing=False, hash_block_size=128, cache_hit_alignment_tokens=128)
    )
    runtime = worker._pp_send_runtime
    assert isinstance(runtime, PPSendRuntime)
    assert manager._pp_send_runtime is runtime

    descs = [
        graph_mod.BatchExecutionDescriptor(
            CUDAGraphMode.FULL, size, size, uniform_token_count=1 if mode == CUDAGraphMode.FULL_DECODE_ONLY else None
        )
        for size in (4, 8)
    ]
    graph_output = IntermediateTensors({"hidden_states": torch.empty(8, 4), "residual": torch.empty(8, 4)})
    monkeypatch.setattr(graph_mod, "communicator_switch", nullcontext)
    monkeypatch.setattr(graph_mod, "_EXTRA_CTX", SimpleNamespace())
    monkeypatch.setattr(
        graph_mod, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    )
    monkeypatch.setattr(graph_mod.ModelCudaGraphManager, "_capture_stream", lambda *args: ops.capture_stream)

    def capture(self, model, *args, **kwargs):
        for desc in descs:
            self._capture_stream(desc)
            ops.copy_output(model())

    monkeypatch.setattr(graph_mod.ModelCudaGraphManager, "capture", capture)
    manager.capture(Mock(side_effect=lambda: ops.forward()), runner.model_state, None, None, None, [], None)
    assert ops.mock_calls == [
        call.forward(),
        call.first_event.wait(),
        call.first_event.reset(),
        call.copy_output(ops.forward.return_value),
        call.forward(),
        call.second_event.wait(),
        call.second_event.reset(),
        call.copy_output(ops.forward.return_value),
    ]
    assert manager._pp_send_events == dict(zip(descs, [ops.first_event, ops.second_event]))

    monkeypatch.setattr(graph_mod, "set_current_vllm_config", lambda *args: nullcontext())
    monkeypatch.setattr(graph_mod, "_get_graph_update_backend", lambda *args: None)
    monkeypatch.setattr(graph_mod, "use_updatable_graph", lambda *args: updatable)
    record_before_write = Mock()
    monkeypatch.setattr(runtime, "record_before_write", record_before_write)

    def replay(*args):
        desc = next(arg for arg in args if isinstance(arg, graph_mod.BatchExecutionDescriptor))
        event = manager._pp_send_events.get(desc)
        if event is not None:
            assert record_before_write.call_args == call(event)
        return graph_output

    monkeypatch.setattr(manager, "_graph_relay", Mock(side_effect=replay))
    monkeypatch.setattr(manager, "_updatable_graph_replay", Mock(side_effect=replay))
    pp = SimpleNamespace(
        is_first_rank=False, is_last_rank=False, isend_tensor_dict=Mock(return_value=[ops.metadata, ops.work])
    )
    monkeypatch.setattr(worker_mod, "get_pp_group", lambda: pp)
    monkeypatch.setattr(worker_mod, "get_tp_group", lambda: "tp")
    monkeypatch.setattr(worker_mod, "enable_sp", lambda *args: False)
    monkeypatch.setattr(worker_mod, "get_ascend_config", lambda: SimpleNamespace(msmonitor_use_daemon=False))
    device = _ReceiveDevice()
    worker._pp_recv_runtime = PPRecvRuntime(device, _make_receiver(device), {})
    send = Mock(side_effect=lambda tensors, submit: submit(tensors))
    monkeypatch.setattr(runtime, "send", send)

    def execute(scheduled, intermediate):
        assert intermediate["gathered"]
        if scheduled.desc is None:
            return IntermediateTensors({key: value[:2].clone() for key, value in graph_output.tensors.items()})
        return manager.run_fullgraph(scheduled.desc)[:2]

    runner.execute_model = execute
    for desc in (descs[0], None, descs[1]):
        assert worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=2, desc=desc)) is None

    assert record_before_write.call_args_list == [call(ops.first_event), call(ops.second_event)]
    assert send.call_count == 3
    assert pp.isend_tensor_dict.call_count == 3
    assert ops.metadata.wait.call_count == 0
    assert ops.work.wait.call_count == 0
    assert worker._pp_recv_runtime._active is None
    del manager._pp_send_events[descs[0]]
    assert worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=2, desc=descs[0])) is None
    assert record_before_write.call_count == 2
    assert send.call_count == 4


@pytest.mark.parametrize(
    "indexer_type,use_index_cache,pattern,expected",
    [
        ("full", True, "FFSF", True),
        ("full", True, "FFFF", False),
        ("full", False, "FFSF", False),
        ("shared", False, "FFFF", True),
        ("shared", True, "FFFF", True),
        ("shared", True, "FFSF", True),
    ],
)
def test_topk_boundary_combines_indexshare_and_indexcache(indexer_type, use_index_cache, pattern, expected):
    config = SimpleNamespace(
        num_hidden_layers=4,
        indexer_types=["full", "shared", indexer_type, "shared"],
        use_index_cache=use_index_cache,
        index_topk_pattern=pattern,
    )
    assert pp_transport.pp_stage_requires_topk_indices(config, 2) is expected
    assert not pp_transport.pp_stage_requires_topk_indices(config, 0)
    assert not pp_transport.pp_stage_requires_topk_indices(config, config.num_hidden_layers)


@pytest.mark.parametrize(
    "method,architecture,needs_aux",
    [
        ("mtp", "Qwen3_5ForConditionalGeneration", False),
        ("eagle3", "MiniMaxM3SparseForCausalLM", True),
        ("eagle3", "MiniMaxM3SparseForConditionalGeneration", True),
        ("dspark", "DeepseekV4ForCausalLM", True),
        ("dspark", "GlmMoeDsaForCausalLM", True),
    ],
)
@pytest.mark.parametrize("pp_size", [1, 2])
def test_resolve_spec_pp_support(method, architecture, needs_aux, pp_size):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(architecture=architecture),
        speculative_config=SimpleNamespace(method=method),
    )
    support = resolve_spec_pp_support(config)
    if pp_size == 1:
        assert support is None
    else:
        assert support.needs_aux_hidden_states is needs_aux


@pytest.mark.parametrize("method", [None, "ngram", "eagle3"])
def test_unregistered_spec_pp_support(method):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=SimpleNamespace(architecture="OtherModel"),
        speculative_config=SimpleNamespace(method=method) if method else None,
    )
    assert resolve_spec_pp_support(config) is None


def test_aux_buffer_includes_stage_boundary():
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4), start_layer=2, aux_hidden_state_layers=(0, 2, 4))
    factory = pp_transport.make_empty_intermediate_tensors(
        model, lambda batch, dtype, device: IntermediateTensors({"hidden_states": torch.zeros(batch, 4)})
    )
    tensors = factory(3, torch.float32, torch.device("cpu"))
    aux = pp_transport.get_pp_transport_tensors(tensors, pp_transport.PPTransportDataType.AUX_HIDDEN_STATES)
    assert len(aux) == 2
    assert all(t.shape == (3, 4) for t in aux)


def _make_config(
    architecture: str,
    *,
    method: str = "dspark",
    pipeline_parallel_size: int = 2,
):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
        ),
        model_config=SimpleNamespace(architecture=architecture),
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "KimiLinearForCausalLM",
        "KimiK3ForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ],
)
def test_kimi_k3_dspark_pp_supports_all_target_aliases(architecture):
    support = resolve_spec_pp_support(_make_config(architecture))

    assert support is not None
    assert support.needs_aux_hidden_states


@pytest.mark.parametrize(
    "config",
    [
        _make_config("KimiLinearForCausalLM", pipeline_parallel_size=1),
        _make_config("KimiK31ForConditionalGeneration", pipeline_parallel_size=1),
        _make_config("UnsupportedForPP"),
        _make_config("KimiLinearForCausalLM", method="eagle"),
        _make_config("KimiK31ForConditionalGeneration", method="eagle"),
    ],
)
def test_kimi_k3_dspark_pp_support_stays_scoped(config):
    assert resolve_spec_pp_support(config) is None


class _ReceiveDevice:
    def __init__(self):
        self.current = "compute"
        self.events = []

    def Stream(self):
        return "receive"

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous

    def Event(self):
        device = self

        class Event:
            complete = False

            def record(self, stream):
                device.events.append(("record_done", stream))

            def query(self):
                return self.complete

            def synchronize(self):
                device.events.append(("wait_done", device.current))
                self.complete = True

        return Event()

    def synchronize(self):
        self.events.append(("synchronize", self.current))


def _make_receiver(device):
    class Input:
        device = SimpleNamespace(type="npu")

        def record_stream(self, stream):
            device.events.append(("retain", stream))

    class Work:
        def __init__(self):
            self.waited = False

        def wait(self):
            assert not self.waited, "Transport must be waited exactly once"
            self.waited = True
            device.events.append(("wait", device.current))

    class Group:
        def irecv_tensor_dict(self, all_gather_group):
            device.events.append(("allocate_and_submit", device.current))
            assert all_gather_group == "tp"
            tensors = {"hidden_states": Input(), "batch": 7}

            def gather():
                device.events.append(("gather", device.current))
                tensors["gathered"] = True

            return tensors, [Work()], [gather]

    return Group()


def test_receive_submission_does_not_inherit_compute_stream_and_wait_is_lazy():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    tensors, handles, callbacks = runtime.receive("tp")
    assert device.current == "compute"
    assert device.events == [("allocate_and_submit", "receive")]
    assert callbacks == []
    assert "gathered" not in tensors
    handles[0].wait()
    handles[0].wait()
    assert tensors["gathered"]
    assert device.events == [
        ("allocate_and_submit", "receive"),
        ("wait", "compute"),
        ("retain", "compute"),
        ("gather", "compute"),
    ]
    runtime.drain()
    assert device.events[-1] == ("synchronize", "compute")


def test_drain_unconsumed_receive_waits_transport_without_starting_collectives():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    runtime.receive("tp")
    runtime.drain()
    assert device.events == [
        ("allocate_and_submit", "receive"),
        ("wait", "compute"),
        ("synchronize", "compute"),
    ]


def test_receive_cannot_replace_an_unconsumed_input():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    runtime.receive("tp")
    with pytest.raises(RuntimeError, match="Mark the preceding"):
        runtime.receive("tp")


def test_capacity_waits_for_oldest_consumer_before_allocating_next_input():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    for _ in range(2):
        _, handles, _ = runtime.receive("tp")
        handles[0].wait()
        runtime.mark_consumed()
    assert (len(runtime._pending) + int(runtime._active is not None)) == 2
    runtime.receive("tp")
    assert (len(runtime._pending) + int(runtime._active is not None)) == 2
    assert device.events[-2:] == [("wait_done", "compute"), ("allocate_and_submit", "receive")]
    runtime.drain()


def test_completed_input_is_reaped_without_backpressure():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    _, handles, _ = runtime.receive("tp")
    handles[0].wait()
    runtime.mark_consumed()
    runtime._pending[0].complete = True
    runtime.receive("tp")
    assert (len(runtime._pending) + int(runtime._active is not None)) == 1
    assert not any(event[0] == "wait_done" for event in device.events)
    runtime.drain()


@pytest.mark.parametrize("gather", [False, True])
def test_receive_budget_includes_all_slots_and_optional_reconstruction_workspace(gather):
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(
        device,
        _make_receiver(device),
        {"hidden_states": torch.empty(7, 4), "topk": torch.empty(7, 2, dtype=torch.int32)},
    )
    assert runtime.get_memory_budget_bytes(all_gather=gather) == (2 + int(gather)) * 7 * (4 + 2) * 4


def test_graph_write_events_follow_sends_on_the_send_stream():
    output = {"hidden_states": object()}
    ops = Mock()

    @contextmanager
    def send_stream(stream):
        assert stream is ops.stream
        ops.enter_send_stream()
        yield
        ops.exit_send_stream()

    npu = SimpleNamespace(
        Stream=Mock(return_value=ops.stream),
        Event=Mock(),
        current_stream=Mock(return_value="compute"),
        stream=send_stream,
    )
    ops.submit.return_value = [ops.metadata, ops.work]
    with patch.object(torch, "npu", npu, create=True):
        runtime = PPSendRuntime(torch.device("cpu"))
        runtime.record_before_write(ops.first)
        runtime.send(output, ops.submit)
        runtime.record_before_write(ops.second)
        runtime.drain()
    npu.Event.assert_not_called()
    assert ops.mock_calls == [
        call.enter_send_stream(),
        call.first.record(),
        call.exit_send_stream(),
        call.stream.wait_stream("compute"),
        call.enter_send_stream(),
        call.submit(output),
        call.work.wait(),
        call.exit_send_stream(),
        call.enter_send_stream(),
        call.second.record(),
        call.exit_send_stream(),
        call.stream.synchronize(),
    ]


@pytest.mark.parametrize("mode", list(CUDAGraphMode))
def test_send_runtime_excludes_configurations_with_piecewise_batches(mode):
    manager = SimpleNamespace(is_last_pp_rank=False, ubatch_runner=None, cudagraph_mode=mode)
    expected = mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY)
    assert pp_transport.supports_pp_send_overlap(manager) is expected


def test_consumed_receive_does_not_retain_payload_until_next_batch():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    tensors, handles, _ = runtime.receive("tp")
    payload = ref(tensors["hidden_states"])
    handles[0].wait()
    runtime.mark_consumed()
    assert len(runtime._pending) == 1
    assert not runtime._pending[0].query()
    del tensors, handles
    assert payload() is None


def test_mark_consumed_cannot_drop_unwaited_receive():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device), {})
    runtime.receive("tp")
    with pytest.raises(RuntimeError, match="Wait for the PP receive"):
        runtime.mark_consumed()
    assert runtime._active is not None
    assert not runtime._pending
    runtime.drain()
