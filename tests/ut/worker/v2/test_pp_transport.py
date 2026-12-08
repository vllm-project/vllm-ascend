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


@pytest.mark.parametrize("mode", list(CUDAGraphMode))
def test_worker_initializes_send_overlap_only_for_eager(monkeypatch, mode):
    from vllm_ascend.worker import worker as worker_mod

    manager = SimpleNamespace(is_last_pp_rank=False, ubatch_runner=None, cudagraph_mode=mode)
    runner = SimpleNamespace(
        cudagraph_manager=None,
        model=SimpleNamespace(model=SimpleNamespace(send_pp_topk_indices=False)),
    )
    runner.initialize_kv_cache = Mock(side_effect=lambda *args, **kwargs: setattr(runner, "cudagraph_manager", manager))
    worker = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    worker.model_runner = runner
    worker.vllm_config = SimpleNamespace(
        speculative_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(enable_sleep_mode=False),
        parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
    )
    worker.cache_config = SimpleNamespace()
    worker.device = torch.device("cpu")
    worker._pp_send_runtime = None
    monkeypatch.setattr(worker, "log_memory_stats", Mock())
    monkeypatch.setattr(worker_mod, "plan_layerwise_cache_reuse", lambda *args: None)
    monkeypatch.setattr(worker_mod, "ensure_kv_transfer_initialized", Mock())
    factory = Mock()
    monkeypatch.setattr(worker_mod, "PPSendRuntime", factory)

    worker.initialize_from_config(
        SimpleNamespace(needs_kv_cache_zeroing=False, hash_block_size=128, cache_hit_alignment_tokens=128)
    )

    if mode == CUDAGraphMode.NONE:
        factory.assert_called_once_with(worker.device)
        assert worker._pp_send_runtime is factory.return_value
    else:
        factory.assert_not_called()
        assert worker._pp_send_runtime is None
    assert not hasattr(manager, "_pp_send_runtime")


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
    runtime = PPRecvRuntime(device, _make_receiver(device))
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
    runtime = PPRecvRuntime(device, _make_receiver(device))
    runtime.receive("tp")
    runtime.drain()
    assert device.events == [
        ("allocate_and_submit", "receive"),
        ("wait", "compute"),
        ("synchronize", "compute"),
    ]


def test_receive_cannot_replace_an_unconsumed_input():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device))
    runtime.receive("tp")
    with pytest.raises(RuntimeError, match="Mark the preceding"):
        runtime.receive("tp")


def test_capacity_waits_for_oldest_consumer_before_allocating_next_input():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device))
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
    runtime = PPRecvRuntime(device, _make_receiver(device))
    _, handles, _ = runtime.receive("tp")
    handles[0].wait()
    runtime.mark_consumed()
    runtime._pending[0].complete = True
    runtime.receive("tp")
    assert (len(runtime._pending) + int(runtime._active is not None)) == 1
    assert not any(event[0] == "wait_done" for event in device.events)
    runtime.drain()


def test_eager_send_waits_for_producer_on_the_send_stream():
    output = {"hidden_states": object(), "residual": object()}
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
    ops.submit.return_value = [ops.metadata, ops.hidden_work, ops.residual_work]
    npu.Event.return_value = ops.done
    with patch.object(torch, "npu", npu, create=True):
        runtime = PPSendRuntime(torch.device("cpu"))
        runtime.send(output, ops.submit)
        runtime.drain()
    npu.Event.assert_called_once_with()
    assert not runtime._pending
    assert ops.mock_calls == [
        call.stream.wait_stream("compute"),
        call.enter_send_stream(),
        call.submit(output),
        call.hidden_work.wait(),
        call.residual_work.wait(),
        call.done.record(ops.stream),
        call.exit_send_stream(),
        call.stream.synchronize(),
    ]


@pytest.fixture
def pp_send_runtime(monkeypatch):
    npu = SimpleNamespace(
        Stream=Mock(),
        Event=Mock(side_effect=lambda: Mock(query=Mock(return_value=False))),
        current_stream=lambda: "compute",
        stream=lambda stream: nullcontext(),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    return PPSendRuntime(torch.device("cpu"))


def test_send_backpressure_waits_for_oldest_only_when_full(pp_send_runtime):
    submit = Mock(return_value=[Mock(), Mock()])
    for _ in range(pp_transport.PP_SEND_MAX_INFLIGHT_BATCHES):
        pp_send_runtime.wait_for_slot()
        pp_send_runtime.send({}, submit)
    oldest, newest = pp_send_runtime._pending
    oldest.synchronize.assert_not_called()
    newest.synchronize.assert_not_called()

    pp_send_runtime.wait_for_slot()

    oldest.synchronize.assert_called_once_with()
    newest.synchronize.assert_not_called()
    pp_send_runtime.send({}, submit)
    assert len(pp_send_runtime._pending) == pp_transport.PP_SEND_MAX_INFLIGHT_BATCHES
    assert pp_send_runtime._pending[0] is newest


@pytest.mark.parametrize("completed", [1, 2])
def test_completed_sends_are_reaped_without_backpressure(pp_send_runtime, completed):
    for _ in range(pp_transport.PP_SEND_MAX_INFLIGHT_BATCHES):
        pp_send_runtime.wait_for_slot()
        pp_send_runtime.send({}, Mock(return_value=[Mock(), Mock()]))
    events = list(pp_send_runtime._pending)
    for event in events[:completed]:
        event.query.return_value = True

    pp_send_runtime.wait_for_slot()

    assert len(pp_send_runtime._pending) == pp_transport.PP_SEND_MAX_INFLIGHT_BATCHES - completed
    for event in events:
        event.synchronize.assert_not_called()


@pytest.fixture
def pp_send_worker(monkeypatch, pp_send_runtime):
    from vllm_ascend.worker import worker as worker_mod

    worker = worker_mod.NPUWorker.__new__(worker_mod.NPUWorker)
    worker.log_memory_stats = Mock()
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(distributed_executor_backend="mp"))
    worker.profiler = None
    worker._pp_send_work = []
    worker._pp_send_runtime = pp_send_runtime
    worker._pp_recv_runtime = None
    worker.model_runner = SimpleNamespace(execute_model=Mock(), is_pooling_model=False)
    pp_group = SimpleNamespace(
        is_first_rank=True, is_last_rank=False, isend_tensor_dict=Mock(return_value=[Mock(), Mock(), Mock()])
    )
    monkeypatch.setattr(worker_mod, "get_ascend_config", lambda: SimpleNamespace(msmonitor_use_daemon=False))
    monkeypatch.setattr(worker_mod, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(worker_mod, "get_tp_group", lambda: "tp")
    monkeypatch.setattr(worker_mod, "enable_sp", lambda config: False)
    return worker, pp_group


def test_worker_bounds_sends_across_three_batches(pp_send_worker):
    worker, pp_group = pp_send_worker
    runtime = worker._pp_send_runtime
    outputs = [
        IntermediateTensors({"hidden_states": torch.empty(1, 4), "residual": torch.empty(1, 4)}) for _ in range(3)
    ]
    worker.model_runner.execute_model.side_effect = outputs
    scheduled = SimpleNamespace(total_num_scheduled_tokens=1)

    for _ in range(2):
        assert worker.execute_model(scheduled) is None
    oldest, newest = runtime._pending
    oldest.synchronize.assert_not_called()
    newest.synchronize.assert_not_called()

    order = Mock()
    order.attach_mock(oldest.synchronize, "wait_oldest")
    order.attach_mock(worker.model_runner.execute_model, "compute")

    assert worker.execute_model(scheduled) is None

    assert order.mock_calls == [call.wait_oldest(), call.compute(scheduled, None)]
    newest.synchronize.assert_not_called()
    assert len(runtime._pending) == pp_transport.PP_SEND_MAX_INFLIGHT_BATCHES
    assert runtime._pending[0] is newest
    assert pp_group.isend_tensor_dict.call_args_list == [
        call(output.tensors, all_gather_group="tp") for output in outputs
    ]
    assert worker._pp_send_work == []


def test_worker_skips_send_backpressure_without_forward(pp_send_worker, monkeypatch):
    worker, pp_group = pp_send_worker
    wait_for_slot = Mock()
    monkeypatch.setattr(worker._pp_send_runtime, "wait_for_slot", wait_for_slot)
    worker.model_runner.execute_model.return_value = None
    scheduled = SimpleNamespace(total_num_scheduled_tokens=0)

    assert worker.execute_model(scheduled) is None

    wait_for_slot.assert_not_called()
    worker.model_runner.execute_model.assert_called_once_with(scheduled, None)
    pp_group.isend_tensor_dict.assert_not_called()


@pytest.mark.parametrize("topk", [False, True])
@pytest.mark.parametrize("mode", list(CUDAGraphMode))
def test_send_runtime_excludes_unsafe_graph_modes_and_topk_transport(mode, topk):
    manager = SimpleNamespace(is_last_pp_rank=False, ubatch_runner=None, cudagraph_mode=mode)
    model = SimpleNamespace(model=SimpleNamespace(send_pp_topk_indices=topk))
    expected = not topk and mode == CUDAGraphMode.NONE
    assert pp_transport.supports_pp_send_overlap(manager, model) is expected


def test_consumed_receive_does_not_retain_payload_until_next_batch():
    device = _ReceiveDevice()
    runtime = PPRecvRuntime(device, _make_receiver(device))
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
    runtime = PPRecvRuntime(device, _make_receiver(device))
    runtime.receive("tp")
    with pytest.raises(RuntimeError, match="Wait for the PP receive"):
        runtime.mark_consumed()
    assert runtime._active is not None
    assert not runtime._pending
    runtime.drain()
