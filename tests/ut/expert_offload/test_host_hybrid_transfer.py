"""Host admission, route conservation, and independent completion boundaries."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.expert_offload.reference_transfer_policy import HostTransferPolicy
from vllm_ascend.expert_offload.lrc_policy import LRCExpertCachePolicy


def config(**overrides):
    values = dict(balance_cpu_expert_us=70.0, balance_copy_us=450.0, balance_max_transfers=32)
    values.update(overrides)
    return SimpleNamespace(**values)


def planner(experts=16, slots=4, **kwargs):
    lrc = LRCExpertCachePolicy(num_layers=1, num_experts=experts, cache_size=slots, topk=4)
    return HostTransferPolicy(experts=experts, slots=slots, config=config(**kwargs), lrc=lrc)


def test_all_hits_and_no_legal_victim():
    p = planner(experts=8, slots=2)
    result = p.plan([[0, 1]], [[0.6, 0.4]], [0, 1] + [-1] * 6)
    assert not result.loads and result.cpu_ids == ((-1, -1),)
    result = p.plan([[0, 1, 2, 3]], [[0.25] * 4], [0, 1] + [-1] * 6)
    assert not result.loads and result.cpu_ids == ((-1, -1, 2, 3),)


def test_lrc_victims_protect_hits_and_conserve_every_route():
    p = planner(experts=16, slots=4, balance_cpu_expert_us=1.0, balance_copy_us=1.0)
    p.lrc.observe(0, [[2]] * 3)  # retain expert 2 over cold 1 and 3
    ids = [[0, 4, 5, 6, 7, 8, 9]]
    weights = [[0.1] * 7]
    original = [0, 1, 2, 3] + [-1] * 12
    result = p.plan(ids, weights, original)
    assert len(result.loads) == 3
    assert result.mapping[0] == 0  # active NPU hit must survive
    for row, ws, cpu_row, cpu_ws in zip(ids, weights, result.cpu_ids, result.cpu_weights):
        for eid, weight, cpu_eid, cpu_weight in zip(row, ws, cpu_row, cpu_ws):
            npu = result.mapping[eid] >= 0
            assert npu != (cpu_eid >= 0)
            assert (weight if npu else 0.0) + cpu_weight == weight
    assert original == [0, 1, 2, 3] + [-1] * 12  # plan does not publish live state


def test_pruned_routes_do_not_update_lrc_or_get_computed():
    p = planner(experts=8, slots=2, balance_copy_us=1.0, balance_max_transfers=1)
    result = p.plan([[2, 3, -1, 99]], [[0.0, 1.0, 1.0, 1.0]], [0, 1] + [-1] * 6)
    assert [e for _, e in result.loads] == [3]
    assert result.cpu_ids == ((-1, -1, -1, -1),)
    assert p.lrc.layer_states[0].freq[2] == 0


def test_free_slots_are_used_before_lrc_eviction():
    p = planner(experts=8, slots=3, balance_copy_us=1.0, balance_max_transfers=1)
    result = p.plan([[3]], [[1.0]], [0, -1, -1, -1, -1, -1, -1, -1])
    assert result.loads == ((1, 3),) and result.mapping[0] == 0


@pytest.mark.parametrize("bad", [[0, 0, -1, -1], [2, -1, -1, -1], [-2, -1, -1, -1]])
def test_invalid_mapping_is_rejected(bad):
    with pytest.raises(ValueError, match="slot"):
        planner(experts=4, slots=2).plan([[0]], [[1.0]], bad)


def test_consecutive_runtime_plans_observe_new_residency():
    p = planner(experts=8, slots=2, balance_copy_us=1.0, balance_max_transfers=1)
    first = p.plan([[2]], [[1.0]], [0, 1] + [-1] * 6)
    second = p.plan([[2, 3]], [[0.5, 0.5]], first.mapping)
    assert second.mapping[2] == first.mapping[2]
    assert [e for _, e in second.loads] == [3]
    assert p.lrc.layer_step(0) == 2


def test_cpp_lrc_matches_python_over_repeated_plans():
    pytest.importorskip("_vllm_ascend_lrc")
    import random

    from vllm_ascend.expert_offload.lrc_policy import CppLRCExpertCachePolicy

    rng = random.Random(21)
    py = planner(experts=16, slots=4, balance_copy_us=1.0, balance_max_transfers=1)
    native = HostTransferPolicy(
        experts=16,
        slots=4,
        config=py.config,
        lrc=CppLRCExpertCachePolicy(num_layers=1, num_experts=16, cache_size=4, topk=4),
    )
    mapping = [0, 1, 2, 3] + [-1] * 12
    for _ in range(100):
        ids = [[rng.randrange(16) for _ in range(4)] for _ in range(3)]
        weights = [[rng.random() for _ in row] for row in ids]
        a, b = py.plan(ids, weights, mapping), native.plan(ids, weights, mapping)
        assert a == b
        mapping = a.mapping


def test_graph_capture_defers_planning_and_keeps_weight_output_waits_separate(monkeypatch):
    from vllm_ascend.expert_offload.cpu_backend import kt_kernel_backend as kt
    from vllm_ascend.expert_offload.cpu_backend import poll_submission

    operations, contexts = [], []

    class Event:
        npu_event = 1

        def reset(self, stream):
            operations.append(("reset", self))

        def wait(self, stream):
            stream.wait_event(self)

    class Stream:
        def record_event(self, event):
            operations.append(("record", event))

        def wait_event(self, event):
            operations.append(("wait", event))

    main, inputs = Stream(), Stream()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=Event, stream=lambda _: nullcontext()), raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(ExternalEvent=Event)))
    monkeypatch.setattr(kt, "_current_stream", lambda _: main)
    monkeypatch.setattr(kt, "_shared_cpu_graph_stream", lambda _: inputs)

    def context():
        ready = Event()
        ctx = SimpleNamespace(ready=ready)
        ctx.stage = lambda stream: (ready.reset(stream), operations.append(("mapping_d2h", ctx)))
        contexts.append(ctx)
        return ctx

    def publish(backend, hidden, ready, context):
        assert context is contexts[-1]
        assert operations[-1][0] == "inputs_d2h"
        operations.append(("publish", ready))
        return torch.zeros_like(hidden)

    monkeypatch.setattr(poll_submission, "record_submission", publish)
    backend = kt.KtKernelCPUExpertBackend.__new__(kt.KtKernelCPUExpertBackend)
    backend._require_graph_methods = lambda: None
    backend._pin_graph_batch_size = lambda _: None
    backend._poll_sequence_slots = []
    backend._graph_tasks = []
    backend._host_transfer = SimpleNamespace(context=context)
    backend._wrapper = SimpleNamespace(
        copy_inputs_to_cpu_buffers=lambda *_: operations.append(("inputs_d2h", None)),
    )
    for _ in range(2):
        task = backend._submit_graph(torch.zeros(1, 4), torch.zeros(1, 2, dtype=torch.int64), torch.ones(1, 2))
        output = task._output_ready
        assert operations.index(("reset", output)) < operations.index(("publish", output))
        assert operations.index(("reset", contexts[-1].ready)) < operations.index(("publish", output))
        operations.clear()
        task.join_input_stream()  # Early prefetch joins the same captured branch.
        task.wait_for_weights()
        task.wait_for_weights()
        assert operations == [("wait", task._input_published_event), ("wait", contexts[-1].ready)]
        assert ("wait", output) not in operations
        operations.clear()
        task.wait()
        assert operations == [("wait", output)]
        operations.clear()
    assert contexts[0] is not contexts[1]


def test_graph_without_poll_library_fails_before_recording_work():
    from vllm_ascend.expert_offload.cpu_backend.kt_kernel_backend import KtKernelCPUExpertBackend

    backend = KtKernelCPUExpertBackend.__new__(KtKernelCPUExpertBackend)
    backend._require_graph_methods = lambda: None
    with pytest.raises(RuntimeError, match="requires the shared NZ native dispatcher"):
        backend._submit_graph(None, None, None)


def test_eager_submit_reuses_channel_and_only_publishes_active_rows(monkeypatch):
    from vllm_ascend.expert_offload import native_prefetch
    from vllm_ascend.expert_offload.cpu_backend import kt_kernel_backend as kt, native_submission, poll_submission

    operations = []

    class ValueEvent:
        npu_event = 1

        def reset(self, stream):
            operations.append(("reset", self))

        def wait(self, stream):
            operations.append(("wait", self))

    # Exercise the production submit entry, slice copies and publication with
    # CPU tensors. The separate native test consumes these same descriptors.
    for name in ("empty", "empty_like", "zeros"):
        factory = getattr(torch, name)

        def unpinned(*args, _factory=factory, **kwargs):
            kwargs.pop("pin_memory", None)
            return _factory(*args, **kwargs)

        monkeypatch.setattr(torch, name, unpinned)
    monkeypatch.setattr(native_prefetch, "NativePrefetchReadyEvent", ValueEvent)
    worker = native_submission.NativePollWorker.__new__(native_submission.NativePollWorker)
    worker._arm_host = False
    worker.channels = []
    worker.engine = Mock()
    worker.engine.add.return_value = 0
    worker._register_dma_layer = Mock(return_value=0)
    manager = object()
    fields = ["w13", "w2", "w13_weight_scale", "w2_weight_scale"]
    plan = SimpleNamespace(fields=[(None, None, None, name) for name in fields],
                           native_dma_table=lambda: ([1, 2, 3, 4], None, None, None, None))
    worker._dma_layers = {(id(manager), 0): (0, plan)}
    monkeypatch.setitem(sys.modules, "kt_kernel", SimpleNamespace(
        kt_kernel_ext=SimpleNamespace(native_cpu_handle=lambda _: 1)))
    monkeypatch.setattr(poll_submission, "_WORKER", worker)
    monkeypatch.setattr(kt, "_graph_capture_active", lambda: False)
    stream = Mock()
    monkeypatch.setattr(kt, "_current_stream", lambda _: stream)
    backend = kt.KtKernelCPUExpertBackend.__new__(kt.KtKernelCPUExpertBackend)
    backend.config = SimpleNamespace(max_num_tokens=4, hidden_size=3, top_k=2, layer_idx=0)
    backend._in_flight = backend._eager_submission = None
    backend._wrapper = SimpleNamespace(cpu_infer=1,
                                       moe=SimpleNamespace(weight_pointers=lambda: [1, 2, 3, 4],
                                                           forward_task=Mock(return_value=(2, 3))))
    backend._host_transfer = SimpleNamespace(layer_idx=0, native_planner=object(),
                                             layer=SimpleNamespace(log2phy=torch.tensor([1, -1, 0])),
                                             manager=manager)
    prediction = SimpleNamespace(host_flag=torch.zeros(1, dtype=torch.int32), demand_generation=None)
    prediction_state = SimpleNamespace(stage=Mock(return_value=prediction))
    monkeypatch.setattr(native_prefetch, "native_prefetch_state", lambda *_: prediction_state)
    other_stream = None
    for generation, rows in enumerate([4, 1, 2, 0], 1):
        if rows == 2:
            other_stream, stream = stream, Mock()
        hidden = torch.full((rows, 3), float(generation))
        ids = torch.full((rows, 2), generation % 3, dtype=torch.int32)
        weights = torch.full((rows, 2), generation / 8, dtype=torch.bfloat16)
        task = backend.submit(layer_idx=0, hidden_states=hidden, topk_ids=ids, topk_weights=weights)
        site = task._host_context
        assert site is backend._eager_submission
        worker.engine.add.assert_called_once()
        registered = worker.engine.add.call_args.args
        assert registered[8] == 4 and registered[-1] == site.rows.data_ptr()
        assert backend._wrapper.moe.forward_task.call_args.args[0] == registered[-1]
        assert site.host_flag.item() == generation and site.rows.item() == rows
        if generation in (1, 3):
            mgr = SimpleNamespace(moe_layers=[object()], _prefetch_demand_context=site)
            native_prefetch.stage_native_prefetch(mgr, 0, (weights, ids), False)
            assert prediction.demand_generation.item() == generation
            assert prediction_state.stage.call_args.args[-1] == site.native_channel
        torch.testing.assert_close(site.inputs[:rows], hidden.bfloat16())
        torch.testing.assert_close(site.ids[:rows], ids.long())
        torch.testing.assert_close(site.weights[:rows], weights.float())
        torch.testing.assert_close(site.mapping, backend._host_transfer.layer.log2phy)
        assert operations == [("reset", site.ready), ("reset", site.output_ready)]
        site.result[:rows].fill_(generation)
        task.wait_for_weights()
        task.wait_for_weights()
        output = task.wait()
        assert task.host_mapped_result and output.shape == (rows, 3)
        torch.testing.assert_close(output, hidden.bfloat16())
        assert operations[2:] == [("wait", site.ready), ("wait", site.output_ready)]
        assert backend._in_flight is None
        operations.clear()
    stream.wait_stream.assert_called_once_with(other_stream)
