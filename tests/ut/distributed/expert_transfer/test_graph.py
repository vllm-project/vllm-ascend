# SPDX-License-Identifier: Apache-2.0
import ctypes
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.distributed.expert_transfer.conditional_expert_graph import ConditionalExpertGraph, _bind_acl
from vllm_ascend.distributed.expert_transfer.decode_groups import DecodeSplitPlan
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import ACL_MEMCPY_HOST_TO_DEVICE


def test_conditional_replay_writes_flag_only_on_overflow():
    stream = Mock(npu_stream=23)
    binding = Mock()
    binding.manager.graph_load_stream = stream
    binding.load_first_graph_group.side_effect = [False, True, False]
    runtime = object.__new__(ConditionalExpertGraph)
    runtime.overflow_flag = torch.ones(1, dtype=torch.int64)
    runtime.acl = SimpleNamespace(rt=SimpleNamespace(memcpy_async=Mock(return_value=0)))

    for _ in range(3):
        runtime._prepare_and_select((binding, 4, 2, 37))

    assert binding.load_first_graph_group.call_count == 3
    runtime.acl.rt.memcpy_async.assert_called_once_with(37, 8, runtime.overflow_flag.data_ptr(), 8, 1, 23)
    stream.synchronize.assert_called_once_with()
    binding.fail_graph_callback.assert_not_called()


def test_grouped_replay_preserves_routes_and_only_loads_second_group_on_overflow(
    expert_factory, manager_factory, monkeypatch
):
    layer, _ = expert_factory()
    manager_factory(layer)
    binding = layer._expert_offload_binding
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda _: None, stream=lambda _: nullcontext()))
    load_resident = Mock(wraps=binding.load_resident)
    monkeypatch.setattr(binding, "load_resident", load_resident)
    routes_fit = [[0, 1], [1, 0]]
    routes_overflow = [[0, 1], [2, 3]]
    for routes, should_overflow in (
        (routes_fit, False),
        (routes_overflow, True),
        (routes_fit, False),
    ):
        load_resident.reset_mock()
        ids = torch.tensor(routes)
        num_ids = binding.stage_graph_routes(ids)
        assert binding.load_first_graph_group(num_ids, binding.top_k) is should_overflow
        for index, original_ids in enumerate(routes):
            if index == 1:
                binding.update_second_graph_group(())
            slots = binding.mapping.remap(ids[index])
            assert [binding.slot_to_expert[i] for i in slots.tolist()] == original_ids
        assert load_resident.call_count == (2 if should_overflow else 1)
        assert binding._pending_graph_transfer is None


def test_grouped_graph_observes_real_weighted_rows_once(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(cache_policy="lrc", cache_stats_log_interval=1)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    manager.graph_load_stream = native_runtime.stream
    manager.set_observation_batch(1, has_prefill=False)
    observe = Mock(wraps=binding.cache_policy.observe)
    binding.cache_policy.observe = observe
    ids = torch.tensor([[1, 0], [2, 3]])
    scores = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
    size = binding.stage_graph_routes(ids, scores)
    assert binding.load_first_graph_group(size, 2)
    binding.update_second_graph_group(())
    state = binding.cache_policy.layer_states[0]
    observe.assert_called_once_with(0, [[1, 0]], [[0.75, 0.25]])
    assert state.step == 1 and state.router_score[:4] == [0.25, 0.75, 0, 0]
    assert binding.cache_calls == 1


def test_graph_capacity_includes_speculative_and_padding_rows():
    manager = ExpertOffloadManager()
    manager.bindings = {"layer": SimpleNamespace(top_k=8, num_slots=68)}
    for tokens, uniform, expected in ((4, 4, True), (8, 4, True), (16, 4, True), (20, 4, False), (4, None, False)):
        desc = SimpleNamespace(num_tokens=tokens, uniform_token_count=uniform)
        assert manager._supports_graph_descriptor(desc) is expected
    descs = [SimpleNamespace(num_tokens=n, uniform_token_count=4) for n in (4, 8, 16, 20)]
    graph = SimpleNamespace(_capture_descs={"full": descs}, _candidates={(3, 0): descs[2:]})
    manager.prepare_graph_capture(graph, lambda: False)
    assert graph._capture_descs["full"] == descs[:3]
    assert graph._candidates[(3, 0)] == [descs[2]]


@pytest.mark.parametrize("runtime_error", [None, OSError, AttributeError, ModuleNotFoundError])
def test_wide_graph_capture_selects_conditional_when_runtime_supports_it(native_runtime, monkeypatch, runtime_error):
    manager = ExpertOffloadManager()
    manager.bindings = {"layer": SimpleNamespace(top_k=2, num_slots=2)}
    desc = SimpleNamespace(num_tokens=2, uniform_token_count=1)
    graph = SimpleNamespace(
        device=torch.device("cpu"),
        _capture_descs={"full": [desc]},
        _candidates={},
        capture=Mock(),
        run_fullgraph=Mock(),
    )
    capture_stream = object()
    monkeypatch.setattr(
        ctypes, "CDLL", Mock(return_value=object(), side_effect=OSError if runtime_error is OSError else None)
    )

    def initialize(runtime, device, library):
        if runtime_error is AttributeError:
            raise AttributeError("missing conditional API")
        if runtime_error is ModuleNotFoundError:
            raise ModuleNotFoundError("missing acl module", name="acl")
        runtime.capture_stream = capture_stream

    monkeypatch.setattr(ConditionalExpertGraph, "__init__", initialize)
    monkeypatch.setattr(ConditionalExpertGraph, "_probe", Mock())

    manager.prepare_graph_capture(graph, lambda: True)

    assert graph._capture_descs["full"] == [desc]
    if runtime_error is None:
        assert isinstance(manager.conditional_graph, ConditionalExpertGraph)
        native_runtime.npu._subscribe_report.assert_called_once_with(capture_stream)
    else:
        assert manager.conditional_graph is None
        native_runtime.npu._subscribe_report.assert_not_called()


@pytest.mark.parametrize("status", [200001, 200006, 207000, 107017])
def test_conditional_probe_falls_back_only_for_unsupported_status(native_runtime, monkeypatch, status):
    manager = ExpertOffloadManager()
    manager.bindings = {"layer": SimpleNamespace(top_k=2, num_slots=2)}
    desc = SimpleNamespace(num_tokens=2, uniform_token_count=1)
    graph = SimpleNamespace(
        device=torch.device("cpu"),
        _capture_descs={"full": [desc]},
        _candidates={},
        capture=Mock(),
        run_fullgraph=Mock(),
    )
    probe_graph = Mock()
    monkeypatch.setattr(native_runtime.npu, "NPUGraph", Mock(return_value=probe_graph), raising=False)
    monkeypatch.setattr(native_runtime.npu, "graph", Mock(return_value=nullcontext()), raising=False)
    library = SimpleNamespace(aclmdlRICondHandleCreate=Mock(return_value=status))
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=library))

    def initialize(runtime, device, library):
        runtime._capture_info = Mock()
        runtime._create_condition = _bind_acl(library, "aclmdlRICondHandleCreate")
        runtime._condition_pointer = Mock()

    monkeypatch.setattr(ConditionalExpertGraph, "__init__", initialize)

    if status == 107017:  # ACL_ERROR_RT_INVALID_HANDLE
        with pytest.raises(RuntimeError, match="aclmdlRICondHandleCreate failed: ACL error 107017"):
            manager.prepare_graph_capture(graph, lambda: True)
    else:
        manager.prepare_graph_capture(graph, lambda: True)
        assert graph._capture_descs["full"] == [desc]
        assert graph._capture_stream == manager.capture_stream

    library.aclmdlRICondHandleCreate.assert_called_once()
    probe_graph.reset.assert_called_once_with()
    assert manager.conditional_graph is None
    native_runtime.npu._subscribe_report.assert_not_called()


@pytest.mark.parametrize("uniform_token_count", [1, 4])
def test_decode_dispatch_respects_filtered_graph_capacity(uniform_token_count):
    manager = ExpertOffloadManager()
    manager.bindings = {"layer": SimpleNamespace(top_k=2, num_slots=4 * uniform_token_count)}
    descs = {
        n: BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=n * uniform_token_count,
            num_reqs=n,
            uniform_token_count=uniform_token_count,
        )
        for n in (1, 2, 4, 5)
    }
    graph = object.__new__(CudaGraphManager)
    graph._capture_descs = {CUDAGraphMode.FULL: list(descs.values())}
    graph._candidates = {(n * uniform_token_count, 0): [descs[4 if n == 3 else n]] for n in range(1, 6)}
    graph._decode_descs = {(uniform_token_count, 0, 1): [descs[1], descs[1], descs[2], descs[4], descs[4], descs[5]]}
    graph._graphs_captured = True
    graph._lora_dispatch_map = {}
    manager.prepare_graph_capture(graph, lambda: False)

    for n in (1, 2, 3, 4, 5):
        actual = graph.dispatch(n, n * uniform_token_count, uniform_token_count, 0)
        if n <= 2:
            assert actual == descs[n]
        elif n <= 4:
            assert actual == descs[4]
        else:
            assert actual.cg_mode == CUDAGraphMode.NONE
            assert actual.num_tokens == n * uniform_token_count


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_graph_replay_refreshes_experts_and_reuses_storage(expert_factory, manager_factory, native_runtime, dtype):
    layer, _ = expert_factory()
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    reference = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    addresses = (
        binding.topk_ids_cpu.data_ptr(),
        binding.mapping.host_map.data_ptr(),
        binding.mapping.device_map.data_ptr(),
    )
    desc = SimpleNamespace(num_tokens=1, uniform_token_count=1)
    capture = Mock(side_effect=lambda *a, **k: not manager.has_prefill)
    graph = SimpleNamespace(
        device=binding.device, _capture_descs={"full": [desc]}, _candidates={}, capture=capture, run_fullgraph=Mock()
    )
    manager.prepare_graph_capture(graph, lambda: True)
    assert graph.capture("model", progress_bar_desc="test") is True
    capture.assert_called_once_with("model", progress_bar_desc="test")
    assert graph._capture_stream(desc) is native_runtime.stream
    assert graph._capture_stream(desc) is native_runtime.stream
    for graph_mode, logical in (
        (True, [[4, 5]]),
        (True, [[1]]),
        (False, [[2, 3]]),
        (True, [[4]]),
        (True, [[0, 1]]),
        (True, [[2], [2]]),
    ):
        ids = torch.tensor(logical, dtype=dtype)
        expected_slots, _ = binding.plan_expert_loads(set(ids.reshape(-1).tolist()))
        if graph_mode:
            physical = binding.prepare_graph(ids)
            assert native_runtime.npu._launch_host_func.call_args.args[-1] == ids.numel()
        else:
            _, physical, _, _ = binding.prepare(layer, ids, torch.ones_like(ids, dtype=torch.float32))
        assert binding.slot_to_expert == expected_slots
        for name in binding.adapter.output_names:
            torch.testing.assert_close(binding.resident[name][physical.long()], reference[name][ids.long()])
        slots = binding.slot_to_expert
        assert binding.mapping.host_map.tolist() == [
            slots.index(eid) if eid in slots else -1 for eid in range(binding.num_experts)
        ]
        assert addresses == (
            binding.topk_ids_cpu.data_ptr(),
            binding.mapping.host_map.data_ptr(),
            binding.mapping.device_map.data_ptr(),
        )
    manager.unsubscribe_graph_streams()
    native_runtime.npu._subscribe_report.assert_called_once_with(native_runtime.stream)
    native_runtime.npu._unsubscribe_report.assert_called_once_with(native_runtime.stream)


def test_graph_padding_does_not_load_experts_or_change_real_outputs(
    expert_factory, manager_factory, native_runtime, load_hook_class, monkeypatch
):
    layer, _ = expert_factory(experts=102, top_k=6, slots=84)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    reference_weights = manager.full_pool.tensors["w13_weight"]
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    binding.device = SimpleNamespace(type="npu")
    monkeypatch.setattr(native_runtime.npu, "is_current_stream_capturing", lambda: True, raising=False)

    padding = torch.empty(12, dtype=torch.bool)
    runner = load_hook_class(
        "vllm_ascend/worker/v2/model_runner.py",
        "NPUModelRunner",
        {"prepare_padding_mask"},
        object,
        {},
    )()
    runner.input_buffers = SimpleNamespace(is_padding=padding)
    forward_context = SimpleNamespace(is_padding=padding)
    monkeypatch.setattr(
        "vllm_ascend.distributed.expert_transfer.expert_offload_manager.get_forward_context",
        lambda: forward_context,
        raising=False,
    )

    class ReferenceMoEMethod:
        def apply(self, layer, x, topk_weights, topk_ids, **kwargs):
            self.slots = topk_ids
            return x * (layer.w13_weight[topk_ids, 0, 0].float() * topk_weights).sum(dim=1, keepdim=True)

    method = load_hook_class(
        "vllm_ascend/distributed/expert_transfer/expert_offload_method.py",
        "ExpertOffloadMoEMethod",
        {"apply"},
        ReferenceMoEMethod,
        {"_EXTRA_CTX": SimpleNamespace(moe_comm_method=None), "torch": torch, "DecodeSplitPlan": DecodeSplitPlan},
    )()

    real_ids = torch.stack([torch.arange(84, 90).roll(row) for row in range(6)])
    real_weights = torch.arange(1, 7, dtype=torch.float32).repeat(6, 1) / 21
    x = torch.arange(1, 13, dtype=torch.float32)[:, None]
    expected = x[:6] * (reference_weights[real_ids, 0, 0].float() * real_weights).sum(dim=1, keepdim=True)

    for padding_start, expected_loads in ((90, 6), (96, 0)):
        # Simulate reuse of the same buffer after a batch with a different mask.
        padding.fill_(padding_start == 90)
        assert runner.prepare_padding_mask(6, 12).data_ptr() == padding.data_ptr()
        padding_ids = torch.arange(padding_start, padding_start + 6).repeat(6, 1)
        ids = torch.cat((real_ids, padding_ids)).to(torch.int32)
        native_runtime.calls.clear()
        output = method.apply(layer, x, real_weights.repeat(2, 1), ids)

        copies = [
            call for call in native_runtime.calls if isinstance(call, tuple) and call[0] == ACL_MEMCPY_HOST_TO_DEVICE
        ]
        # Contiguous expert copies may be coalesced; measure the transferred bytes.
        expert_bytes = sum(prepared.expert_bytes for prepared in binding.host_store.prepared.values())
        assert sum(size for _, size in copies) == expected_loads * expert_bytes
        assert set(range(84, 90)).issubset(binding.slot_to_expert)
        assert set(range(90, 102)).isdisjoint(binding.slot_to_expert)
        assert padding.tolist() == [False] * 6 + [True] * 6
        torch.testing.assert_close(method.slots[6:], method.slots[:1].expand(6, -1), rtol=0, atol=0)
        torch.testing.assert_close(output[:6], expected, rtol=0, atol=0)
        torch.testing.assert_close(output[6:], torch.zeros_like(expected), rtol=0, atol=0)


@pytest.mark.parametrize("graph_callback", [False, True])
def test_partial_transfer_failure_cannot_publish_residency(
    expert_factory, manager_factory, native_runtime, monkeypatch, graph_callback
):
    import acl  # type: ignore[import-not-found]

    layer, _ = expert_factory()
    manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    before = binding.slot_to_expert
    host_map = binding.mapping.host_map.clone()
    copy = acl.rt.memcpy_async
    copies = []

    def fail_second_copy(*args):
        copies.append(args)
        return 1 if len(copies) == 2 else copy(*args)

    monkeypatch.setattr(acl.rt, "memcpy_async", fail_second_copy)
    exit_worker = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(os, "_exit", exit_worker)
    if graph_callback:
        binding.topk_ids_cpu[:2].copy_(torch.tensor([4, 5], dtype=torch.int32))
        with pytest.raises(SystemExit):
            binding.update_graph(2)
        exit_worker.assert_called_once_with(1)
    else:
        slots, loads = binding.plan_expert_loads({4, 5})
        with pytest.raises(RuntimeError, match="asynchronous expert host copy failed"):
            binding.load_resident(slots, loads)
        exit_worker.assert_not_called()
    assert len(copies) == 2
    assert native_runtime.calls[-1] == "sync"
    assert binding.slot_to_expert == before
    torch.testing.assert_close(binding.mapping.host_map, host_map)
    assert binding.resident["w13_weight"][0].eq(5).all()  # The first expert really was overwritten.


def test_graph_callback_failure_exits_even_if_callback_exceptions_are_swallowed():
    program = textwrap.dedent("""
        import sys
        from contextlib import nullcontext
        from types import SimpleNamespace
        import torch
        from vllm_ascend.distributed.expert_transfer.expert_offload_manager import LayerOffloadBinding

        binding = LayerOffloadBinding.__new__(LayerOffloadBinding)
        binding.layer_name = "injected_failure"
        binding.device = "cpu"
        binding.manager = SimpleNamespace(graph_load_stream=None)
        binding.topk_ids_cpu = torch.tensor([4])
        binding.slot_to_expert = (0, 1)
        binding.cache_policy = None
        torch.npu = SimpleNamespace(set_device=lambda _: None, stream=lambda _: nullcontext())
        def fail(*args):
            raise RuntimeError("injected transfer failure")
        binding.load_resident = fail
        try:
            binding.update_graph(1)
        except BaseException:
            pass  # Model torch_npu clearing callback exceptions before continuing the graph.
        raise SystemExit(99)
    """)
    # Cold torch and vLLM imports can exceed 30 seconds on a loaded CPU runner.
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "terminating worker" in result.stdout + result.stderr


def test_lrc_graph_and_eager_share_history_and_victim_order(expert_factory, manager_factory, native_runtime):
    eager_layer, _ = expert_factory(cache_policy="lrc", slots=4)
    graph_layer, _ = expert_factory(cache_policy="lrc", slots=4)
    eager_manager, graph_manager = manager_factory(eager_layer), manager_factory(graph_layer)
    eager, graph = eager_layer._expert_offload_binding, graph_layer._expert_offload_binding
    eager.host_store.convert_to_native_layout(eager.adapter, "cpu")
    graph.host_store.convert_to_native_layout(graph.adapter, "cpu")
    desc = SimpleNamespace(num_tokens=2, uniform_token_count=1)
    graph_manager.prepare_graph_capture(
        SimpleNamespace(
            device=graph.device, _capture_descs={"full": [desc]}, _candidates={}, capture=Mock(), run_fullgraph=Mock()
        ),
        lambda: True,
    )
    addresses = (graph.topk_weights_cpu.data_ptr(), graph.observation_tokens_cpu.data_ptr())
    # One real token plus one padding row, then a smaller descriptor and an eager call.
    for logical, scores, real, use_graph in (
        ([[0, 1], [5, 5]], [[0.8, 0.2], [0.99, 0.99]], 1, True),
        ([[4, 0]], [[0.7, 0.3]], 1, True),
        ([[4, 0]], [[0.6, 0.4]], 1, False),
        ([[2, 3], [4, 5]], [[0.1, 0.9], [0.8, 0.2]], 2, True),
    ):
        ids, weights = torch.tensor(logical), torch.tensor(scores)
        eager_manager.set_observation_batch(real, has_prefill=False)
        graph_manager.set_observation_batch(real, has_prefill=False)
        _, physical_eager, _, _ = eager.prepare(eager_layer, ids, weights)
        physical_graph = graph.prepare_graph(ids, weights) if use_graph else graph.prepare(graph_layer, ids, weights)[1]
        assert graph.slot_to_expert == eager.slot_to_expert
        torch.testing.assert_close(physical_graph, physical_eager)
        left, right = eager.cache_policy.layer_states[0], graph.cache_policy.layer_states[0]
        assert left.step == right.step
        assert left.freq == right.freq and left.router_score == right.router_score
        assert left.last_used == right.last_used and left.recent_queue == right.recent_queue
        assert (left.ema == right.ema).all()
        for name in graph.adapter.output_names:
            torch.testing.assert_close(graph.resident[name], eager.resident[name])
    assert graph.cache_policy.layer_step(0) == 5
    assert addresses == (graph.topk_weights_cpu.data_ptr(), graph.observation_tokens_cpu.data_ptr())


def test_graph_lrc_uses_stream_snapshot_not_next_batch_metadata(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(cache_policy="lrc", slots=4)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    manager.graph_load_stream = native_runtime.stream
    # Delay callback execution until after the next batch has been prepared.
    native_runtime.npu._launch_host_func.side_effect = None
    manager.set_observation_batch(1, has_prefill=False)
    binding.prepare_graph(torch.tensor([[0, 1], [4, 5]]), torch.tensor([[0.7, 0.3], [0.9, 0.1]]))
    manager.set_observation_batch(2, has_prefill=False)
    binding.update_graph(4)
    state = binding.cache_policy.layer_states[0]
    assert state.step == 1 and state.freq == [1, 1, 0, 0, 0, 0]
    # Padding routes still need valid resident mappings, even though not observed.
    assert {0, 1, 4, 5} <= set(binding.slot_to_expert)


def test_capture_dummy_and_stale_graph_tail_do_not_pollute_history(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(cache_policy="lrc", slots=4)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    manager.graph_load_stream = native_runtime.stream
    manager.set_observation_batch(2, has_prefill=False)

    def capture():
        binding.prepare_graph(torch.tensor([[4, 5], [4, 5]]), torch.full((2, 2), 0.5))

    manager.capture(capture)
    assert binding.cache_policy.layer_step(0) == 0
    manager.set_observation_batch(1, has_prefill=False)
    binding.prepare_graph(torch.tensor([[0, 1]]), torch.tensor([[0.6, 0.4]]))
    state = binding.cache_policy.layer_states[0]
    assert state.step == 1 and state.freq == [1, 1, 0, 0, 0, 0]
    manager.set_observation_batch(0, has_prefill=True)
    binding.prepare_graph(torch.tensor([[4, 5]]), torch.tensor([[0.8, 0.2]]))
    assert binding.cache_policy.layer_step(0) == 1


def test_lrc_graph_without_router_term_skips_weight_buffer(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(cache_policy="lrc", cache_router_weight=0)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    manager.graph_load_stream = native_runtime.stream
    manager.set_observation_batch(1, has_prefill=False)
    binding.prepare_graph(torch.tensor([[4, 5]]))
    assert binding.cache_policy.layer_step(0) == 1 and binding.topk_weights_cpu is None
