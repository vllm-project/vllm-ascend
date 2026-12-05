# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU certificates/state-machine tests; these do not establish NPU correctness."""

import gc
import weakref
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.device_allocator import graph_reuse as module
from vllm_ascend.device_allocator.graph_reuse import (
    SleepGraphReuse,
    graph_offload_requested,
    graph_resource_signature,
    reuse_unsupported_reason,
)
from vllm_ascend.device_allocator.sleep_mem_optimized import SleepWakeupManager, serialized_model_execution
from vllm_ascend.device_allocator.sleep_mode_backend import CaMemBackend


class _DeclaredModel(torch.nn.Linear):
    @classmethod
    def supports_sleep_graph_offload(cls, config):
        return config.hf_text_config.model_type == "qwen2"


@pytest.fixture
def case(monkeypatch):
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type="qwen2"),
        is_multimodal_model=False,
        use_mla=False,
    )
    config = SimpleNamespace(
        model_config=model_config,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[1, 2, 4, 8]
        ),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            enable_expert_parallel=False,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    backend = type("AscendAttentionBackend", (), {"__module__": "vllm_ascend.attention.attention_v1"})
    graph = SimpleNamespace(
        capture_resources={"workspace": torch.zeros(4)}, tasks=[SimpleNamespace(handle=object(), event=object())]
    )
    runner = SimpleNamespace(
        model=_DeclaredModel(4, 4, bias=False, dtype=torch.bfloat16),
        attn_groups=[[SimpleNamespace(backend=backend)]],
        cudagraph_manager=SimpleNamespace(
            graphs={1: graph},
            capture_sizes=[1, 2, 4, 8],
            sleep_reuse_capture_ready=True,
            hidden_states=None,
            aux_hidden_states=[],
        ),
    )
    allocator = SimpleNamespace(
        allocator_and_pools={"cudagraph": [(SimpleNamespace(id=(0, 7)), object())]},
        pointer_to_data={},
    )
    monkeypatch.setattr(module.CaMemAllocator, "get_instance", lambda: allocator)
    monkeypatch.setattr(
        module, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda capability: True)
    )
    monkeypatch.setattr(
        module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
    )
    monkeypatch.setattr(SleepGraphReuse, "unanimous", staticmethod(lambda local: local))
    group = SimpleNamespace(device_group=object())
    yield SimpleNamespace(config=config, runner=runner, graph=graph, allocator=allocator, group=group)


def controller(case):
    return SleepGraphReuse(case.config, lambda: case.runner)


def test_undeclared_model_keeps_graphs_resident(case, monkeypatch):
    # The checkpoint still reports Qwen2, but the loaded model has not opted in.
    case.runner.model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    case.runner.cudagraph_manager.sleep_reuse_capture_ready = False
    case.allocator.allocator_and_pools.clear()
    inventory = MagicMock()
    monkeypatch.setattr(module, "graph_resource_signature", inventory)
    reuse = controller(case)
    assert not reuse.prepare_sleep(2, (case.group,))
    assert reuse.reason == "model_not_validated"
    inventory.assert_not_called()


def test_partial_wake_and_repeated_sleep_are_explicit(case):
    reuse = controller(case)
    assert reuse.allow_sleep(2)
    assert reuse.prepare_sleep(2, (case.group,))
    assert not reuse.allow_sleep(2)
    assert not reuse.complete_after(["weights"])
    reuse.note_restored(["weights"])
    assert reuse.state == "PARTIAL"
    assert reuse.complete_after(["kv_cache"])
    reuse.note_restored(["kv_cache"])
    assert reuse.can_replay((case.group,))
    reuse.finish()
    assert reuse.state == "READY" and reuse.reuses == 1
    assert reuse.allow_sleep(1)


def test_reverse_tag_order_waits_for_all_pools(case):
    reuse = controller(case)
    reuse.prepare_sleep(1, ())
    reuse.note_restored(["kv_cache"])
    assert reuse.pending_tags == {"weights"}
    assert not reuse.complete_after(["kv_cache"])
    assert reuse.complete_after(["weights"])


@pytest.mark.parametrize(
    "change", ["graph", "event", "communicator", "pool", "extra_pool", "missing_pool", "capture_sizes", "backend"]
)
def test_changed_resource_cannot_replay(case, change):
    reuse = controller(case)
    reuse.prepare_sleep(1, (case.group,))
    if change == "graph":
        case.runner.cudagraph_manager.graphs = {1: SimpleNamespace(capture_resources={}, tasks=[])}
    elif change == "event":
        case.graph.tasks[0].event = object()
    elif change == "communicator":
        case.group.device_group = object()
    elif change == "pool":
        case.allocator.allocator_and_pools["cudagraph"] = [(SimpleNamespace(id=(0, 8)), object())]
    elif change == "extra_pool":
        case.allocator.allocator_and_pools["cudagraph"].append((SimpleNamespace(id=(0, 8)), object()))
    elif change == "missing_pool":
        case.allocator.allocator_and_pools.pop("cudagraph")
    elif change == "capture_sizes":
        case.config.compilation_config.cudagraph_capture_sizes = [1]
    else:
        case.runner.attn_groups[0][0].backend = type("OtherBackend", (), {})
    assert not reuse.can_replay((case.group,))


def test_workspace_replacement_invalidates_but_weight_values_may_change(case):
    # Read the actual CPU tensor's address/layout through a simulated NPU device
    # property, without running any NPU kernels.
    with patch.object(torch.Tensor, "device", new_callable=PropertyMock, return_value=SimpleNamespace(type="npu")):
        before = graph_resource_signature(case.config, case.runner, ())
        with torch.no_grad():
            case.runner.model.weight.add_(1)
        assert before == graph_resource_signature(case.config, case.runner, ())
        case.graph.capture_resources["workspace"] = torch.zeros(8)
        assert before != graph_resource_signature(case.config, case.runner, ())


def test_parameter_replacement_invalidates(case):
    with patch.object(torch.Tensor, "device", new_callable=PropertyMock, return_value=SimpleNamespace(type="npu")):
        before = graph_resource_signature(case.config, case.runner, ())
        case.runner.model.weight = torch.nn.Parameter(case.runner.model.weight.detach().clone())
        assert before != graph_resource_signature(case.config, case.runner, ())


@pytest.mark.parametrize("captured", [False, True])
def test_ranks_with_different_capture_decisions_fail_closed(case, monkeypatch, captured):
    if not captured:
        case.config.compilation_config.cudagraph_capture_sizes = [16]
        case.runner.cudagraph_manager.sleep_reuse_capture_ready = False
        case.allocator.allocator_and_pools.clear()
    monkeypatch.setattr(SleepGraphReuse, "unanimous", staticmethod(lambda local: False))
    reuse = controller(case)
    with pytest.raises(RuntimeError, match="restart all workers"):
        reuse.prepare_sleep(1, ())
    assert reuse.state == "ERROR" and reuse.cycles == 0


def test_inventory_exception_votes_against_offload(case, monkeypatch):
    reuse = controller(case)
    votes: list[bool] = []

    def vote(local: bool) -> bool:
        votes.append(local)
        return local

    monkeypatch.setattr(module, "reuse_unsupported_reason", MagicMock(side_effect=RuntimeError("inventory")))
    monkeypatch.setattr(reuse, "unanimous", vote)
    with pytest.raises(RuntimeError, match="restart all workers"):
        reuse.prepare_sleep(1, (case.group,))
    assert votes == [False, False]
    assert reuse.state == "ERROR"
    assert reuse.reason == "resource_inventory_failed"


@pytest.mark.parametrize(
    "feature,reason",
    [
        ("mrv1", "requires_mrv2"),
        ("eplb", "dynamic_eplb_or_super_kernel_not_validated"),
        ("ep", "expert_parallel_not_validated"),
        ("lora", "speculation_or_lora_not_validated"),
        ("mode", "requires_full_decode_only"),
        ("capture_size", "capture_sizes_not_validated"),
    ],
)
def test_unsupported_combination_has_reason(case, feature, reason):
    if feature == "mrv1":
        case.config.use_v2_model_runner = False
    elif feature == "eplb":
        case.config.parallel_config.enable_eplb = True
    elif feature == "ep":
        case.config.parallel_config.enable_expert_parallel = True
    elif feature == "lora":
        case.config.lora_config = object()
    elif feature == "mode":
        case.config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    else:
        case.config.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8, 16]
    assert reuse_unsupported_reason(case.config, case.runner) == reason


def test_manager_keeps_communicators_and_skips_capture(case):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    manager.hccl.iter_alive_group_coordinators = lambda: iter((case.group,))
    manager.hccl.sleep = MagicMock()
    manager.hccl.wakeup = MagicMock()
    manager.acl_graph.wakeup = MagicMock()
    manager.sleep(backend=CaMemBackend())
    manager.wakeup(["weights"])
    manager.acl_graph.wakeup.assert_not_called()
    manager.wakeup(["kv_cache"])
    manager.hccl.sleep.assert_not_called()
    manager.hccl.wakeup.assert_not_called()
    manager.acl_graph.wakeup.assert_not_called()
    assert manager.graph_reuse.reuses == 1


@pytest.mark.parametrize("failure", ["local_mapping", "peer_mapping", "asleep_allocation", "signature"])
def test_failed_wake_rejects_inference_without_capture(case, failure):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    manager.hccl.iter_alive_group_coordinators = lambda: iter((case.group,))
    manager.acl_graph = MagicMock()
    allocator = MagicMock()
    backend = CaMemBackend(lambda: allocator)
    manager.sleep(backend=backend)
    manager.restore_graph_resources(backend, ["weights"], MagicMock())
    assert backend.state() == "RUNNING"
    assert manager.graph_reuse.state == "PARTIAL"
    if failure == "local_mapping":
        allocator.wake_up.side_effect = RuntimeError("ACL mapping failed")
    elif failure == "peer_mapping":
        manager.graph_reuse.unanimous = lambda local: False
    elif failure == "asleep_allocation":
        case.allocator.pointer_to_data[1] = SimpleNamespace(is_asleep=True)
    else:
        case.graph.tasks[0].event = object()

    reregister = MagicMock()
    with pytest.raises(RuntimeError, match="restart all workers") as raised:
        manager.restore_graph_resources(backend, ["kv_cache"], reregister)
    if failure == "asleep_allocation":
        assert "asleep allocations" in str(raised.value.__cause__)
        reregister.assert_not_called()
    assert manager.graph_reuse.state == "ERROR"
    assert backend.state() == ("RESUMING" if failure == "local_mapping" else "RUNNING")
    manager.acl_graph.sleep.assert_not_called()
    manager.acl_graph.wakeup.assert_not_called()

    class Worker:
        sleep_wakeup_manager = manager

        @serialized_model_execution
        def execute(self):
            pytest.fail("entered model execution after failed wake")

    with pytest.raises(RuntimeError, match="ERROR"):
        Worker().execute()


def test_failed_transaction_requires_restart(case):
    reuse = controller(case)
    reuse.state = "ERROR"
    with pytest.raises(RuntimeError, match="restart the worker"):
        reuse.allow_sleep(1)


def test_sleep_pins_communicator_identity_until_collective_recovery_finishes(case):
    class Communicator:
        pass

    owner = Communicator()
    reference = weakref.ref(owner)
    case.group.device_group = owner
    reuse = controller(case)
    assert reuse.prepare_sleep(1, (case.group,))
    case.group.device_group = Communicator()
    del owner
    gc.collect()
    assert reference() is not None
    reuse.note_restored(None)
    assert not reuse.can_replay((case.group,))
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    manager.graph_reuse = reuse
    manager.shutdown()
    gc.collect()
    assert reference() is None


def test_shutdown_closes_reuse_and_retires_graphs(case):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    manager.acl_graph.sleep = MagicMock()
    manager.shutdown()
    manager.acl_graph.sleep.assert_called_once_with()
    assert manager.graph_reuse.state == "CLOSED"
    with pytest.raises(RuntimeError, match="worker is closed"):
        manager.graph_reuse.require_healthy()


@pytest.mark.parametrize("state", ["ASLEEP", "PARTIAL", "RESTORING", "ERROR", "CLOSED"])
def test_inference_guard_rejects_before_execution_and_allows_ready(case, state):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)

    class Worker:
        sleep_wakeup_manager = manager
        calls = 0

        @serialized_model_execution
        def execute(self):
            self.calls += 1
            return self.calls

    worker = Worker()
    manager.graph_reuse.state = state
    with pytest.raises(RuntimeError, match="Inference is unavailable"):
        worker.execute()
    assert worker.calls == 0
    assert manager.graph_reuse.state == state
    manager.graph_reuse.state = "READY"
    assert worker.execute() == 1


def test_model_execution_holds_sleep_transition_lock(case):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    entered, finish = Event(), Event()

    class Worker:
        sleep_wakeup_manager = manager

        @serialized_model_execution
        def execute(self):
            entered.set()
            assert finish.wait(5)

    worker = Worker()
    thread = Thread(target=worker.execute)
    thread.start()
    try:
        assert entered.wait(5)
        acquired = manager.transition_lock.acquire(blocking=False)
        if acquired:
            manager.transition_lock.release()
        assert not acquired
    finally:
        finish.set()
        thread.join(5)
    assert not thread.is_alive()


def test_ordinary_inference_does_not_create_a_sleep_allocator(case, monkeypatch):
    monkeypatch.setattr(module.CaMemAllocator, "instance", None)
    create = MagicMock(side_effect=AssertionError("must not instantiate"))
    monkeypatch.setattr(module.CaMemAllocator, "get_instance", create)

    class Worker:
        @serialized_model_execution
        def execute(self):
            return "ordinary"

    assert Worker().execute() == "ordinary"
    create.assert_not_called()


def test_reuse_uses_the_upstream_opt_in_with_camem(case):
    config = case.config
    config.model_config.enable_sleep_mode = True
    config.model_config.sleep_mode_backend = "camem"
    assert not graph_offload_requested(config)
    config.model_config.sleep_mode_offload_cudagraph = True
    assert graph_offload_requested(config)
    config.model_config.sleep_mode_backend = "cumem"
    assert not graph_offload_requested(config)


def test_ineligible_graphs_and_communicators_stay_resident(case):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    manager.hccl = MagicMock()
    manager.acl_graph = MagicMock()
    case.runner.cudagraph_manager.sleep_reuse_capture_ready = False
    allocator = MagicMock()
    case.config.compilation_config.cudagraph_capture_sizes = [16]
    case.allocator.allocator_and_pools.clear()
    backend = CaMemBackend(lambda: allocator)
    manager.sleep(2, backend=backend)
    assert not manager.graph_reuse.offloading
    backend.suspend()
    allocator.sleep.assert_called_once_with(("weights", "runtime", "cudagraph"), ())
    manager.restore_graph_resources(backend, None, MagicMock())
    manager.acl_graph.sleep.assert_not_called()
    manager.acl_graph.wakeup.assert_not_called()
    manager.hccl.sleep.assert_not_called()
    manager.hccl.wakeup.assert_not_called()
    assert manager.graph_reuse.state == "READY"


@pytest.mark.parametrize("drift", ["capture_marker", "missing_pool", "new_exclusion", "orphan_pages"])
def test_managed_graphs_must_be_certified_before_suspend(case, drift):
    manager = SleepWakeupManager(case.config, object(), lambda: case.runner, graph_reuse_enabled=True)
    manager.hccl.iter_alive_group_coordinators = lambda: iter((case.group,))
    allocator = MagicMock()
    if drift in ("capture_marker", "orphan_pages"):
        case.runner.cudagraph_manager.sleep_reuse_capture_ready = False
    if drift in ("missing_pool", "orphan_pages"):
        case.allocator.allocator_and_pools.clear()
    if drift in ("new_exclusion", "orphan_pages"):
        case.config.compilation_config.cudagraph_capture_sizes = [16]
    case.allocator.pointer_to_data[1] = SimpleNamespace(tag="cudagraph", is_asleep=False)
    with pytest.raises(RuntimeError, match="restart all workers"):
        manager.sleep(2, backend=CaMemBackend(lambda: allocator))
    assert manager.graph_reuse.state == "ERROR"
    assert manager.graph_reuse.cycles == 0
    allocator.sleep.assert_not_called()
