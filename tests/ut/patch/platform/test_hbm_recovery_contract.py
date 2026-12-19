# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts for Worker retry consensus and UCE classification."""

import ast
import json
import runpy
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.worker.sentinel import WorkerRecoveryResult

ROOT = Path(__file__).parents[4]


def load_method(path, class_name, method):
    tree = ast.parse((ROOT / path).read_text())
    cls: ast.Module | ast.ClassDef = (
        tree
        if class_name is None
        else next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    )
    node = next(node for node in cls.body if getattr(node, "name", None) == method)
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            node,
        ],
        type_ignores=[],
    )
    namespace = dict(logger=Mock())
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[method]


@pytest.fixture
def agree():
    agree = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", None, "_agree_fault_classification")
    wait = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", None, "_wait_recovery_decision")
    wait.__globals__.update(torch=torch)
    agree.__globals__.update(json=json, torch=torch, _wait_recovery_decision=wait)
    return agree


@pytest.mark.parametrize(
    "local,peer,expected",
    [
        ("[false,false]", "[false,false]", b"normal"),
        ("[false,true]", "[true,true]", b"kv"),
        ("[false,false]", "[true,true]", b"abort=True"),
        ("[false,true]", "non_kv", b"non_kv"),
    ],
)
def test_workers_agree_before_restart(agree, local, peer, expected):
    store = torch.distributed.HashStore()
    members = ["0", "1"]
    with ThreadPoolExecutor(2) as executor:
        decisions = [
            executor.submit(agree, store, key, members, report, timedelta(seconds=2))
            for key, report in zip(members, [local, peer])
        ]
        first, second = [decision.result() for decision in decisions]
    assert first == second and expected in first


@pytest.mark.parametrize("kind", ["classification", "ready"])
def test_late_report_cannot_reverse_a_timeout(agree, kind):
    ready = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", None, "_agree_recovery_ready")
    ready.__globals__.update(_wait_recovery_decision=agree.__globals__["_wait_recovery_decision"])
    server = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    for rank in ("0", "1"):
        store = torch.distributed.TCPStore("127.0.0.1", server.port, is_master=False)
        timeout = timedelta(milliseconds=30)
        if kind == "classification":
            decision = agree(store, rank, ["0", "1"], "[true,true]", timeout)
            assert decision == b"HBM retry classification timed out"
        else:
            decision = ready(store, rank, ["0", "1"], timeout)
            assert decision == b"Timed out waiting for KV transfer teardown"


@pytest.mark.parametrize("kind", ["no_uce", "kv", "gap", "mixed", "malformed", "non_pta", "empty"])
def test_classify_live_kv_storage(kind, monkeypatch):
    path = "vllm_ascend/worker/sentinel/uce_fault.py"
    device = NS(index=0)
    tensors = [
        NS(device=device, untyped_storage=lambda ptr=ptr: NS(data_ptr=lambda: ptr, nbytes=lambda: 16))
        for ptr in (100, 100, 130 if kind == "gap" else 116)
    ]
    entries = [{"ptr": 108, "size": 16}]
    if kind == "mixed":
        entries.append({"ptr": 999, "size": 1})
    if kind == "malformed":
        del entries[0]["size"]
    if kind == "empty":
        entries.clear()
    npu = Mock()
    npu.check_uce_in_memory.return_value = {"no_uce": 0, "non_pta": 1}.get(kind, 3)
    npu._get_uce_addr.return_value = entries

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=npu))
    logger = Mock()
    monkeypatch.setitem(sys.modules, "vllm.logger", NS(logger=logger))
    faults = runpy.run_path(str(ROOT / path))
    classify = faults["classify_uce_after_stop"]
    if kind in ("kv", "no_uce"):
        assert classify(tensors, device) == (kind == "kv")
    else:
        expected = faults["HbmUceNonKvFault"] if kind in ("gap", "mixed") else faults["HbmUceUnrecoverableFault"]
        with pytest.raises(expected):
            classify(tensors, device)
    assert npu._recovery.update_npu_storage_to_safe.call_count == (2 if kind == "kv" else 0)


@pytest.mark.parametrize("release_fails", [False, True])
@pytest.mark.parametrize("has_uce", [False, True])
def test_retry_rebuilds_all_transports_but_only_resets_affected_dp(agree, release_fails, has_uce):
    prepare = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_prepare_retry_transfers"
    )
    ready = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", None, "_agree_recovery_ready")
    ready.__globals__.update(_wait_recovery_decision=agree.__globals__["_wait_recovery_decision"])
    prepare.__globals__.update(torch=torch, _agree_recovery_ready=ready)
    store = torch.distributed.HashStore()
    members = ["0/0", "0/1", "1/0", "1/1"]
    # Every participant rebuilds transfers; prefix reset remains DP-local.
    for key in members:
        store.set(key, json.dumps((has_uce and key == "0/0", True)))
    workers = [NS(_release_kv_transfer_resources=Mock()) for _ in members]
    if release_fails:
        workers[1]._release_kv_transfer_resources.side_effect = RuntimeError("release failed")
    with ThreadPoolExecutor(4) as executor:
        futures = [
            executor.submit(prepare, worker, store, key, members, timedelta(seconds=2))
            for key, worker in zip(members, workers)
        ]
        for future in futures:
            if release_fails:
                with pytest.raises(RuntimeError, match="release failed"):
                    future.result()
            else:
                future.result()
    assert [worker._release_kv_transfer_resources.call_count for worker in workers] == [1, 1, 1, 1]


def test_non_kv_dp_exits_only_after_all_workers_repair():
    repair = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_repair_non_kv_fault")
    repair.__globals__.update(WorkerRecoveryResult=WorkerRecoveryResult, json=json)
    store = torch.distributed.HashStore()
    members = ["0/0", "0/1", "1/0", "1/1"]
    for key in members:
        store.set(key, "non_kv" if key == "0/0" else "[false,true]")
    workers = [NS(reset_device=Mock()) for _ in members]

    def run(worker, key):
        try:
            result = repair(worker, store, int(key[0]), 2, key, members, timedelta(seconds=2))
            assert result.error and not result.reset_prefix_cache
            assert not result.kv_transfer_recovered and not worker._requires_restart
            return "quarantined"
        except SystemExit as exc:
            assert exc.code == 1
            assert all(peer.reset_device.call_count == 1 for peer in workers)
            return "exit"

    with ThreadPoolExecutor(4) as executor:
        futures = [executor.submit(run, worker, key) for worker, key in zip(workers, members)]
        assert [future.result() for future in futures] == ["exit", "exit", "quarantined", "quarantined"]


@pytest.mark.parametrize("enumeration_fails", [False, True])
def test_fault_watchdog_pause_preserves_fault_and_skips_cpu(monkeypatch, enumeration_fails):
    path = "vllm_ascend/worker/sentinel/npu_worker_sentinel.py"
    pause = load_method(path, None, "_pause_faulted_worker_watchdogs")
    wrapper = load_method(path, None, "fault_barrier_wrapper")
    cpu, failed, good = Mock(), Mock(), Mock()
    cpu._device_types = ["cpu"]
    failed._device_types = good._device_types = ["npu"]
    failed._get_backend.return_value.set_watchdog_status.side_effect = RuntimeError("backend failed")
    registry = {cpu: None, failed: None, good: None}
    if enumeration_fails:
        registry = Mock()
        registry.__iter__ = Mock(side_effect=RuntimeError("registry unavailable"))
    monkeypatch.setitem(sys.modules, "torch.distributed.distributed_c10d", NS(_pg_map=registry))
    monkeypatch.setitem(sys.modules, "torch_npu.npu._recovery", NS(WATCHDOG_STATUS_STOP=2))
    device_api = Mock()
    device_api.device.side_effect = lambda name: name
    pause.__globals__["torch"] = device_api
    sentinel = NS(worker_faulted=False, fault_info=None, _fault_lock=threading.Lock())
    wrapper.__globals__.update(_sentinel=sentinel, _pause_faulted_worker_watchdogs=pause)
    method = Mock(side_effect=RuntimeError("Gloo timeout original"))
    wrapped = wrapper(method)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Gloo timeout original"):
            wrapped(NS(rank=1))
    method.assert_called_once()
    assert sentinel.worker_faulted
    assert sentinel.fault_info == "RuntimeError: Gloo timeout original"
    cpu._get_backend.assert_not_called()
    if enumeration_fails:
        good._get_backend.assert_not_called()
    else:
        failed._get_backend.return_value.set_watchdog_status.assert_called_once_with(2)
        good._get_backend.return_value.set_watchdog_status.assert_called_once_with(2)
    device_api.npu.stop_device.assert_not_called()
    device_api.npu.restart_device.assert_not_called()


def test_healthy_worker_does_not_pause_watchdogs():
    wrapper = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", None, "fault_barrier_wrapper")
    pause = Mock()
    wrapper.__globals__.update(_sentinel=NS(worker_faulted=False), _pause_faulted_worker_watchdogs=pause)
    assert wrapper(lambda worker: 42)(NS(rank=1)) == 42
    pause.assert_not_called()
