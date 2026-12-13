# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts for Worker retry consensus and UCE classification."""

import ast
import json
import runpy
import sys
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
    agree = load_method("vllm_ascend/worker/sentinel/npu_worker_sentinel.py", None, "_agree_retry")
    agree.__globals__.update(json=json, torch=torch)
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


@pytest.mark.parametrize("message", ["HBM retry classification timed out", "KV transfer teardown timed out"])
def test_late_report_cannot_reverse_a_timeout(agree, message):
    server = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    for rank in ("0", "1"):
        store = torch.distributed.TCPStore("127.0.0.1", server.port, is_master=False)
        decision = agree(store, rank, ["0", "1"], "[true,true]", timedelta(milliseconds=30), message)
        assert decision == message.encode()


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
    prepare.__globals__.update(json=json, torch=torch, _agree_retry=agree)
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


@pytest.mark.parametrize("fault", ["normal", "kv", "non_kv", "encoder"])
def test_graph_support_vote_follows_classification(agree, fault):
    prepare = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_agree_retry_and_release_transfers"
    )
    validate = load_method("vllm_ascend/worker/sentinel/graph_recovery.py", None, "validate_graph_recovery")
    store = torch.distributed.HashStore()
    non_kv = type("NonKv", (RuntimeError,), {})

    def classify(_, device):
        if fault == "non_kv" and device.index == 1:
            raise non_kv()
        return fault in ("kv", "non_kv")

    check = Mock(side_effect=validate)
    prepare.__globals__.update(
        json=json,
        timedelta=timedelta,
        _agree_retry=agree,
        torch=NS(distributed=NS(TCPStore=lambda *args, **kwargs: store, PrefixStore=torch.distributed.PrefixStore)),
        torch_npu=NS(npu=NS(stop_device=lambda _: 0)),
        NPUPlatform=Mock(),
        HbmUceNonKvFault=non_kv,
        classify_uce_after_stop=classify,
        validate_graph_recovery=check,
    )
    workers = [
        NS(
            worker=NS(
                rank=rank,
                model_runner=NS(
                    kv_caches=[],
                    model_state=NS(
                        supports_mm_inputs=fault == "encoder" and rank == 0,
                        encoder_runner=NS(has_cudagraph=lambda: True),
                    ),
                ),
                parallel_config=NS(world_size=2, fault_tolerance_config=NS(engine_recovery_timeout_sec=2)),
            ),
            device=NS(index=rank),
            _prepare_retry_transfers=Mock(),
            _repair_non_kv_fault=Mock(return_value="repaired"),
        )
        for rank in range(2)
    ]
    requests = [
        NS(
            request_id="round",
            params=dict(
                recovery_round="round",
                dp_group_rank=0,
                dp_group_size=1,
                dp_master_ip="127.0.0.1",
                recovery_store_port=1234,
                abort=True,
                dead_dp_ranks=[1] if rank == 0 and fault != "encoder" else [],
            ),
        )
        for rank in range(2)
    ]
    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(prepare, worker, request) for worker, request in zip(workers, requests)]
        for future in futures:
            if fault == "non_kv":
                assert future.result() == "repaired"
            else:
                with pytest.raises(RuntimeError, match="encoder graphs" if fault == "encoder" else "scale-down"):
                    future.result()
    assert check.call_count == (0 if fault == "non_kv" else 2)
    for worker in workers:
        worker._prepare_retry_transfers.assert_not_called()
        assert worker._repair_non_kv_fault.call_count == int(fault == "non_kv")
