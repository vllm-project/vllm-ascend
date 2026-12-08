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

ROOT = Path(__file__).parents[4]


def load_method(path, class_name, method):
    tree = ast.parse((ROOT / path).read_text())
    cls = tree if class_name is None else next(node for node in tree.body if getattr(node, "name", None) == class_name)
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


def test_late_report_cannot_reverse_a_timeout(agree):
    server = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    for rank in ("0", "1"):
        store = torch.distributed.TCPStore("127.0.0.1", server.port, is_master=False)
        decision = agree(store, rank, ["0", "1"], "[true,true]", timedelta(milliseconds=30))
        assert b"timed out" in decision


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
    call = logger.info.call_args if kind in ("kv", "no_uce") else logger.error.call_args
    message = call.args[0] % call.args[1:]
    region = {"kv": "kv_cache", "no_uce": "none", "gap": "non_kv", "mixed": "non_kv", "non_pta": "non_kv"}.get(
        kind, "unknown"
    )
    assert f"region={region}" in message
    if kind != "no_uce":
        assert f"recoverable={str(kind == 'kv').lower()}" in message
    assert logger.info.call_count + logger.error.call_count == 1


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_find_decode_transport_after_dummy_failure(pooled, wrapped):
    find_worker = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_recovery_connector_workers"
    )
    find_worker.__globals__["_transfer_recovery_handlers"] = Mock()
    transport = NS()
    mooncake = NS(connector_worker=transport)
    connector = NS(sub_connectors=[mooncake]) if pooled else mooncake
    owner = NS(kv_connector=connector)
    runner = NS(kv_connector=NS(_connector=owner) if wrapped else owner)
    assert find_worker(NS(worker=NS(model_runner=runner))) == [transport]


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
    workers = [NS(prefix_reset_required=False, _release_kv_transfer_resources=Mock()) for _ in members]
    if release_fails:
        workers[1]._release_kv_transfer_resources.side_effect = RuntimeError("release failed")
    with ThreadPoolExecutor(4) as executor:
        futures = [
            executor.submit(prepare, worker, store, int(key[0]), 2, key, members, timedelta(seconds=2))
            for key, worker in zip(members, workers)
        ]
        for future in futures:
            if release_fails:
                with pytest.raises(RuntimeError, match="release failed"):
                    future.result()
            else:
                future.result()
    assert [worker.prefix_reset_required for worker in workers] == [has_uce, has_uce, False, False]
    assert [worker._release_kv_transfer_resources.call_count for worker in workers] == [1, 1, 1, 1]
