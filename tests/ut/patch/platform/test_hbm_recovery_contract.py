# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts for Worker retry consensus and UCE classification."""

import ast
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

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


@pytest.mark.parametrize(
    "peer,abort,error",
    [
        (b"[true,true]", True, None),
        (b"[true,true]", False, "abort=True"),
        (b"non_kv", True, "engine restart required"),
        (None, True, "timed out"),
    ],
)
def test_retry_decision_for_fault_on_another_dp(peer, abort, error):
    import json
    import time

    from torch.distributed import HashStore

    path = "vllm_ascend/worker/sentinel/npu_worker_sentinel.py"
    wait = load_method(path, "WorkerSentinel", "_wait_for_retry_decision")
    wait.__func__.__globals__.update(time=time)
    classify = load_method(path, "WorkerSentinel", "_wait_for_classification")
    classify.__globals__.update(
        json=json, _RETRY_CLASSIFICATION_NON_KV=b"non_kv", HbmUceUnrecoverableFault=RuntimeError
    )
    store = HashStore()
    store.set("round/ready/0/0", json.dumps([False, abort]))
    if peer is not None:
        store.set("round/ready/1/0", peer)
    context = NS(store=store, prefix="round", round_id="round", dp_size=2, local_size=1, timeout=1)
    sentinel = NS(worker=NS(rank=0), _wait_for_retry_decision=wait, _restart_device=Mock())
    if error:
        with pytest.raises(RuntimeError, match=error):
            classify(sentinel, context, time.monotonic())
    else:
        classify(sentinel, context, time.monotonic())
        assert sentinel._hbm_recovery_pending
    assert sentinel._restart_device.call_count == int(peer == b"non_kv")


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
    faults = runpy.run_path(str(ROOT / path))
    classify = faults["classify_uce_after_stop"]
    if kind in ("kv", "no_uce"):
        assert classify(tensors, device) == (kind == "kv")
    else:
        expected = faults["HbmUceNonKvFault"] if kind in ("gap", "mixed") else faults["HbmUceUnrecoverableFault"]
        with pytest.raises(expected):
            classify(tensors, device)
    assert npu._recovery.update_npu_storage_to_safe.call_count == (2 if kind == "kv" else 0)


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_find_decode_transport_after_dummy_failure(pooled, wrapped):
    find_worker = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_mooncake_decode_worker"
    )
    transport = NS(prepare_hbm_retry=Mock(), kv_recv_thread=object())
    mooncake = NS(connector_worker=transport)
    connector = NS(sub_connectors=[NS(), mooncake]) if pooled else mooncake
    owner = NS(kv_connector=connector)
    runner = NS(kv_connector=NS(_connector=owner) if wrapped else owner)
    assert find_worker(NS(worker=NS(model_runner=runner))) is transport
