# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contracts for Worker retry consensus and UCE classification."""

import ast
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
    "existing,ready,expired,race,expected",
    [
        (b"rejected: peer UCE", True, False, None, b"rejected: peer UCE"),
        (None, True, False, None, b"approved"),
        (None, False, True, None, b"rejected: timeout"),
        (None, False, True, b"approved", b"approved"),
        (None, True, False, b"rejected: peer UCE", b"rejected: peer UCE"),
        (None, False, False, None, b"approved"),
    ],
)
def test_retry_consensus_keeps_first_decision(existing, ready, expired, race, expected):
    wait = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_wait_for_retry_decision"
    )
    values = {} if existing is None else {"decision": existing}
    readiness = [ready]

    def compare_set(key, old, new):
        if race is not None:
            values[key] = race
        return values.setdefault(key, new.encode())

    store = NS(
        check=lambda keys: "decision" in values if keys == ["decision"] else readiness[0],
        get=values.__getitem__,
        compare_set=Mock(side_effect=compare_set),
    )
    sleep = Mock(side_effect=lambda _: readiness.__setitem__(0, True))
    wait.__func__.__globals__.update(
        time=NS(monotonic=lambda: 2 if expired else 0, sleep=sleep), _RETRY_CLASSIFICATION_POLL_SEC=0.01
    )
    assert wait(store, "decision", ["ready"], 1, "timeout") == expected
    assert store.compare_set.call_count == (0 if existing else 1)
    assert sleep.call_count == (1 if not existing and not ready and not expired else 0)


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "classification",
        "peer_kept_requests",
        "non_kv",
        "peer_non_kv",
        "peer_error",
        "restart",
        "repeated",
        "missing",
        "stop",
    ],
)
def test_retry_plan_coordinates_global_graph_recovery_and_rejects_failed_phases(failure):
    import json
    import time
    from datetime import timedelta

    path = "vllm_ascend/worker/sentinel/npu_worker_sentinel.py"
    prepare = load_method(path, "WorkerSentinel", "_prepare_retry")
    wait = load_method(path, "WorkerSentinel", "_wait_for_retry_decision")
    helpers = {
        name: load_method(path, "WorkerSentinel", name)
        for name in (
            "_build_retry_context",
            "_classify_and_report_uce",
            "_wait_for_classification",
        )
    }
    prefix = "ascend_hbm_retry_classification/round"
    values = {f"{prefix}/ready/1/0": b"[true,true]", f"{prefix}/ready/1/1": b"[false,true]"}
    values[f"{prefix}/ready/0/1"] = b"[false,true]"
    if failure == "peer_kept_requests":
        values[f"{prefix}/ready/1/1"] = b"[false,false]"
    if failure == "peer_non_kv":
        values[f"{prefix}/ready/1/0"] = b"non_kv"
    if failure == "missing":
        del values[f"{prefix}/ready/1/0"]
    if failure == "peer_error":
        values[f"{prefix}/decision"] = b"rejected: peer_error"

    class NonKvFault(RuntimeError):
        pass

    UnrecoverableFault = RuntimeError

    def set_value(key, value):
        values[key] = value.encode() if isinstance(value, str) else value

    def compare_set(key, old, new):
        return values.setdefault(key, new.encode())

    store = NS(
        set=set_value,
        multi_get=lambda keys: [values[key] for key in keys],
        get=values.__getitem__,
        check=lambda keys: all(k in values for k in keys),
        compare_set=compare_set,
    )
    sentinel = NS(
        worker=NS(
            rank=0,
            parallel_config=NS(world_size=2, fault_tolerance_config=NS(engine_recovery_timeout_sec=1)),
        ),
        prefix_reset_required=False,
        _mooncake_decode_worker=lambda: None,
        _stop_device=Mock(side_effect=RuntimeError("stop failed") if failure == "stop" else None),
        _classify_uce=Mock(
            return_value=False,
            side_effect=(
                NonKvFault("non-KV UCE")
                if failure in ("non_kv", "restart", "missing", "peer_error")
                else RuntimeError("classification failed")
                if failure == "classification"
                else None
            ),
        ),
        _wait_for_retry_decision=wait,
        _non_kv_repair_attempted=failure == "repeated",
    )

    def restart():
        assert all(f"{prefix}/ready/{dp}/0" in values for dp in range(2))
        assert sentinel._non_kv_repair_attempted
        if failure == "restart":
            raise RuntimeError("restart failed")

    sentinel._restart_device = Mock(side_effect=restart)
    runtime = dict(
        json=json,
        time=time,
        timedelta=timedelta,
        torch=NS(distributed=NS(TCPStore=lambda *args, **kwargs: store)),
        _RetryContext=NS,
        _RETRY_CLASSIFICATION_NON_KV=b"non_kv",
        _RETRY_CLASSIFICATION_POLL_SEC=0.01,
        HbmUceNonKvFault=NonKvFault,
        HbmUceUnrecoverableFault=UnrecoverableFault,
    )
    prepare.__globals__.update(runtime)
    for name, helper in helpers.items():
        helper.__globals__.update(runtime)
        setattr(sentinel, name, helper.__get__(sentinel))
    wait.__func__.__globals__.update(time=time, _RETRY_CLASSIFICATION_POLL_SEC=0.01)
    request = NS(
        instruction="retry",
        request_id="round",
        params=dict(
            abort=True,
            recovery_round="round",
            dp_group_size=2,
            dp_group_rank=0,
            dp_master_ip="localhost",
            recovery_store_port=1,
        ),
    )
    if failure:
        message = {
            "non_kv": "engine restart required",
            "peer_non_kv": "engine restart required",
            "repeated": "already attempted",
            "missing": "timed out",
            "peer_kept_requests": "abort=True",
        }.get(failure, failure)
        sentinel._prepare_retry = prepare.__get__(sentinel)
        retry = load_method(path, "WorkerSentinel", "retry")
        with pytest.raises(RuntimeError, match=message):
            retry(sentinel, request)
        assert sentinel.worker_faulted
    else:
        prepare(sentinel, request)
        assert sentinel._hbm_recovery_pending
        assert not sentinel.prefix_reset_required
    if failure in ("non_kv", "peer_non_kv", "restart"):
        sentinel._restart_device.assert_called_once()
        # A new round must fail without repeating repair, including healthy peers.
        values.clear()
        request.request_id = "round-2"
        request.params["recovery_round"] = "round-2"
        with pytest.raises(RuntimeError, match="already attempted"):
            prepare(sentinel, request)
        sentinel._restart_device.assert_called_once()
    else:
        sentinel._restart_device.assert_not_called()


@pytest.mark.parametrize("kind", ["no_uce", "kv", "gap", "mixed", "malformed", "non_pta", "empty"])
def test_classify_live_kv_storage(kind):
    path = "vllm_ascend/worker/sentinel/uce_fault.py"
    classify = load_method(path, None, "classify_uce_after_stop")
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

    class NonKvFault(RuntimeError):
        pass

    classify.__globals__.update(
        _UCE_NO_ADDRESS=0,
        _UCE_NON_PTA_MEMORY=1,
        torch_npu=NS(npu=npu),
        HbmUceUnrecoverableFault=RuntimeError,
        HbmUceNonKvFault=NonKvFault,
    )
    if kind in ("kv", "no_uce"):
        assert classify(tensors, device) == (kind == "kv")
    else:
        with pytest.raises(NonKvFault if kind in ("gap", "mixed") else RuntimeError):
            classify(tensors, device)
    assert npu._recovery.update_npu_storage_to_safe.call_count == (2 if kind == "kv" else 0)


@pytest.mark.parametrize("mooncake", [False, True])
def test_restore_kv_connector_after_dummy_failure(mooncake):
    restore = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_restore_kv_connector_after_retry"
    )
    events = []
    transport = NS(finish_hbm_retry=lambda: events.append("transport")) if mooncake else None
    runner = NS(kv_connector=NS(set_disabled=lambda disabled: events.append(disabled)))
    restore(NS(worker=NS(model_runner=runner), _mooncake_decode_worker=lambda: transport))
    assert events == (["transport", False] if mooncake else [False])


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


def test_failed_transport_rebuild_does_not_enable_connector():
    restore = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_restore_kv_connector_after_retry"
    )
    connector = NS(set_disabled=Mock())
    transport = NS(finish_hbm_retry=Mock(side_effect=RuntimeError("registration failed")))
    worker = NS(model_runner=NS(kv_connector=connector))
    with pytest.raises(RuntimeError, match="registration failed"):
        restore(NS(worker=worker, _mooncake_decode_worker=lambda: transport))
    connector.set_disabled.assert_not_called()
