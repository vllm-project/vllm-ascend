# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise retry ordering and recovery failures with CPU boundaries."""

import ast
import json
import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


def load_definitions(path, names, **namespace):
    # Load production definitions without importing torch/NPU in this CPU test.
    tree = ast.parse((Path(__file__).resolve().parents[3] / path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def retry_worker():
    events = []
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=type("Base", (), {"retry": Mock(side_effect=lambda *_: events.append("groups"))}),
        logger=Mock(),
        use_cann_megamoe=lambda _: False,
    )
    sentinel = ns["WorkerSentinel"].__new__(ns["WorkerSentinel"])
    sentinel.worker = NS(rank=0, vllm_config=NS())
    sentinel._recovery_in_progress = sentinel.prefix_reset_required = False
    sentinel.worker_faulted = True

    def prepare(_):
        events.append("prepare")
        sentinel.prefix_reset_required = True
        return True

    sentinel._prepare_retry = Mock(side_effect=prepare)
    sentinel._stop_device_and_release_transfers = Mock(side_effect=lambda: events.append("release"))
    sentinel.reset_device = Mock(side_effect=lambda: events.append("reset"))
    sentinel._restore_kv_connector_after_retry = Mock(side_effect=lambda: events.append("transfers"))
    return sentinel, ns, events


@pytest.mark.parametrize("mode", ["hbm", "peer_hbm", "normal", "scale_down"])
def test_recovery_stage_order(retry_worker, mode):
    sentinel, ns, events = retry_worker

    def prepare(_):
        events.append("prepare")
        sentinel.prefix_reset_required = mode == "hbm"
        return mode in ("hbm", "peer_hbm")

    sentinel._prepare_retry.side_effect = prepare
    sentinel.retry(NS(instruction="scale_down" if mode == "scale_down" else "retry", request_id="round"))
    assert events == (["reset", "groups"] if mode == "scale_down" else ["prepare", "reset", "groups", "transfers"])
    if mode == "scale_down":
        sentinel._prepare_retry.assert_not_called()
        sentinel._stop_device_and_release_transfers.assert_not_called()
        sentinel._restore_kv_connector_after_retry.assert_not_called()
    assert not sentinel.worker_faulted and not sentinel._recovery_in_progress
    assert sentinel.prefix_reset_required == (mode == "hbm")


@pytest.mark.parametrize("stage", ["prepare", "reset", "groups", "transfers"])
def test_failed_recovery_blocks_retry_and_scale_down(retry_worker, stage):
    sentinel, ns, events = retry_worker
    method = {
        "prepare": sentinel._prepare_retry,
        "reset": sentinel.reset_device,
        "transfers": sentinel._restore_kv_connector_after_retry,
        "groups": ns["GPUWorkerSentinel"].retry,
    }[stage]
    method.side_effect = RuntimeError("recovery failed")
    with pytest.raises(RuntimeError, match="recovery failed"):
        sentinel.retry(NS(instruction="retry", request_id="round"))
    assert sentinel.worker_faulted and sentinel._recovery_in_progress
    before = events.copy()
    for instruction in ("retry", "scale_down"):
        with pytest.raises(RuntimeError, match="engine restart required"):
            sentinel.retry(NS(instruction=instruction, request_id="next"))
    assert events == before


@pytest.mark.parametrize("decision", [b"normal", b"kv"])
def test_retry_classifies_before_device_reset(decision):
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=object,
        torch=NS(distributed=NS(TCPStore=Mock(), PrefixStore=Mock()), npu=Mock()),
        torch_npu=NS(npu=Mock(), distributed=Mock()),
        NPUPlatform=Mock(),
        timedelta=timedelta,
        json=json,
        _agree_retry=Mock(return_value=decision),
        classify_uce_after_stop=Mock(return_value=decision == b"kv"),
        logger=Mock(),
    )
    sentinel = ns["WorkerSentinel"].__new__(ns["WorkerSentinel"])
    sentinel.worker = NS(
        rank=0,
        parallel_config=NS(
            world_size=2,
            fault_tolerance_config=NS(engine_recovery_timeout_sec=60),
        ),
    )
    sentinel.prefix_reset_required = False
    sentinel._release_kv_transfer_resources = Mock()
    sentinel.worker.model_runner = NS(kv_caches=[])
    sentinel.device = NS(index=0)
    sentinel._prepare_retry(
        NS(
            request_id="round",
            params=dict(
                recovery_round="round",
                dp_group_rank=0,
                dp_group_size=2,
                dp_master_ip="127.0.0.1",
                recovery_store_port=1234,
                abort=True,
            ),
        )
    )
    assert sentinel.prefix_reset_required is (decision == b"kv")
    sentinel._release_kv_transfer_resources.assert_called_once_with(60)
    ns["torch_npu"].npu.stop_device.assert_called_once_with(0)
    ns["torch_npu"].npu.restart_device.assert_not_called()
    sentinel.reset_device()
    assert ns["NPUPlatform"].set_device.call_count == 2
    assert ns["torch_npu"].npu.stop_device.call_count == 2
    ns["torch_npu"].npu.restart_device.assert_called_once_with(0)
    ns["torch_npu"].distributed.reinit_process_group.assert_called_once_with(None, False)
    ns["torch"].npu.synchronize.assert_called_once_with()


@pytest.mark.parametrize("classification_fails", [False, True])
def test_classify_before_transport_teardown(classification_fails):
    events = []
    error = RuntimeError("classification failed")

    def classify(*_):
        events.append("classify")
        if classification_fails:
            raise error
        return True

    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=object,
        NPUPlatform=NS(set_device=lambda _: events.append("device")),
        torch_npu=NS(npu=NS(stop_device=lambda _: events.append("stop"))),
        classify_uce_after_stop=classify,
    )
    sentinel = ns["WorkerSentinel"].__new__(ns["WorkerSentinel"])
    sentinel.device = NS(index=0)
    sentinel.worker = NS(
        model_runner=NS(kv_caches=[]),
        parallel_config=NS(fault_tolerance_config=NS(engine_recovery_timeout_sec=60)),
    )
    sentinel._release_kv_transfer_resources = Mock(side_effect=lambda _: events.append("release"))
    if classification_fails:
        with pytest.raises(RuntimeError) as raised:
            sentinel._stop_device_and_release_transfers()
        assert raised.value is error
    else:
        assert sentinel._stop_device_and_release_transfers() is True
    assert events == ["device", "stop", "classify", "release"]
    sentinel._release_kv_transfer_resources.assert_called_once_with(60)


def test_fault_reports_without_reset_or_recovery():
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["fault_barrier_wrapper"],
        _sentinel=None,
        logger=Mock(),
    )
    sentinel = NS(worker_faulted=False, _fault_lock=threading.Lock(), reset_device=Mock(), _prepare_retry=Mock())
    error = RuntimeError("forward failed")
    forward = Mock(side_effect=error)
    wrapped = ns["fault_barrier_wrapper"](forward)
    owner = NS(worker_sentinel=sentinel)
    with pytest.raises(RuntimeError) as raised:
        wrapped(owner)
    assert raised.value is error
    assert sentinel.worker_faulted
    with pytest.raises(RuntimeError, match="quarantined"):
        wrapped(owner)
    forward.assert_called_once_with(owner)
    sentinel.reset_device.assert_not_called()
    sentinel._prepare_retry.assert_not_called()
