# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise recapture ordering and recovery failures with CPU boundaries."""

import ast
import json
import threading
from collections import namedtuple
from contextlib import nullcontext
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


MODES = NS(NONE="none", FULL="full", PIECEWISE="piecewise", FULL_DECODE_ONLY="decode")
DESC = namedtuple("Desc", "cg_mode num_tokens num_ubatches num_active_loras uniform_token_count")


@pytest.fixture
def recovery():
    events = []
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/graph_recovery.py",
        ["recover_acl_graphs", "_recover_v2_graphs"],
        torch=NS(inference_mode=lambda: lambda fn: fn, npu=NS(synchronize=lambda: events.append("sync"))),
        CUDAGraphMode=MODES,
        logger=Mock(),
        set_current_vllm_config=lambda _: nullcontext(),
        set_cudagraph_capturing_enabled=Mock(side_effect=lambda value: events.append(("gate", value))),
        AclGraphSleepWakeupManager=Mock(return_value=NS(sleep=lambda: events.append("discard"))),
    )
    ns["_rebuild_mc2_after_recovery"] = Mock(side_effect=lambda *_: events.append("mc2"))
    ns["_renew_graph_pool"] = Mock(side_effect=lambda _: events.append("pool"))
    descs = [DESC(MODES.FULL, n, 1, 0, 1) for n in (8, 2)]
    graph = NS(
        _capture_descs={MODES.FULL: descs},
        hidden_states=object(),
        aux_hidden_states=[object()],
        graphs={desc: object() for desc in descs},
        _graphs_captured=True,
    )

    def release():
        events.append("release_graphs")
        graph.graphs.clear()
        graph._graphs_captured = False

    def capture():
        events.append("capture")
        graph.graphs = {
            desc: object() for group in graph._capture_descs.values() for desc in group if desc.cg_mode == MODES.FULL
        }
        graph._graphs_captured = True

    graph.release_graphs = Mock(side_effect=release)
    runner = NS(
        compilation_config=NS(cudagraph_mode=MODES.FULL_DECODE_ONLY),
        vllm_config=object(),
        speculator=None,
        model_state=NS(supports_mm_inputs=False),
        decode_query_len=1,
        cudagraph_manager=graph,
        capture_model=Mock(side_effect=capture),
    )

    def replay(n, **kwargs):
        assert kwargs.get("skip_gdn_state_update") is True, "Replay must preserve live prefix ring pages"
        events.append(("replay", n))
        graph.recovery_replayed_graphs.add(next(d for d in descs if d.num_tokens == n))

    runner._dummy_run = Mock(side_effect=replay)
    return ns, NS(model_runner=runner, use_v2_model_runner=True, rank=0), events


@pytest.mark.parametrize("mode", [MODES.FULL, MODES.PIECEWISE])
def test_recapture_rebuilds_original_plan_before_replay(recovery, mode):
    ns, worker, events = recovery
    runner = worker.model_runner
    graph = runner.cudagraph_manager
    descriptors = [DESC(mode, n, 1, 0, 1) for n in (8, 2)]
    graph._capture_descs = {mode: descriptors}
    old_graphs = dict(graph.graphs)
    ns["recover_acl_graphs"](worker, "round")
    assert events.index("release_graphs") < events.index("mc2") < events.index("pool") < events.index("capture")
    assert graph._capture_descs == {mode: descriptors}
    assert all(obj is not old_graphs.get(key) for key, obj in graph.graphs.items())
    expected = [8, 2] if mode == MODES.FULL else []
    assert [call.args[0] for call in runner._dummy_run.call_args_list] == expected


def test_eager_fallback_cannot_pass_decode_replay_validation(recovery):
    ns, worker, _ = recovery
    worker.model_runner._dummy_run.side_effect = None
    with pytest.raises(RuntimeError, match="did not replay"):
        ns["recover_acl_graphs"](worker, "round")
    assert ns["set_cudagraph_capturing_enabled"].call_args.args == (False,)


@pytest.fixture
def retry_worker():
    events = []
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=type("Base", (), {"retry": Mock(side_effect=lambda *_: events.append("groups"))}),
        logger=Mock(),
        use_cann_megamoe=lambda _: False,
        recover_acl_graphs=Mock(side_effect=lambda *_: events.append("graphs")),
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
    sentinel._release_kv_transfer_resources = Mock()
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
    assert events == (
        ["reset", "groups"]
        if mode == "scale_down"
        else ["prepare", "reset", "groups", "transfers"] + (["graphs"] if mode in ("hbm", "peer_hbm") else [])
    )
    if mode == "scale_down":
        sentinel._prepare_retry.assert_not_called()
        sentinel._release_kv_transfer_resources.assert_not_called()
        sentinel._restore_kv_connector_after_retry.assert_not_called()
    assert sentinel.fault_info is None
    assert not sentinel.worker_faulted and not sentinel._recovery_in_progress
    assert sentinel.prefix_reset_required == (mode == "hbm")


@pytest.mark.parametrize("stage", ["reset", "groups", "transfers", "graphs"])
def test_failed_recovery_blocks_retry_and_scale_down(retry_worker, stage):
    sentinel, ns, events = retry_worker
    method = {
        "prepare": sentinel._prepare_retry,
        "reset": sentinel.reset_device,
        "transfers": sentinel._restore_kv_connector_after_retry,
        "graphs": ns["recover_acl_graphs"],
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


@pytest.mark.parametrize("decision", [b"normal", b"kv", b"non_kv", b"peer_non_kv", b"stop_failed", b"error", None])
def test_retry_selects_graph_recovery(decision):
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=object,
        torch=NS(distributed=NS(TCPStore=Mock(), PrefixStore=Mock()), npu=Mock()),
        torch_npu=NS(npu=Mock(), distributed=Mock()),
        NPUPlatform=Mock(),
        timedelta=timedelta,
        json=json,
        CUDAGraphMode=MODES,
        _agree_retry=Mock(return_value=decision),
        HbmUceUnrecoverableFault=RuntimeError,
        HbmUceNonKvFault=type("NonKv", (RuntimeError,), {}),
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
    ns["torch_npu"].npu.stop_device.return_value = int(decision == b"stop_failed")
    if decision == b"non_kv":
        ns["classify_uce_after_stop"].side_effect = ns["HbmUceNonKvFault"]()
    elif decision is None:
        ns["classify_uce_after_stop"].side_effect = RuntimeError("classification failed")
    sentinel._release_kv_transfer_resources = Mock()
    ns["torch"].distributed.PrefixStore.return_value.multi_get.return_value = [json.dumps((decision == b"kv", True))]
    ns["_agree_retry"].side_effect = [b"non_kv" if decision == b"peer_non_kv" else decision, b"normal"]
    sentinel.worker.model_runner = NS(kv_caches=[])
    sentinel.device = NS(index=0)
    request = NS(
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
    if decision not in (b"normal", b"kv"):
        with pytest.raises(RuntimeError):
            sentinel._prepare_retry(request)
        if decision == b"stop_failed":
            ns["classify_uce_after_stop"].assert_not_called()
            ns["_agree_retry"].assert_not_called()
            ns["torch"].distributed.PrefixStore.return_value.compare_set.assert_called_once()
            return
        ns["classify_uce_after_stop"].assert_called_once()
        sentinel._release_kv_transfer_resources.assert_not_called()
        if decision in (b"non_kv", b"peer_non_kv"):
            assert sentinel._recovery_in_progress is (decision == b"non_kv")
            ns["torch_npu"].npu.restart_device.assert_called_once_with(0)
        else:
            ns["torch_npu"].npu.restart_device.assert_not_called()
        if decision is None:
            ns["_agree_retry"].assert_not_called()
            ns["torch"].distributed.PrefixStore.return_value.compare_set.assert_called_once()
        return
    hbm_detected = sentinel._prepare_retry(request)
    ns["classify_uce_after_stop"].assert_called_once()
    assert hbm_detected is (decision == b"kv")
    assert sentinel.prefix_reset_required is (decision == b"kv")
    sentinel._release_kv_transfer_resources.assert_called_once_with(60, require_supported=decision == b"kv")
    ns["torch_npu"].npu.stop_device.assert_called_once_with(0)
    ns["torch_npu"].npu.restart_device.assert_not_called()
    sentinel.reset_device()
    assert ns["NPUPlatform"].set_device.call_count == 2
    assert ns["torch_npu"].npu.stop_device.call_count == 2
    ns["torch_npu"].npu.restart_device.assert_called_once_with(0)
    ns["torch_npu"].distributed.reinit_process_group.assert_called_once_with(None, False)
    ns["torch"].npu.synchronize.assert_called_once_with()


def test_eager_hbm_retry_rebuilds_mc2(recovery):
    ns, worker, events = recovery
    worker.model_runner.compilation_config.cudagraph_mode = MODES.NONE
    ns["recover_acl_graphs"](worker, "round")
    assert events == ["mc2"]


def test_fault_reports_without_classifying_or_resetting():
    sentinel = NS(worker_faulted=False, fault_info=None, _fault_lock=threading.Lock(), reset_device=Mock())
    classify = Mock()
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["fault_barrier_wrapper"],
        _sentinel=sentinel,
        logger=Mock(),
        classify_uce_after_stop=classify,
    )
    forward = Mock(side_effect=RuntimeError("forward failed"))
    wrapped = ns["fault_barrier_wrapper"](forward)
    with pytest.raises(RuntimeError, match="worker faulted: RuntimeError: forward failed"):
        wrapped(NS(rank=0))
    assert sentinel.worker_faulted
    assert sentinel.fault_info == "RuntimeError: forward failed"
    with pytest.raises(RuntimeError, match="will not use the device"):
        wrapped(NS(rank=0))
    sentinel.reset_device.assert_not_called()
    classify.assert_not_called()
    forward.assert_called_once()


def test_mc2_failure_propagates(recovery):
    ns, worker, _ = recovery
    ns["_rebuild_mc2_after_recovery"].side_effect = RuntimeError("MC2 restore failed")
    with pytest.raises(RuntimeError, match="MC2 restore failed"):
        ns["recover_acl_graphs"](worker, "round")


def test_main_megamoe_sync_is_preserved(retry_worker):
    sentinel, ns, events = retry_worker
    ns["use_cann_megamoe"] = lambda _: True
    ns["torch"] = NS(npu=NS(synchronize=lambda: events.append("sync")))
    sentinel.retry(NS(instruction="scale_down", request_id="round"))
    assert events == ["reset", "groups", "sync"]


@pytest.mark.parametrize("instruction", ["retry", "scale_down"])
def test_rejected_prepare_does_not_lock_out_next_command(retry_worker, instruction):
    sentinel, ns, events = retry_worker

    def reject(_):
        sentinel.prefix_reset_required = True
        raise RuntimeError("abort required")

    sentinel._prepare_retry.side_effect = reject
    with pytest.raises(RuntimeError, match="abort required"):
        sentinel.retry(NS(instruction="retry", request_id="first"))
    assert sentinel.prefix_reset_required and not sentinel._recovery_in_progress
    sentinel._prepare_retry.side_effect = lambda _: True
    sentinel.retry(NS(instruction=instruction, request_id="second"))
    assert not sentinel._recovery_in_progress
