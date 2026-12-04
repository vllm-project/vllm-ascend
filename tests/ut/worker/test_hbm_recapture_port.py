# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise recapture ordering and recovery failures with CPU boundaries."""

import ast
import json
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
    ns["recover_acl_graphs"](worker, "round", hbm_detected=True)
    assert events.index("release_graphs") < events.index("mc2") < events.index("pool") < events.index("capture")
    assert graph._capture_descs == {mode: descriptors}
    assert all(obj is not old_graphs.get(key) for key, obj in graph.graphs.items())
    expected = [8, 2] if mode == MODES.FULL else []
    assert [call.args[0] for call in runner._dummy_run.call_args_list] == expected


def test_eager_fallback_cannot_pass_decode_replay_validation(recovery):
    ns, worker, _ = recovery
    worker.model_runner._dummy_run.side_effect = None
    with pytest.raises(RuntimeError, match="did not replay"):
        ns["recover_acl_graphs"](worker, "round", hbm_detected=True)
    assert ns["set_cudagraph_capturing_enabled"].call_args.args == (False,)


@pytest.mark.parametrize("hbm_detected", [False, True])
def test_failed_recovery_keeps_worker_quarantined(hbm_detected):
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=type("Base", (), {"retry": Mock()}),
        logger=Mock(),
        recover_acl_graphs=Mock(side_effect=RuntimeError("capture failed")),
    )
    cls = ns["WorkerSentinel"]
    sentinel = cls.__new__(cls)
    sentinel.worker = NS(rank=0)
    sentinel._retry_hbm_detected = hbm_detected
    sentinel.worker_faulted = sentinel._graph_recovery_pending = True
    sentinel._prepare_retry = Mock()
    sentinel._restart_device = Mock()
    sentinel._restore_kv_connector_after_retry = Mock()
    with pytest.raises(RuntimeError, match="capture failed"):
        sentinel.retry(NS(instruction="retry", request_id="round"))
    ns["recover_acl_graphs"].assert_called_once_with(sentinel.worker, "round", hbm_detected=hbm_detected)
    assert sentinel.worker_faulted and sentinel._graph_recovery_pending
    with pytest.raises(RuntimeError, match="engine restart required"):
        sentinel.retry(NS(instruction="scale_down", request_id="next"))


@pytest.mark.parametrize(
    "decision,abort,policy,mode,expected",
    [
        (b"normal", False, "recompute", MODES.FULL, True),
        (b"normal", True, "recompute", MODES.FULL, False),
        (b"normal", False, "abort", MODES.FULL, False),
        (b"normal", False, "recompute", MODES.NONE, False),
        (b"kv", True, "abort", MODES.NONE, True),
        (b"kv", True, "recompute", MODES.PIECEWISE, True),
    ],
)
def test_retry_selects_graph_recovery(decision, abort, policy, mode, expected):
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        GPUWorkerSentinel=object,
        torch=NS(distributed=NS(TCPStore=Mock(), PrefixStore=Mock())),
        timedelta=timedelta,
        json=json,
        CUDAGraphMode=MODES,
        _agree_retry=Mock(return_value=decision),
        logger=Mock(),
    )
    sentinel = ns["WorkerSentinel"].__new__(ns["WorkerSentinel"])
    sentinel.worker = NS(
        rank=0,
        model_runner=NS(compilation_config=NS(cudagraph_mode=mode)),
        parallel_config=NS(
            world_size=2,
            fault_tolerance_config=NS(engine_recovery_timeout_sec=60, request_failure_policy=policy),
        ),
    )
    sentinel._graph_recovery_pending = sentinel._non_kv_repair_attempted = False
    sentinel.prefix_reset_required = False
    sentinel._recovery_connector_workers = Mock(return_value=[])
    sentinel._stop_device = Mock()
    sentinel._classify_uce = Mock(return_value=decision == b"kv")
    sentinel._prepare_retry(
        NS(
            request_id="round",
            params=dict(
                recovery_round="round",
                dp_group_rank=0,
                dp_group_size=2,
                dp_master_ip="127.0.0.1",
                recovery_store_port=1234,
                abort=abort,
            ),
        )
    )
    assert sentinel._graph_recovery_pending is expected
    assert sentinel._retry_hbm_detected is (decision == b"kv")


@pytest.mark.parametrize("mode", [MODES.NONE, MODES.FULL, MODES.PIECEWISE])
def test_non_hbm_retry_preserves_graphs_and_only_rebuilds_mc2(recovery, mode):
    ns, worker, events = recovery
    runner = worker.model_runner
    runner.compilation_config.cudagraph_mode = mode
    old_graphs = dict(runner.cudagraph_manager.graphs)
    ns["recover_acl_graphs"](worker, "round", hbm_detected=False)
    assert events == ["mc2"]
    assert runner.cudagraph_manager.graphs == old_graphs
    runner.cudagraph_manager.release_graphs.assert_not_called()
    runner.capture_model.assert_not_called()
    runner._dummy_run.assert_not_called()


@pytest.mark.parametrize("hbm_detected", [False, True])
def test_eager_retry_only_rebuilds_mc2(recovery, hbm_detected):
    ns, worker, events = recovery
    worker.model_runner.compilation_config.cudagraph_mode = MODES.NONE
    ns["recover_acl_graphs"](worker, "round", hbm_detected=hbm_detected)
    assert events == ["mc2"]


@pytest.mark.parametrize("hbm_detected", [False, True])
def test_mc2_failure_propagates(recovery, hbm_detected):
    ns, worker, _ = recovery
    ns["_rebuild_mc2_after_recovery"].side_effect = RuntimeError("MC2 restore failed")
    with pytest.raises(RuntimeError, match="MC2 restore failed"):
        ns["recover_acl_graphs"](worker, "round", hbm_detected=hbm_detected)
