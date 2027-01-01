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

from vllm_ascend.worker.sentinel import WorkerRecoveryResult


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
DESC = namedtuple("DESC", "cg_mode num_tokens num_ubatches num_active_loras uniform_token_count")


@pytest.fixture(params=["0.36.0", "main"])
def vllm_version_is(request):
    return lambda version: request.param == version


@pytest.fixture
def recovery(vllm_version_is):
    events: list[str | tuple[str, int]] = []
    sleep_manager = load_definitions(
        "vllm_ascend/device_allocator/sleep_mem_optimized.py",
        ["AclGraphSleepWakeupManager"],
        vllm_version_is=vllm_version_is,
        acl_graph=NS(_acl_graph_wrappers=[]),
        CudaGraphManager=NS,
    )["AclGraphSleepWakeupManager"]
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/graph_recovery.py",
        [
            "recover_acl_graphs",
            "_recover_v2_graphs",
            "_capture_descriptors",
            "_recapture_model",
            "validate_graph_recovery",
            "_iter_speculator_graph_managers",
        ],
        torch=NS(inference_mode=lambda: lambda fn: fn, npu=NS(synchronize=lambda: events.append("sync"))),
        CUDAGraphMode=MODES,
        logger=Mock(),
        set_current_vllm_config=lambda _: nullcontext(),
        get_dp_group=lambda: NS(dead_dp_ranks=set()),
        AclGraphSleepWakeupManager=sleep_manager,
        vllm_version_is=vllm_version_is,
    )
    ns["_rebuild_mc2_after_recovery"] = Mock(side_effect=lambda *_: events.append("mc2"))
    ns["_renew_graph_pool"] = Mock(side_effect=lambda _: events.append("pool"))
    descs = [DESC(MODES.FULL, n, 1, 0, 1) for n in (8, 2)]
    graph = NS(
        hidden_states=object(),
        aux_hidden_states=[object()],
        graphs={desc: object() for desc in descs},
        _graphs_captured=True,
    )

    if vllm_version_is("0.36.0"):
        graph._capture_descs = {MODES.FULL: descs}
    else:
        graph.plan = NS(capture_descs={MODES.FULL: tuple(descs)})

    def release():
        events.append("release_graphs")
        graph.graphs.clear()
        graph._graphs_captured = False

    def capture():
        events.append("capture")
        groups = graph._capture_descs if vllm_version_is("0.36.0") else graph.plan.capture_descs
        graph.graphs = {desc: object() for group in groups.values() for desc in group if desc.cg_mode == MODES.FULL}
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

    def release_runner():
        if runner.speculator is not None:
            runner.speculator.cudagraph_manager.release_graphs()
        graph.release_graphs()
        events.append("reset_pool")

    runner.release_graphs = Mock(side_effect=release_runner)

    def replay(n, **kwargs):
        assert not kwargs.get("valid_dummy_state_slots", False), "Replay must preserve live prefix ring pages"
        events.append(("replay", n))
        graph.recovery_replayed_graphs.add(next(d for d in descs if d.num_tokens == n))

    runner._dummy_run = Mock(side_effect=replay)
    return ns, NS(model_runner=runner, use_v2_model_runner=True, rank=0), events


@pytest.mark.parametrize("mode", [MODES.NONE, MODES.FULL, MODES.PIECEWISE])
def test_recapture_rebuilds_original_plan_before_replay(recovery, mode, vllm_version_is):
    ns, worker, events = recovery
    runner = worker.model_runner
    if mode == MODES.NONE:
        runner.compilation_config.cudagraph_mode = mode
        ns["recover_acl_graphs"](worker, "round")
        assert events == ["mc2"]
        return
    graph = runner.cudagraph_manager
    descriptors = [DESC(mode, n, 1, 0, 1) for n in (8, 2)]
    if vllm_version_is("0.36.0"):
        graph._capture_descs = {mode: descriptors}
    else:
        graph.plan = NS(capture_descs={mode: tuple(descriptors)})
    old_graphs = dict(graph.graphs)
    ns["recover_acl_graphs"](worker, "round")
    graph.release_graphs.assert_called_once_with()
    if vllm_version_is("0.36.0"):
        assert events.index("release_graphs") < events.index("mc2") < events.index("pool") < events.index("capture")
    else:
        runner.release_graphs.assert_called_once_with()
        ns["_renew_graph_pool"].assert_not_called()
        assert (
            events.index("release_graphs") < events.index("reset_pool") < events.index("mc2") < events.index("capture")
        )
    assert ns["_capture_descriptors"](graph) == tuple(descriptors)
    assert all(obj is not old_graphs.get(key) for key, obj in graph.graphs.items())
    expected = [8, 2] if mode == MODES.FULL else []
    assert [call.args[0] for call in runner._dummy_run.call_args_list] == expected


def test_eager_fallback_cannot_pass_decode_replay_validation(recovery):
    ns, worker, _ = recovery
    worker.model_runner._dummy_run.side_effect = None
    with pytest.raises(RuntimeError, match="did not replay"):
        ns["recover_acl_graphs"](worker, "round")
    assert worker.model_runner.cudagraph_manager.recovery_replayed_graphs is None


@pytest.fixture
def retry_worker():
    events = []
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py",
        ["WorkerSentinel"],
        WorkerRecoveryResult=WorkerRecoveryResult,
        GPUWorkerSentinel=type("Base", (), {"retry": Mock(side_effect=lambda *_: events.append("groups"))}),
        mooncake_recovery=NS(restore_kv_transfer_resources=Mock(side_effect=lambda *_: events.append("transfers"))),
        logger=Mock(),
        use_cann_megamoe=lambda _: False,
        get_dp_group=lambda: NS(dead_dp_ranks=set()),
        recover_acl_graphs=Mock(side_effect=lambda *_: events.append("graphs")),
    )
    sentinel = ns["WorkerSentinel"].__new__(ns["WorkerSentinel"])
    sentinel.worker = NS(rank=0, vllm_config=NS(), model_runner=NS())
    sentinel._requires_restart = False
    sentinel.worker_faulted = True

    def prepare(_):
        events.append("prepare")
        return True, ([object()], []), True

    sentinel._agree_retry_and_release_transfers = Mock(side_effect=prepare)
    sentinel._release_kv_transfer_resources = Mock()
    sentinel.reset_device = Mock(side_effect=lambda: events.append("reset"))
    return sentinel, ns, events


@pytest.mark.parametrize("device", ["A3", "A5"])
@pytest.mark.parametrize("mode", ["hbm", "peer_hbm", "normal", "scale_down"])
def test_recovery_stage_order(retry_worker, mode, device):
    sentinel, ns, events = retry_worker

    def prepare(_):
        events.append("prepare")
        return mode == "hbm", ([object()], []), device != "A3" or mode != "normal"

    sentinel._agree_retry_and_release_transfers.side_effect = prepare
    result = sentinel.retry(NS(instruction="scale_down" if mode == "scale_down" else "retry", request_id="round"))
    assert result == (
        None
        if mode == "scale_down"
        else WorkerRecoveryResult(reset_prefix_cache=mode == "hbm", kv_transfer_recovered=True)
    )
    assert events == (
        ["reset", "groups"]
        if mode == "scale_down"
        else ["prepare", "reset", "groups", "transfers"] + ([] if device == "A3" and mode == "normal" else ["graphs"])
    )
    if mode == "scale_down":
        sentinel._agree_retry_and_release_transfers.assert_not_called()
        sentinel._release_kv_transfer_resources.assert_not_called()
        ns["mooncake_recovery"].restore_kv_transfer_resources.assert_not_called()
    assert sentinel.fault_info is None
    assert not sentinel.worker_faulted and not sentinel._requires_restart


@pytest.mark.parametrize("stage", ["reset", "groups", "transfers", "graphs"])
def test_failed_recovery_blocks_retry_and_scale_down(retry_worker, stage):
    sentinel, ns, events = retry_worker
    method = {
        "prepare": sentinel._agree_retry_and_release_transfers,
        "reset": sentinel.reset_device,
        "transfers": ns["mooncake_recovery"].restore_kv_transfer_resources,
        "graphs": ns["recover_acl_graphs"],
        "groups": ns["GPUWorkerSentinel"].retry,
    }[stage]
    method.side_effect = RuntimeError("recovery failed")
    with pytest.raises(RuntimeError, match="recovery failed"):
        sentinel.retry(NS(instruction="retry", request_id="round"))
    assert sentinel.worker_faulted and sentinel._requires_restart
    before = events.copy()
    for instruction in ("retry", "scale_down"):
        with pytest.raises(RuntimeError, match="engine restart required"):
            sentinel.retry(NS(instruction=instruction, request_id="next"))
    assert events == before


@pytest.mark.parametrize(
    "decision",
    [
        "normal",
        "kv",
        "non_kv",
        "peer_non_kv",
        "stop_failed",
        "unsupported_normal",
        "unsupported_kv",
        "peer_kv",
    ],
)
@pytest.mark.parametrize("device", ["A3", "A5"])
def test_retry_classification_controls_teardown(retry_worker, decision, device):
    sentinel, ns, events = retry_worker
    non_kv = decision in ("non_kv", "peer_non_kv")
    local_kv = decision in ("kv", "peer_non_kv", "unsupported_kv")
    classification = b"non_kv" if non_kv else b"kv" if local_kv or decision == "peer_kv" else b"normal"
    ns.update(
        torch=NS(distributed=Mock(), npu=Mock()),
        torch_npu=NS(npu=Mock()),
        NPUPlatform=Mock(),
        timedelta=timedelta,
        json=json,
        _agree_fault_classification=Mock(return_value=classification),
        get_ascend_device_type=lambda: device,
        AscendDeviceType=NS(A3="A3"),
        HbmUceNonKvFault=type("NonKv", (RuntimeError,), {}),
        classify_uce_after_stop=Mock(return_value=local_kv),
        validate_graph_recovery=Mock(
            side_effect=RuntimeError("unsupported graph") if non_kv or decision.startswith("unsupported") else None
        ),
    )
    sentinel.worker.parallel_config = NS(world_size=2, fault_tolerance_config=NS(engine_recovery_timeout_sec=60))
    sentinel.worker.model_runner = NS(kv_caches=[])
    sentinel.device = NS(index=0)
    sentinel._prepare_retry_transfers = Mock(side_effect=lambda *args: events.append("teardown"))
    ns["torch_npu"].npu.stop_device.return_value = int(decision == "stop_failed")
    ns["torch"].distributed.PrefixStore.return_value.multi_get.return_value = (
        [b"non_kv", b"[false,true]"] if decision == "non_kv" else [b"[true,true]"] * 2
    )
    if decision == "non_kv":
        ns["classify_uce_after_stop"].side_effect = ns["HbmUceNonKvFault"]()
    request = NS(
        request_id="round",
        params=dict(
            recovery_round="round",
            dp_group_rank=0,
            dp_group_size=2,
            dp_master_ip="127.0.0.1",
            recovery_store_port=1234,
            abort=True,
            dead_dp_ranks=[1],
        ),
    )
    prepare = type(sentinel)._agree_retry_and_release_transfers
    recover_graphs = device != "A3" or classification == b"kv"
    succeeds = decision in ("normal", "kv", "peer_kv") or (decision == "unsupported_normal" and not recover_graphs)
    if succeeds:
        assert prepare(sentinel, request) == (local_kv, None, recover_graphs)
        assert sentinel._prepare_retry_transfers.call_args.args[-1] is (classification == b"kv")
        assert ns["_agree_fault_classification"].call_count == 1
    elif decision == "peer_non_kv":
        result = prepare(sentinel, request)
        assert result.error and result.reset_prefix_cache and not result.kv_transfer_recovered
        assert not sentinel._requires_restart
    else:
        with pytest.raises(SystemExit if decision == "non_kv" else RuntimeError):
            prepare(sentinel, request)
    if not succeeds:
        sentinel._prepare_retry_transfers.assert_not_called()
    if non_kv or decision == "stop_failed" or not recover_graphs:
        ns["validate_graph_recovery"].assert_not_called()
    else:
        ns["validate_graph_recovery"].assert_called_once_with(sentinel.worker, [1])
    assert sentinel.reset_device.call_count == int(non_kv)
    assert ns["classify_uce_after_stop"].call_count == int(decision != "stop_failed")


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


@pytest.mark.parametrize("instruction", ["retry", "scale_down"])
def test_rejected_prepare_does_not_lock_out_next_command(retry_worker, instruction):
    sentinel, ns, events = retry_worker

    def reject(_):
        raise RuntimeError("abort required")

    sentinel._agree_retry_and_release_transfers.side_effect = reject
    with pytest.raises(RuntimeError, match="abort required"):
        sentinel.retry(NS(instruction="retry", request_id="first"))
    assert not sentinel._requires_restart
    sentinel._agree_retry_and_release_transfers.side_effect = lambda _: (True, ([], []), True)
    sentinel.retry(NS(instruction=instruction, request_id="second"))
    assert not sentinel._requires_restart


def test_scaled_down_recovery_rejected_before_teardown(recovery):
    ns, worker, events = recovery
    ns["get_dp_group"] = lambda: NS(dead_dp_ranks={1})
    with pytest.raises(RuntimeError, match="scale-down"):
        ns["recover_acl_graphs"](worker, "round")
    assert events == []


@pytest.mark.parametrize("mode", [MODES.NONE, MODES.FULL])
def test_encoder_recovery_rejected_before_teardown(recovery, mode):
    ns, worker, events = recovery
    worker.model_runner.compilation_config.cudagraph_mode = mode
    worker.model_runner.model_state = NS(supports_mm_inputs=True, encoder_runner=NS(has_cudagraph=lambda: True))
    with pytest.raises(RuntimeError, match="does not support encoder graphs"):
        ns["recover_acl_graphs"](worker, "round")
    assert events == []


@pytest.mark.parametrize("failure", [None, "missing_graph", "changed_plan", "not_captured", "never_captured"])
def test_recapture_releases_and_renews_speculator_draft_graphs(recovery, failure, vllm_version_is):
    ns, worker, events = recovery
    runner = worker.model_runner
    old_pool = object()
    new_pool = object()
    desc = DESC(MODES.FULL, 4, 1, 0, 2)
    key = desc if vllm_version_is("0.36.0") else (*desc, 3)
    draft_gm = NS(
        _graphs_captured=failure != "never_captured",
        graphs={} if failure == "never_captured" else {key: object()},
        pool=old_pool,
        hidden_states=object(),
        aux_hidden_states=[object()],
        intermediate_tensors=object(),
        release_graphs=Mock(side_effect=lambda: events.append("release_draft_graphs")),
    )
    if vllm_version_is("0.36.0"):
        draft_gm._capture_descs = {MODES.FULL: [desc]}
        runner.speculator = NS(query_cudagraph_manager=draft_gm)
    else:
        draft_gm.plan = None if failure == "never_captured" else NS(capture_descs={MODES.FULL: (desc,)})
        del draft_gm.pool
        runner.speculator = NS(cudagraph_manager=draft_gm)
    target_capture = runner.capture_model.side_effect

    def capture():
        target_capture()
        draft_gm._graphs_captured = failure not in ("not_captured", "never_captured")
        draft_gm.graphs = {} if failure in ("missing_graph", "never_captured") else {key: object()}
        if failure == "changed_plan":
            if vllm_version_is("0.36.0"):
                draft_gm._capture_descs = {}
            else:
                draft_gm.plan = NS(capture_descs={})

    runner.capture_model.side_effect = capture

    pool_ns = load_definitions(
        "vllm_ascend/worker/sentinel/graph_recovery.py",
        ["_renew_graph_pool", "_iter_speculator_graph_managers"],
        vllm_version_is=vllm_version_is,
        current_platform=NS(
            reset_global_graph_pool=Mock(side_effect=lambda: events.append("reset_pool")),
            get_global_graph_pool=Mock(return_value=new_pool),
        ),
        acl_graph=NS(_acl_graph_wrappers=[]),
        CudaGraphManager=NS,
        BreakableACLGraphWrapper=NS(_all_instances=[]),
    )
    ns["_renew_graph_pool"] = pool_ns["_renew_graph_pool"]

    if failure and failure != "never_captured":
        with pytest.raises(RuntimeError, match="draft"):
            ns["recover_acl_graphs"](worker, "round")
        assert runner.cudagraph_manager._graphs_captured
    else:
        ns["recover_acl_graphs"](worker, "round")

    draft_gm.release_graphs.assert_called_once()
    if not vllm_version_is("0.36.0"):
        runner.release_graphs.assert_called_once_with()
        assert events.count("reset_pool") == 1
        assert (
            events.index("release_draft_graphs")
            < events.index("reset_pool")
            < events.index("mc2")
            < events.index("capture")
        )
        assert not hasattr(draft_gm, "pool")
        assert not hasattr(runner.cudagraph_manager, "pool")
        return
    assert (
        events.index("release_draft_graphs")
        < events.index("mc2")
        < events.index("reset_pool")
        < events.index("capture")
    )
    assert draft_gm.pool is new_pool
    assert runner.cudagraph_manager.pool is new_pool
    assert draft_gm.hidden_states is None
    assert draft_gm.aux_hidden_states == []
    assert draft_gm.intermediate_tensors is None


def test_graph_recovery_module_imports_with_current_vllm(monkeypatch):
    # Import the full module against real vLLM; isolate only Ascend/NPU dependencies.
    import importlib.util
    import sys
    from types import ModuleType

    compilation = ModuleType("vllm_ascend.compilation")
    compilation.__dict__["acl_graph"] = NS()
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation", compilation)
    for name, attrs in {
        "vllm_ascend.compilation.breakable_aclgraph": {"BreakableACLGraphWrapper": Mock()},
        "vllm_ascend.device_allocator.sleep_mem_optimized": {
            "AclGraphSleepWakeupManager": Mock(),
            "HcclSleepWakeupManager": Mock(),
        },
        "vllm_ascend.distributed.parallel_state": {"get_mc2_group": Mock()},
        "vllm_ascend.utils": {"vllm_version_is": Mock()},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/sentinel/graph_recovery.py"
    spec = importlib.util.spec_from_file_location("hbm_graph_import_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.recover_acl_graphs)


def test_peer_non_kv_rejection_keeps_worker_eligible_for_scale_down(retry_worker):
    sentinel, _, events = retry_worker
    result = WorkerRecoveryResult(False, False, "Peer DP has non-KV UCE")
    sentinel._agree_retry_and_release_transfers.side_effect = None
    sentinel._agree_retry_and_release_transfers.return_value = result
    assert sentinel.retry(NS(instruction="retry", request_id="round")) == result
    assert sentinel.worker_faulted and not sentinel._requires_restart
    assert events == []
    sentinel.retry(NS(instruction="scale_down", request_id="scale"))
    assert events == ["reset", "groups"]
    assert not sentinel.worker_faulted


@pytest.mark.parametrize("capture_fails", [False, True])
@pytest.mark.parametrize("instance_override", [False, True])
def test_retry_skips_adaptive_profiling_and_restores_startup_behavior(capture_fails, instance_override):
    recapture = load_definitions("vllm_ascend/worker/sentinel/graph_recovery.py", ["_recapture_model"])[
        "_recapture_model"
    ]
    profile = Mock()
    runner = type("Runner", (), {"profile_adaptive_verification": profile})()
    if instance_override:
        runner.profile_adaptive_verification = profile
    runner.adaptive_verification = object()
    costs = runner.adaptive_verification

    def capture():
        runner.profile_adaptive_verification()
        assert runner.adaptive_verification is costs
        if capture_fails:
            raise RuntimeError("capture failed")
        return 42

    runner.capture_model = capture
    if capture_fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            recapture(runner)
    else:
        assert recapture(runner) == 42
    profile.assert_not_called()
    assert ("profile_adaptive_verification" in vars(runner)) == instance_override
    runner.profile_adaptive_verification()
    profile.assert_called_once()
