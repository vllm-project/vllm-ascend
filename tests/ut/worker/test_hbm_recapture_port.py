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
from typing import Any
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


@pytest.fixture
def recovery():
    events: list[str | tuple[str, int]] = []
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/graph_recovery.py",
        [
            "recover_acl_graphs",
            "_recover_v2_graphs",
            "_get_encoder_graph_manager",
            "validate_graph_recovery",
            "_iter_speculator_graph_managers",
        ],
        torch=NS(inference_mode=lambda: lambda fn: fn, npu=NS(synchronize=lambda: events.append("sync"))),
        CUDAGraphMode=MODES,
        logger=Mock(),
        set_current_vllm_config=lambda _: nullcontext(),
        get_dp_group=lambda: NS(dead_dp_ranks=set()),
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


@pytest.mark.parametrize("mode", [MODES.NONE, MODES.FULL, MODES.PIECEWISE])
def test_recapture_rebuilds_original_plan_before_replay(recovery, mode):
    ns, worker, events = recovery
    runner = worker.model_runner
    if mode == MODES.NONE:
        runner.compilation_config.cudagraph_mode = mode
        ns["recover_acl_graphs"](worker, "round")
        assert events == ["mc2"]
        return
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
    assert worker.model_runner.cudagraph_manager.recovery_replayed_graphs is None


@pytest.mark.parametrize("has_reset_api", [True, False])
def test_renew_graph_pool_discards_the_cached_pool(has_reset_api):
    # Older vLLM (before #67201) has no Platform.reset_global_graph_pool, so the
    # fallback must drop the class-level cache get_global_graph_pool reads.
    reset_calls = []

    class FakePlatform:
        _global_graph_pool: Any = object()

        def get_global_graph_pool(self):
            cls = type(self)
            if cls._global_graph_pool is None:
                cls._global_graph_pool = "new-pool"
            return cls._global_graph_pool

    class FakePlatformWithReset(FakePlatform):
        @classmethod
        def reset_global_graph_pool(cls):
            reset_calls.append("reset")
            cls._global_graph_pool = None

    wrapper = NS(graph_pool="old-pool")
    manager = NS(pool="old-pool")
    ns = load_definitions(
        "vllm_ascend/worker/sentinel/graph_recovery.py",
        ["_discard_cached_graph_pool", "_renew_graph_pool", "_iter_speculator_graph_managers"],
        current_platform=FakePlatformWithReset() if has_reset_api else FakePlatform(),
        acl_graph=NS(_acl_graph_wrappers=[wrapper]),
        BreakableACLGraphWrapper=type("BreakableWrapper", (), {"_all_instances": []}),
    )

    ns["_renew_graph_pool"](NS(cudagraph_manager=manager))

    assert wrapper.graph_pool == "new-pool"
    assert manager.pool == "new-pool"
    assert reset_calls == (["reset"] if has_reset_api else [])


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
        return True, ([object()], [])

    sentinel._agree_retry_and_release_transfers = Mock(side_effect=prepare)
    sentinel._release_kv_transfer_resources = Mock()
    sentinel.reset_device = Mock(side_effect=lambda: events.append("reset"))
    return sentinel, ns, events


@pytest.mark.parametrize("mode", ["hbm", "peer_hbm", "normal", "scale_down"])
def test_recovery_stage_order(retry_worker, mode):
    sentinel, ns, events = retry_worker

    def prepare(_):
        events.append("prepare")
        return mode == "hbm", ([object()], [])

    sentinel._agree_retry_and_release_transfers.side_effect = prepare
    result = sentinel.retry(NS(instruction="scale_down" if mode == "scale_down" else "retry", request_id="round"))
    assert result == (
        None
        if mode == "scale_down"
        else WorkerRecoveryResult(reset_prefix_cache=mode == "hbm", kv_transfer_recovered=True)
    )
    assert events == (
        ["reset", "groups"] if mode == "scale_down" else ["prepare", "reset", "groups", "transfers", "graphs"]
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
        "peer_unsupported",
    ],
)
def test_retry_classification_controls_teardown(retry_worker, decision):
    sentinel, ns, events = retry_worker
    non_kv = decision in ("non_kv", "peer_non_kv")
    local_kv = decision in ("kv", "peer_non_kv", "unsupported_kv")
    classification = b"non_kv" if non_kv else b"kv" if local_kv else b"normal"
    ns.update(
        torch=NS(distributed=Mock(), npu=Mock()),
        torch_npu=NS(npu=Mock()),
        NPUPlatform=Mock(),
        timedelta=timedelta,
        json=json,
        _agree_retry=Mock(
            side_effect=[classification, b"unsupported" if decision == "peer_unsupported" else b"normal"]
        ),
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
    if decision in ("normal", "kv"):
        assert prepare(sentinel, request) == (local_kv, None)
        assert sentinel._prepare_retry_transfers.call_args.args[-1] is local_kv
        ns["validate_graph_recovery"].assert_called_once_with([1])
        assert ns["_agree_retry"].call_count == 2
    elif decision == "peer_non_kv":
        result = prepare(sentinel, request)
        assert result.error and result.reset_prefix_cache and not result.kv_transfer_recovered
        assert not sentinel._requires_restart
    else:
        with pytest.raises(SystemExit if decision == "non_kv" else RuntimeError):
            prepare(sentinel, request)
    if decision not in ("normal", "kv"):
        sentinel._prepare_retry_transfers.assert_not_called()
    if non_kv or decision == "stop_failed":
        ns["validate_graph_recovery"].assert_not_called()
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
    sentinel._agree_retry_and_release_transfers.side_effect = lambda _: (True, ([], []))
    sentinel.retry(NS(instruction=instruction, request_id="second"))
    assert not sentinel._requires_restart


def test_scaled_down_recovery_rejected_before_teardown(recovery):
    ns, worker, events = recovery
    ns["get_dp_group"] = lambda: NS(dead_dp_ranks={1})
    with pytest.raises(RuntimeError, match="scale-down"):
        ns["recover_acl_graphs"](worker, "round")
    assert events == []


@pytest.mark.parametrize("mode", [MODES.NONE, MODES.FULL])
@pytest.mark.parametrize("missing_graph", [False, True])
def test_encoder_recapture(recovery, mode, missing_graph):
    ns, worker, events = recovery
    runner = worker.model_runner
    runner.compilation_config.cudagraph_mode = mode
    if mode == MODES.NONE:
        runner.cudagraph_manager._capture_descs = {}
    keys = {"image": {8, 16}, "video": {(8, (2,))}}
    encoder = NS(
        budget_graphs={path: dict.fromkeys(budgets, object()) for path, budgets in keys.items()},
        graph_pool=object(),
        update_stream=object(),
    )
    runner.model_state = NS(supports_mm_inputs=True, encoder_runner=NS(cudagraph_manager=encoder))

    def clear():
        events.append("encoder_clear")
        encoder.budget_graphs = {path: {} for path in keys}
        encoder.graph_pool = encoder.update_stream = None

    def capture():
        assert encoder.graph_pool is encoder.update_stream is None
        assert all(not graphs for graphs in encoder.budget_graphs.values())
        decoder_capture()
        encoder.graph_pool = object()
        encoder.budget_graphs = {path: dict.fromkeys(budgets, object()) for path, budgets in keys.items()}
        if missing_graph:
            encoder.budget_graphs["image"].pop(8)

    encoder.clear = Mock(side_effect=clear)
    encoder.is_captured = lambda: encoder.graph_pool is not None
    decoder_capture = runner.capture_model.side_effect
    runner.capture_model.side_effect = capture
    if missing_graph:
        with pytest.raises(RuntimeError, match="original encoder graphs"):
            ns["recover_acl_graphs"](worker, "round")
    else:
        for _ in range(2):
            ns["recover_acl_graphs"](worker, "round")
        assert encoder.clear.call_count == 2
    assert events.index("encoder_clear") < events.index("mc2") < events.index("pool") < events.index("capture")


def test_recapture_releases_and_renews_speculator_draft_graphs(recovery):
    ns, worker, events = recovery
    runner = worker.model_runner
    old_pool = object()
    new_pool = object()
    draft_gm = NS(
        pool=old_pool,
        hidden_states=object(),
        aux_hidden_states=[object()],
        intermediate_tensors=object(),
        release_graphs=Mock(side_effect=lambda: events.append("release_draft_graphs")),
    )
    runner.speculator = NS(query_cudagraph_manager=draft_gm)

    class FakePlatform:
        # v0.34.0's vLLM has no reset_global_graph_pool; _discard_cached_graph_pool
        # reaches this classmethod when the platform exposes the helper.
        @classmethod
        def reset_global_graph_pool(cls):
            events.append("reset_pool")

        def get_global_graph_pool(self):
            return new_pool

    pool_ns = load_definitions(
        "vllm_ascend/worker/sentinel/graph_recovery.py",
        ["_discard_cached_graph_pool", "_renew_graph_pool", "_iter_speculator_graph_managers"],
        current_platform=FakePlatform(),
        acl_graph=NS(_acl_graph_wrappers=[]),
        BreakableACLGraphWrapper=NS(_all_instances=[]),
    )
    ns["_renew_graph_pool"] = pool_ns["_renew_graph_pool"]

    ns["recover_acl_graphs"](worker, "round")

    draft_gm.release_graphs.assert_called_once()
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
