# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import gc
import json
import multiprocessing
import os
import tempfile
import time
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free

MODELS = [
    # Offline data parallel mode will be not supported/useful for dense models
    # "Qwen/Qwen3-0.6B",
    "vllm-ascend/DeepSeek-V2-Lite-W8A8",
]

PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

_WORKER_EXTENSION_CLS = "tests.e2e.pull_request.two_card.aclgraph.test_aclgraph_capture_replay.AclGraphMetricsWorker"


def _normalize_capture_desc(desc: Any) -> tuple[Any, ...]:
    """Return a JSON-safe canonical key for a BatchExecutionDescriptor."""
    return (
        desc.cg_mode.name,
        int(desc.num_tokens),
        desc.num_reqs,
        desc.uniform_token_count,
        desc.max_query_len,
        int(desc.num_active_loras),
        int(desc.num_ubatches),
    )


class AclGraphMetricsWorker:
    """Worker extension that inspects captured ACL graphs and records inference steps.

    Runs inside spawned worker processes (avoiding fork-mode monkeypatching).
    Hooks are installed after engine construction, so all dispatch/replay
    counters are inference-only: startup capture and MC2 profile warmup
    (vllm_ascend/worker/v2/model_runner.py) occur before installation.
    """

    model_runner: Any
    vllm_config: Any
    _aclgraph_metrics_hook_stack: contextlib.ExitStack | None
    _aclgraph_metrics_state: dict[str, Any]

    def _restore_hooks(self) -> None:
        stack = getattr(self, "_aclgraph_metrics_hook_stack", None)
        if stack is None:
            return
        self._aclgraph_metrics_hook_stack = None
        stack.close()

    def aclgraph_metrics(self, action: str) -> dict[str, Any]:
        """Install/collect capture bucket membership and per-forward inference traces."""
        from vllm.config.compilation import CUDAGraphMode

        from vllm_ascend.compilation.acl_graph import _acl_graph_wrappers

        runner = self.model_runner
        mgr = runner.cudagraph_manager
        assert mgr is not None, "Expected ACLGraph manager to be initialized"

        if action == "install":
            self._restore_hooks()
            pw_wrappers = [w for w in _acl_graph_wrappers if w.runtime_mode == CUDAGraphMode.PIECEWISE]
            planned_full_descs = sorted(
                _normalize_capture_desc(desc) for desc in mgr._capture_descs.get(CUDAGraphMode.FULL, [])
            )
            captured_full_descs = sorted(_normalize_capture_desc(desc) for desc in mgr.graphs)
            planned_pw_tokens = sorted(
                int(desc.num_tokens) for desc in mgr._capture_descs.get(CUDAGraphMode.PIECEWISE, [])
            )
            captured_pw_tokens_per_segment = [
                sorted(
                    int(batch_desc.num_tokens)
                    for batch_desc, entry in wrapper.concrete_aclgraph_entries.items()
                    if entry.aclgraph is not None
                )
                for wrapper in pw_wrappers
            ]

            orig_npu_replay = torch.npu.NPUGraph.replay
            orig_run_fullgraph = mgr.run_fullgraph
            orig_run_pw_graph = mgr.run_pw_graph
            orig_execute_model = runner.execute_model
            orig_dummy_run = runner._dummy_run

            sched_cfg = self.vllm_config.scheduler_config
            async_retire_lag = (
                int(getattr(sched_cfg, "async_scheduling_depth", 2)) - 1 if sched_cfg.async_scheduling else 0
            )
            state: dict[str, Any] = {
                "cudagraph_mode": mgr.cudagraph_mode.name,
                "num_layers": int(self.vllm_config.model_config.hf_text_config.num_hidden_layers),
                "dp_sync_interval": int(self.vllm_config.parallel_config.dp_sync_interval),
                "async_retire_lag": async_retire_lag,
                "planned_full_descs": planned_full_descs,
                "captured_full_descs": captured_full_descs,
                "planned_pw_tokens": planned_pw_tokens,
                "captured_pw_tokens_per_segment": captured_pw_tokens_per_segment,
                "replay": 0,
                "full_steps": 0,
                "pw_steps": 0,
                "dummy_run": 0,
                "empty_exec_model": 0,
                "empty_exec_dispatches": 0,
                "empty_exec_replays": 0,
                "steps": [],
            }

            def observed_npu_replay(graph_self, *args, **kwargs):
                state["replay"] += 1
                return orig_npu_replay(graph_self, *args, **kwargs)

            def observed_run_fullgraph(*args, **kwargs):
                state["full_steps"] += 1
                return orig_run_fullgraph(*args, **kwargs)

            def observed_run_pw_graph(*args, **kwargs):
                state["pw_steps"] += 1
                return orig_run_pw_graph(*args, **kwargs)

            def observed_execute_model(*args, **kwargs):
                scheduler_output = args[0] if args else kwargs.get("scheduler_output")
                dummy_run = bool(kwargs.get("dummy_run", args[2] if len(args) > 2 else False))
                total_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0))
                req_tokens = {
                    str(req_id): int(tok)
                    for req_id, tok in (getattr(scheduler_output, "num_scheduled_tokens", None) or {}).items()
                }
                new_req_ids = [
                    str(getattr(req, "req_id", req))
                    for req in (getattr(scheduler_output, "scheduled_new_reqs", None) or ())
                ]
                num_preempted = len(getattr(scheduler_output, "preempted_req_ids", None) or ())

                replay_before = state["replay"]
                full_before = state["full_steps"]
                pw_before = state["pw_steps"]
                result = orig_execute_model(*args, **kwargs)

                replay_delta = state["replay"] - replay_before
                full_delta = state["full_steps"] - full_before
                pw_delta = state["pw_steps"] - pw_before

                # Exclude empty async-scheduler finalization calls (no work and not dummy).
                if not dummy_run and total_tokens == 0:
                    state["empty_exec_model"] += 1
                    state["empty_exec_dispatches"] += full_delta + pw_delta
                    state["empty_exec_replays"] += replay_delta
                else:
                    has_prefill = (not dummy_run) and (bool(new_req_ids) or any(t > 1 for t in req_tokens.values()))
                    state["steps"].append(
                        {
                            "dummy": bool(dummy_run),
                            "req_tokens": {} if dummy_run else req_tokens,
                            "new_req_ids": [] if dummy_run else new_req_ids,
                            "num_preempted": num_preempted,
                            "has_prefill": has_prefill,
                            "full_delta": full_delta,
                            "pw_delta": pw_delta,
                            "replay_delta": replay_delta,
                        }
                    )
                return result

            def observed_dummy_run(*args, **kwargs):
                state["dummy_run"] += 1
                return orig_dummy_run(*args, **kwargs)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(torch.npu.NPUGraph, "replay", observed_npu_replay))
                stack.enter_context(patch.object(mgr, "run_fullgraph", observed_run_fullgraph))
                stack.enter_context(patch.object(mgr, "run_pw_graph", observed_run_pw_graph))
                stack.enter_context(patch.object(runner, "execute_model", observed_execute_model))
                stack.enter_context(patch.object(runner, "_dummy_run", observed_dummy_run))
                self._aclgraph_metrics_hook_stack = stack.pop_all()
            self._aclgraph_metrics_state = state
            return {"installed": True}

        if action == "collect":
            self._restore_hooks()
            return dict(self._aclgraph_metrics_state)

        raise ValueError(f"Unsupported aclgraph_metrics action: {action!r}")


def _derive_expected_active_steps(
    rank: int,
    steps: list[dict[str, Any]],
    num_local_prompts: int,
    max_tokens: int,
) -> list[int]:
    """Track each local request from admission through max_tokens contiguous outputs."""
    admitted_at: dict[str, int] = {}
    scheduled_steps: dict[str, list[int]] = {}
    actual_active: list[int] = []

    for step_idx, step in enumerate(steps):
        assert step["num_preempted"] == 0, f"Rank {rank} step {step_idx}: unexpected request preemption in fixture"
        if step["dummy"]:
            continue

        actual_active.append(step_idx)
        req_tokens: dict[str, int] = step["req_tokens"]
        assert len(req_tokens) > 0, f"Rank {rank} step {step_idx}: non-dummy step scheduled no local requests"

        for req_id in step["new_req_ids"]:
            assert req_id not in admitted_at, f"Rank {rank} step {step_idx}: request {req_id!r} admitted more than once"
            assert req_id in req_tokens, (
                f"Rank {rank} step {step_idx}: newly admitted request {req_id!r} missing from scheduled tokens"
            )
            admitted_at[req_id] = step_idx
            scheduled_steps[req_id] = []

        for req_id, tok in req_tokens.items():
            assert req_id in admitted_at, f"Rank {rank} step {step_idx}: request {req_id!r} scheduled before admission"
            assert tok >= 1, f"Rank {rank} step {step_idx}: invalid token count {tok} for request {req_id!r}"
            if step_idx > admitted_at[req_id]:
                # No split prefill: every step after admission must decode 1 token.
                assert tok == 1, (
                    f"Rank {rank} step {step_idx}: split prefill detected for request {req_id!r} (tok={tok})"
                )
            scheduled_steps[req_id].append(step_idx)

    assert len(admitted_at) == num_local_prompts, (
        f"Rank {rank}: expected {num_local_prompts} admitted prompts, got {len(admitted_at)}"
    )
    for req_id, start_idx in admitted_at.items():
        req_steps = scheduled_steps[req_id]
        expected_span = list(range(start_idx, start_idx + max_tokens))
        assert req_steps == expected_span, (
            f"Rank {rank}: request {req_id!r} scheduled on steps {req_steps}, "
            f"expected contiguous {max_tokens}-step span {expected_span}"
        )

    assert len(actual_active) > 0, f"Rank {rank}: no active forward steps recorded"
    return actual_active


def _validate_aclgraph_metrics(metrics_by_rank: list[dict[str, Any]], max_tokens: int) -> None:
    """Validate capture bucket membership, request-derived wave alignment, and per-step dispatch."""
    assert len(metrics_by_rank) > 0, "Expected non-empty DP rank metrics"

    ref = metrics_by_rank[0]
    dp_sync_interval = ref["dp_sync_interval"]
    assert dp_sync_interval > 0, f"Invalid dp_sync_interval: {dp_sync_interval}"
    async_retire_lag = int(ref.get("async_retire_lag", 0))
    assert async_retire_lag >= 0, f"Invalid async_retire_lag: {async_retire_lag}"

    ref_planned_full = ref["planned_full_descs"]
    ref_planned_pw_tokens = ref["planned_pw_tokens"]
    assert len(ref_planned_full) > 0, "Expected at least one planned FULL capture descriptor"
    assert len(ref_planned_pw_tokens) > 0, "Expected at least one planned PIECEWISE token bucket"

    # Metric 1: Capture bucket membership and cross-rank plan parity.
    active_indices_by_rank: list[list[int]] = []
    for m in metrics_by_rank:
        rank = m["rank"]
        assert m["dp_sync_interval"] == dp_sync_interval
        assert int(m.get("async_retire_lag", 0)) == async_retire_lag
        assert m["cudagraph_mode"] == "FULL_AND_PIECEWISE", (
            f"Rank {rank}: unexpected cudagraph mode {m['cudagraph_mode']}"
        )
        assert m["generated_lengths"] == [max_tokens] * m["num_local_prompts"], (
            f"Rank {rank}: expected {max_tokens} tokens per prompt, got {m['generated_lengths']}"
        )

        # FULL descriptor membership (exact sorted list + identical plan across DP ranks).
        assert m["planned_full_descs"] == ref_planned_full, (
            f"Rank {rank}: FULL capture plan diverged from rank 0 "
            f"(rank0={len(ref_planned_full)}, rank{rank}={len(m['planned_full_descs'])})"
        )
        assert m["captured_full_descs"] == m["planned_full_descs"], (
            f"Rank {rank}: captured FULL descriptors do not match planned descriptors"
        )

        # PIECEWISE per-segment token-bucket membership and cross-rank plan parity.
        expected_segments = m["num_layers"] + 1
        assert m["planned_pw_tokens"] == ref_planned_pw_tokens, (
            f"Rank {rank}: PIECEWISE capture plan diverged from rank 0 "
            f"(rank0={ref_planned_pw_tokens}, rank{rank}={m['planned_pw_tokens']})"
        )
        seg_buckets = m["captured_pw_tokens_per_segment"]
        assert len(seg_buckets) == expected_segments, (
            f"Rank {rank}: expected {expected_segments} piecewise wrappers, got {len(seg_buckets)}"
        )
        for seg_idx, tokens in enumerate(seg_buckets):
            assert tokens == m["planned_pw_tokens"], (
                f"Rank {rank} segment {seg_idx}: captured PIECEWISE token buckets {tokens} != "
                f"planned {m['planned_pw_tokens']}"
            )

        # Metric 2: Per-request admission spans and scheduling assumptions.
        assert m["empty_exec_dispatches"] == 0 and m["empty_exec_replays"] == 0, (
            f"Rank {rank}: empty scheduler finalization calls triggered unexpected graph work "
            f"(dispatches={m['empty_exec_dispatches']}, replays={m['empty_exec_replays']})"
        )
        active_indices = _derive_expected_active_steps(
            rank,
            m["steps"],
            m["num_local_prompts"],
            max_tokens,
        )
        active_indices_by_rank.append(active_indices)

    # Metric 3: DP Wave Alignment & Dummy Runs derived from request spans.
    first_starts = [indices[0] for indices in active_indices_by_rank]
    assert min(first_starts) == 0, f"Expected at least one DP rank to start work on step 0, got starts {first_starts}"
    max_active_end = max(indices[-1] + 1 for indices in active_indices_by_rank)
    # Under async scheduling, the final forward's output retires async_retire_lag
    # iterations later, so a last forward landing on a DP sync checkpoint still
    # reports unfinished until that retirement step.
    completion_step = max_active_end + async_retire_lag
    aligned_steps = ((completion_step + dp_sync_interval - 1) // dp_sync_interval) * dp_sync_interval
    real_step_counts = [len(indices) for indices in active_indices_by_rank]

    for m, n_real in zip(metrics_by_rank, real_step_counts):
        rank = m["rank"]
        steps = m["steps"]
        assert len(steps) == aligned_steps, (
            f"Rank {rank}: non-empty forward count ({len(steps)}) != aligned_steps ({aligned_steps})"
        )
        dummy_steps = [s for s in steps if s["dummy"]]
        expected_dummy = aligned_steps - n_real
        assert len(dummy_steps) == expected_dummy and m["dummy_run"] == expected_dummy, (
            f"Rank {rank}: dummy_run mismatch (expected={expected_dummy}, "
            f"step_dummies={len(dummy_steps)}, hook_dummy_run={m['dummy_run']})"
        )

    # Metric 4: Per-forward coordinated dispatch mode and NPUGraph.replay calls during inference.
    coordinated_prefill_steps = 0
    for step_idx in range(aligned_steps):
        step_across_ranks = [m["steps"][step_idx] for m in metrics_by_rank]
        any_prefill = any(s["has_prefill"] for s in step_across_ranks)
        if any_prefill:
            coordinated_prefill_steps += 1

        for m, step in zip(metrics_by_rank, step_across_ranks):
            rank = m["rank"]
            expected_step = (0, 1, len(m["captured_pw_tokens_per_segment"])) if any_prefill else (1, 0, 1)
            got_step = (step["full_delta"], step["pw_delta"], step["replay_delta"])
            assert got_step == expected_step, (
                f"Rank {rank} step {step_idx}: expected (full, pw, replay)={expected_step} "
                f"for any_prefill={any_prefill}, got {got_step} ({step})"
            )

    total_local_prompts = sum(m["num_local_prompts"] for m in metrics_by_rank)
    assert 1 <= coordinated_prefill_steps <= total_local_prompts, (
        f"Expected 1..{total_local_prompts} coordinated prefill steps, got {coordinated_prefill_steps}"
    )

    for m, n_real in zip(metrics_by_rank, real_step_counts):
        rank = m["rank"]
        num_pw_segments = len(m["captured_pw_tokens_per_segment"])
        assert m["pw_steps"] == coordinated_prefill_steps, (
            f"Rank {rank}: pw_steps ({m['pw_steps']}) != coordinated_prefill_steps ({coordinated_prefill_steps})"
        )
        assert m["full_steps"] == aligned_steps - coordinated_prefill_steps, (
            f"Rank {rank}: full_steps ({m['full_steps']}) != {aligned_steps - coordinated_prefill_steps}"
        )
        expected_replay = m["pw_steps"] * num_pw_segments + m["full_steps"]
        assert m["replay"] == expected_replay, (
            f"Rank {rank}: NPUGraph.replay count mismatch. Expected: {expected_replay}, Got: {m['replay']}"
        )
        print(
            f"[max_tokens={max_tokens}] rank={rank}: mode={m['cudagraph_mode']}, "
            f"full_plan={len(m['planned_full_descs'])}, pw_plan={num_pw_segments}x{len(m['planned_pw_tokens'])}, "
            f"real={n_real}, dummy={m['dummy_run']}, empty={m['empty_exec_model']}, "
            f"pw={m['pw_steps']}, full={m['full_steps']}, replays={m['replay']}",
            flush=True,
        )


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def _run_worker_process(
    rank: int,
    local_rank: int,
    world_size: int,
    master_ip: str,
    master_port: int,
    model: str,
    max_tokens: int,
    worker_extension_cls: str,
    result_path: str,
):
    """Spawned DP worker entry point that runs generation and writes metrics to JSON."""
    from vllm import LLM, SamplingParams

    os.environ.update(
        {
            "VLLM_DP_RANK": str(rank),
            "VLLM_DP_RANK_LOCAL": str(local_rank),
            "VLLM_DP_SIZE": str(world_size),
            "VLLM_DP_MASTER_IP": master_ip,
            "VLLM_DP_MASTER_PORT": str(master_port),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            # Isolate this compiled-PIECEWISE test from developer Breakable opt-in.
            "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
        }
    )

    chunk_size = len(PROMPTS) // world_size
    start_idx = rank * chunk_size
    end_idx = start_idx + chunk_size if rank < world_size - 1 else len(PROMPTS)
    local_prompts = PROMPTS[start_idx:end_idx]

    llm = None
    installed = False
    succeeded = False
    try:
        llm = LLM(
            model=model,
            quantization="ascend",
            tensor_parallel_size=1,
            enable_expert_parallel=True,
            max_model_len=1024,
            trust_remote_code=True,
            worker_extension_cls=worker_extension_cls,
        )
        llm.collective_rpc("aclgraph_metrics", args=("install",))
        installed = True

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            ignore_eos=True,
        )
        outputs = llm.generate(local_prompts, sampling_params)
        generated_lengths = [len(o.outputs[0].token_ids) for o in outputs]

        worker_metrics = llm.collective_rpc("aclgraph_metrics", args=("collect",))[0]
        installed = False
        worker_metrics["rank"] = rank
        worker_metrics["num_local_prompts"] = len(local_prompts)
        worker_metrics["generated_lengths"] = generated_lengths
        _write_json_atomic(result_path, worker_metrics)
        succeeded = True
    finally:
        if llm is not None and installed:
            with contextlib.suppress(Exception):
                llm.collective_rpc("aclgraph_metrics", args=("collect",))
        try:
            if llm is not None:
                if succeeded:
                    llm.llm_engine.engine_core.shutdown()
                else:
                    with contextlib.suppress(Exception):
                        llm.llm_engine.engine_core.shutdown()
        finally:
            if llm is not None:
                del llm
            gc.collect()


def _run_spawned_workers(
    target: Any,
    args_per_rank: list[tuple[Any, ...]],
    timeout: float = 900.0,
) -> list[dict[str, Any]]:
    """Run spawned workers that each write a JSON result file, with fail-fast and cleanup."""
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="aclgraph_metrics_") as tmp_dir:
        result_paths = [os.path.join(tmp_dir, f"rank_{i}.json") for i in range(len(args_per_rank))]
        workers: list[Any] = []
        try:
            for rank_args, result_path in zip(args_per_rank, result_paths):
                p = ctx.Process(target=target, args=(*rank_args, result_path))
                p.start()
                workers.append(p)

            deadline = time.monotonic() + timeout
            while True:
                failed = [(p.pid, p.exitcode) for p in workers if p.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"Worker(s) failed with exit codes {failed}")
                if all(p.exitcode == 0 for p in workers):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    alive = [p.pid for p in workers if p.is_alive()]
                    raise TimeoutError(f"Timed out after {timeout:.1f}s waiting for workers (alive: {alive})")
                time.sleep(min(0.2, remaining))
        finally:
            for p in workers:
                if p.is_alive():
                    DPVllmRunner._terminate_data_parallel_process(p)
                else:
                    p.join(timeout=1.0)

        results: list[dict[str, Any]] = []
        for rank, result_path in enumerate(result_paths):
            if not os.path.exists(result_path):
                raise RuntimeError(f"Worker rank {rank} exited 0 without writing result file")
            with open(result_path, encoding="utf-8") as f:
                results.append(json.load(f))
        return sorted(results, key=lambda m: m["rank"])


@wait_until_npu_memory_free(0.7)
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_tokens", [4, 36])
def test_aclgraph_capture_and_replay_metrics(model: str, max_tokens: int):
    dp_size = 2
    port = get_open_port()
    args_per_rank = [
        (rank, rank, dp_size, "127.0.0.1", port, model, max_tokens, _WORKER_EXTENSION_CLS) for rank in range(dp_size)
    ]
    metrics_by_rank = _run_spawned_workers(_run_worker_process, args_per_rank)
    _validate_aclgraph_metrics(metrics_by_rank, max_tokens)
