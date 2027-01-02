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
import math
import multiprocessing
import os
import tempfile
import time
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import DPVllmRunner, cleanup_dist_env_and_memory, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import PROMPTS_LONG, PROMPTS_SHORT

QWEN3 = "Qwen/Qwen3-0.6B"
DEEPSEEK_V2_LITE = "vllm-ascend/DeepSeek-V2-Lite-W8A8"
_WORKER_EXTENSION_CLS = "tests.e2e.pull_request.four_card.test_graph_mode.AclGraphModeWorker"

# Inherited from tests/e2e/pull_request/utils.py::compare_logprobs
ATOL = 0.0689

_SAMPLING_PARAMS = SamplingParams(
    max_tokens=16,
    temperature=0.0,
    top_p=1.0,
    top_k=0,
    logprobs=20,
)

_QWEN_BASE: dict[str, Any] = {
    "model": QWEN3,
    "quantization": None,
    "prompts": {"short": PROMPTS_SHORT, "long": PROMPTS_LONG},
    "tensor_parallel_size": 4,
    "data_parallel_size": 1,
    "enable_expert_parallel": False,
}

CASE_QWEN_EAGER = {
    "name": "qwen3_eager",
    **_QWEN_BASE,
    "enforce_eager": True,
}

CASE_QWEN_ACLGRAPH = {
    "name": "qwen3_full",
    **_QWEN_BASE,
    "compilation_config": {"max_cudagraph_capture_size": 24, "cudagraph_mode": "FULL"},
    "expected_cudagraph_mode": "FULL",
    "expected_breakable": False,
    # TODO: it increases after profile graph memory is disabled, investigate later
    "baseline_capture_mem": 0.30,
    "capture_mem_tolerance": 1.3,
}

_DS_BASE: dict[str, Any] = {
    "model": DEEPSEEK_V2_LITE,
    "quantization": "ascend",
    "prompts": {"short": PROMPTS_SHORT, "long": PROMPTS_LONG},
    # Match max_cudagraph_capture_size=24 so eager (which clears capture sizes
    # and derives MC2 capacity from max_num_seqs * decode_query_len) picks the
    # same A3 EP4 MC2/ALLTOALL route as the graph cases on long prefills.
    "max_num_seqs": 24,
    "tensor_parallel_size": 2,
    "data_parallel_size": 2,
    "enable_expert_parallel": True,
    # Keep this ACL graph regression on the non-SP path; upstream SP has
    # dedicated DP2/TP2 functional and precision coverage in
    # test_sequence_parallel_linear.py.
    "all2all_backend": "flashinfer_all2allv",
}

CASE_DS_EAGER = {
    "name": "ds_eager",
    **_DS_BASE,
    "enforce_eager": True,
}

CASE_DS_ACLGRAPH = {
    "name": "ds_full_and_piecewise",
    **_DS_BASE,
    "compilation_config": {"max_cudagraph_capture_size": 24, "cudagraph_mode": "FULL_AND_PIECEWISE"},
    # platform.py disables torch.compile when cudagraph_mode=NONE, so the eager
    # baseline cannot run AddRMSNormQuantFusionPass. Disable fuse_norm_quant
    # here to compare unfused FULL_AND_PIECEWISE graph execution against the
    # same-device eager baseline while keeping piecewise splitting,
    # fuse_act_quant, and npugraph_ex active. Default fused dynamic INT8
    # execution (AddRMSNormDynamicQuantPatternNoBias) is not covered by this
    # parity check.
    "additional_config": {"ascend_compilation_config": {"fuse_norm_quant": False}},
    "expected_cudagraph_mode": "FULL_AND_PIECEWISE",
    "expected_breakable": False,
    "baseline_capture_mem": 0.68,
    "capture_mem_tolerance": 1.5,
}

CASE_DS_BREAKABLE_ACLGRAPH = {
    "name": "ds_breakable",
    **_DS_BASE,
    "compilation_config": {"max_cudagraph_capture_size": 24, "cudagraph_mode": "FULL_AND_PIECEWISE"},
    "env_vars": {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1"},
    "expected_cudagraph_mode": "FULL_AND_PIECEWISE",
    "expected_breakable": True,
    "baseline_capture_mem": 0.68,
    "capture_mem_tolerance": 1.5,
}


def _new_window_state() -> dict[str, Any]:
    return {
        "steps": [],
        "empty_exec_calls": 0,
        "empty_exec_dispatches": 0,
        "empty_exec_replays": 0,
    }


class AclGraphModeWorker:
    """Worker extension that reports ACLGraph capture, memory, and per-step replay stats.

    Runs inside spawned workers so capture memory and per-window dispatch/replay
    assertions apply uniformly across TP and DP cases without fork-mode
    monkeypatching. Hooks are installed after engine construction, so counters
    measure inference only (excluding capture and startup warmup).
    """

    model_runner: Any
    npugraph_memory_bytes: int
    _aclgraph_mode_hook_stack: contextlib.ExitStack | None
    _aclgraph_mode_state: dict[str, Any]

    def _restore_hooks(self) -> None:
        stack = getattr(self, "_aclgraph_mode_hook_stack", None)
        if stack is None:
            return
        self._aclgraph_mode_hook_stack = None
        stack.close()

    def aclgraph_stats(self, action: str) -> dict[str, Any]:
        """Install, switch window, or collect and restore per-step ACLGraph hooks."""
        from vllm.compilation.counter import compilation_counter
        from vllm.config.compilation import CUDAGraphMode

        from vllm_ascend.compilation.acl_graph import _acl_graph_wrappers

        runner = self.model_runner
        mgr = runner.cudagraph_manager
        if action == "install":
            self._restore_hooks()
            pw_wrappers = [w for w in _acl_graph_wrappers if w.runtime_mode == CUDAGraphMode.PIECEWISE]
            num_pw_graphs = sum(
                1
                for wrapper in pw_wrappers
                for entry in wrapper.concrete_aclgraph_entries.values()
                if entry.aclgraph is not None
            )
            breakable_runner = getattr(mgr, "breakable_cg_runner", None) if mgr is not None else None
            num_breakable_graphs = (
                sum(1 for entry in breakable_runner.entries.values() if getattr(entry, "capture", None) is not None)
                if breakable_runner is not None
                else 0
            )
            orig_replay = torch.npu.NPUGraph.replay
            orig_execute_model = runner.execute_model
            orig_run_fullgraph = mgr.run_fullgraph if mgr is not None else None
            orig_run_pw_graph = mgr.run_pw_graph if mgr is not None else None
            orig_breakable_replay = breakable_runner._replay if breakable_runner is not None else None

            state: dict[str, Any] = {
                "cudagraph_mode": mgr.cudagraph_mode.name if mgr is not None else "NONE",
                "use_breakable_cg": bool(getattr(mgr, "use_breakable_cg", False)) if mgr is not None else False,
                "capture_triggers": int(compilation_counter.num_gpu_runner_capture_triggers),
                "npugraph_memory_bytes": int(getattr(self, "npugraph_memory_bytes", 0)),
                "num_full_graphs": len(mgr.graphs) if mgr is not None else 0,
                "num_pw_wrappers": len(pw_wrappers),
                "num_pw_graphs": num_pw_graphs,
                "num_breakable_graphs": num_breakable_graphs,
                "active_window": "short",
                "full_dispatches": 0,
                "pw_dispatches": 0,
                "breakable_replays": 0,
                "npu_replays": 0,
                "short": _new_window_state(),
                "long": _new_window_state(),
            }

            def observed_replay(graph_self, *args, **kwargs):
                state["npu_replays"] += 1
                return orig_replay(graph_self, *args, **kwargs)

            def observed_execute_model(*args, **kwargs):
                sched = args[0] if args else kwargs.get("scheduler_output")
                dummy_run = bool(kwargs.get("dummy_run", args[2] if len(args) > 2 else False))
                num_scheduled = getattr(sched, "num_scheduled_tokens", None) or {}
                per_req = [int(v) for v in num_scheduled.values()]
                total_tokens = int(getattr(sched, "total_num_scheduled_tokens", sum(per_req)))
                num_new_reqs = len(getattr(sched, "scheduled_new_reqs", ()) or ())
                window = state[state["active_window"]]

                full_before = state["full_dispatches"]
                pw_before = state["pw_dispatches"]
                br_before = state["breakable_replays"]
                npu_before = state["npu_replays"]

                result = orig_execute_model(*args, **kwargs)

                full_delta = state["full_dispatches"] - full_before
                pw_delta = state["pw_dispatches"] - pw_before
                br_delta = state["breakable_replays"] - br_before
                npu_delta = state["npu_replays"] - npu_before

                # Exclude empty scheduler finalization calls from active steps,
                # while recording any unexpected dispatch or replay on them.
                if not dummy_run and total_tokens == 0:
                    window["empty_exec_calls"] += 1
                    window["empty_exec_dispatches"] += full_delta + pw_delta
                    window["empty_exec_replays"] += npu_delta + br_delta
                else:
                    window["steps"].append(
                        {
                            "dummy": dummy_run,
                            "total_tokens": total_tokens,
                            "num_new_reqs": num_new_reqs,
                            "has_prefill": (not dummy_run) and ((num_new_reqs > 0) or any(tok > 1 for tok in per_req)),
                            "full_delta": full_delta,
                            "pw_delta": pw_delta,
                            "breakable_delta": br_delta,
                            "npu_replay_delta": npu_delta,
                        }
                    )
                return result

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(torch.npu.NPUGraph, "replay", observed_replay))
                stack.enter_context(patch.object(runner, "execute_model", observed_execute_model))
                if mgr is not None:

                    def observed_run_fullgraph(*args, **kwargs):
                        state["full_dispatches"] += 1
                        return orig_run_fullgraph(*args, **kwargs)

                    def observed_run_pw_graph(*args, **kwargs):
                        state["pw_dispatches"] += 1
                        return orig_run_pw_graph(*args, **kwargs)

                    stack.enter_context(patch.object(mgr, "run_fullgraph", observed_run_fullgraph))
                    stack.enter_context(patch.object(mgr, "run_pw_graph", observed_run_pw_graph))

                if breakable_runner is not None:

                    def observed_breakable_replay(entry, *args, **kwargs):
                        capture = getattr(entry, "capture", None)
                        assert capture is not None and capture.num_eager_breaks > 0, (
                            f"Expected multi-segment breakable capture, got {capture}"
                        )
                        state["breakable_replays"] += 1
                        return orig_breakable_replay(entry, *args, **kwargs)

                    stack.enter_context(patch.object(breakable_runner, "_replay", observed_breakable_replay))

                self._aclgraph_mode_hook_stack = stack.pop_all()
            self._aclgraph_mode_state = state
            return {"installed": True}

        if action == "end_short":
            self._aclgraph_mode_state["active_window"] = "long"
            return {"active_window": "long"}

        if action == "collect":
            self._restore_hooks()
            return dict(self._aclgraph_mode_state)

        raise ValueError(f"Unsupported aclgraph_stats action: {action!r}")


def _extract_outputs(outputs: list[Any], expected_prompts: list[str]) -> list[dict[str, Any]]:
    assert len(outputs) == len(expected_prompts), f"Expected {len(expected_prompts)} outputs, got {len(outputs)}"
    assert [out.prompt for out in outputs] == expected_prompts, "Output prompt order did not match input prompts"
    extracted: list[dict[str, Any]] = []
    for prompt_idx, out in enumerate(outputs):
        gen = out.outputs[0]
        token_ids = list(gen.token_ids)
        assert len(token_ids) == _SAMPLING_PARAMS.max_tokens, (
            f"Expected {_SAMPLING_PARAMS.max_tokens} tokens for prompt {prompt_idx}, got {len(token_ids)}"
        )
        assert gen.logprobs is not None and len(gen.logprobs) == _SAMPLING_PARAMS.max_tokens, (
            f"Missing logprobs for prompt {prompt_idx}"
        )
        step_logprobs: list[dict[int, float]] = []
        for step_idx, topk in enumerate(gen.logprobs):
            parsed = {int(token_id): float(lp.logprob) for token_id, lp in topk.items()}
            assert token_ids[step_idx] in parsed, (
                f"Chosen token {token_ids[step_idx]} missing from logprobs at prompt {prompt_idx}, step {step_idx}"
            )
            assert all(math.isfinite(val) for val in parsed.values()), (
                f"Non-finite logprob at prompt {prompt_idx}, step {step_idx}"
            )
            step_logprobs.append(parsed)
        extracted.append(
            {
                "text": gen.text,
                "token_ids": token_ids,
                "logprobs": step_logprobs,
            }
        )
    return extracted


def _check_prefill_token(
    baseline: dict[str, Any],
    comp_ids: list[int],
    comp_logprobs: list[dict[int, float]],
    prompt_idx: int,
    atol: float,
) -> None:
    """Token 0 comes from prefill; both models see identical input, so the
    chosen token must match and its logprob must stay within atol."""
    base_token_id = baseline["token_ids"][0]
    comp_token_id = comp_ids[0]
    assert base_token_id == comp_token_id, (
        f"Prefill token mismatch at prompt {prompt_idx}: baseline={base_token_id}, compiled={comp_token_id}"
    )
    base_logprob = baseline["logprobs"][0][base_token_id]
    comp_logprob = comp_logprobs[0][comp_token_id]
    assert abs(base_logprob - comp_logprob) <= atol, (
        f"Prefill logprob mismatch at prompt {prompt_idx}: "
        f"baseline={base_logprob:.4f}, compiled={comp_logprob:.4f}, "
        f"diff={abs(base_logprob - comp_logprob):.4f} > atol={atol}"
    )


def _assert_token_in_topk(
    token_id: int,
    token_lp: float,
    other_topk: dict[int, float],
    tol: float,
    context: str,
) -> None:
    assert token_id in other_topk, (
        f"{context}: token {token_id} (logprob={token_lp:.4f}) missing from top-{_SAMPLING_PARAMS.logprobs}"
    )
    diff = abs(token_lp - other_topk[token_id])
    assert diff <= tol, (
        f"{context}: token {token_id} logprob diff {diff:.4f} > {tol} "
        f"(chosen={token_lp:.4f}, peer={other_topk[token_id]:.4f})"
    )


def _check_decode_token(
    baseline: dict[str, Any],
    comp_ids: list[int],
    comp_logprobs: list[dict[int, float]],
    token_idx: int,
    prompt_idx: int,
    decode_atol: float,
) -> bool:
    """Compare one decode token while prefixes match; return True on near-tie divergence."""
    base_id = baseline["token_ids"][token_idx]
    comp_id = comp_ids[token_idx]
    base_topk = baseline["logprobs"][token_idx]
    comp_topk = comp_logprobs[token_idx]
    base_lp = base_topk[base_id]
    if base_id == comp_id:
        diff = abs(base_lp - comp_topk[comp_id])
        assert diff <= decode_atol, (
            f"Decode logprob mismatch at prompt {prompt_idx}, token {token_idx}: "
            f"baseline={base_lp:.4f}, compiled={comp_topk[comp_id]:.4f}, diff={diff:.4f} > {decode_atol}"
        )
        return False

    comp_lp = comp_topk[comp_id]
    loc = f"prompt {prompt_idx}, token {token_idx} (baseline={base_id}, compiled={comp_id})"
    # Under unpenalized temperature=0 sampling, both runs must have selected a
    # maximum-logprob token before a disagreement can be treated as a near tie.
    base_max_lp = max(base_topk.values())
    comp_max_lp = max(comp_topk.values())
    assert base_lp == base_max_lp, f"Non-greedy baseline token at {loc}: chosen={base_lp:.4f} < max={base_max_lp:.4f}"
    assert comp_lp == comp_max_lp, f"Non-greedy compiled token at {loc}: chosen={comp_lp:.4f} < max={comp_max_lp:.4f}"
    _assert_token_in_topk(
        base_id, base_lp, comp_topk, decode_atol, f"First decode mismatch at {loc} [base in compiled]"
    )
    _assert_token_in_topk(
        comp_id, comp_lp, base_topk, decode_atol, f"First decode mismatch at {loc} [compiled in base]"
    )
    return True


def check_accuracy(
    baselines: list[dict[str, Any]],
    compiled: list[dict[str, Any]],
    atol: float = ATOL,
    decode_atol: float | None = None,
) -> None:
    if decode_atol is None:
        decode_atol = 2 * atol
    assert len(baselines) == len(compiled) > 0, (
        f"Mismatched output counts: baseline={len(baselines)}, compiled={len(compiled)}"
    )
    for prompt_idx, (baseline, comp_out) in enumerate(zip(baselines, compiled)):
        comp_ids = comp_out["token_ids"]
        comp_logprobs = comp_out["logprobs"]
        assert comp_logprobs is not None, f"logprobs not returned for prompt {prompt_idx}"
        assert len(baseline["token_ids"]) == len(comp_ids) == _SAMPLING_PARAMS.max_tokens, (
            f"Expected {_SAMPLING_PARAMS.max_tokens} tokens for prompt {prompt_idx}, "
            f"got baseline={len(baseline['token_ids'])}, compiled={len(comp_ids)}"
        )
        _check_prefill_token(baseline, comp_ids, comp_logprobs, prompt_idx, atol)
        for token_idx in range(1, _SAMPLING_PARAMS.max_tokens):
            if _check_decode_token(baseline, comp_ids, comp_logprobs, token_idx, prompt_idx, decode_atol):
                # Once tokens diverge on a verified near-tie, later steps condition
                # on different prefixes so token-by-token logprobs are incomparable.
                break


_EAGER_ZERO_KEYS = (
    "capture_triggers",
    "num_full_graphs",
    "num_pw_graphs",
    "num_breakable_graphs",
    "full_dispatches",
    "pw_dispatches",
    "breakable_replays",
    "npu_replays",
)


def _assert_step_dispatch(
    case_name: str,
    window_name: str,
    step_idx: int,
    worker_idx: int,
    stats: dict[str, Any],
    step: dict[str, Any],
    *,
    expected_mode: str,
    expected_breakable: bool,
    any_prefill: bool,
    any_oversized: bool,
) -> None:
    """Assert one worker's graph dispatch and replay counts for a coordinated lockstep."""
    loc = f"{case_name} {window_name} step {step_idx} worker {worker_idx}"
    got = (step["full_delta"], step["pw_delta"], step["breakable_delta"], step["npu_replay_delta"])

    if any_oversized:
        assert got == (0, 0, 0, 0), f"{loc}: expected eager for oversized batch, got {step}"
    elif not any_prefill or expected_mode == "FULL":
        assert got == (1, 0, 0, 1), f"{loc}: expected FULL replay (any_prefill={any_prefill}), got {step}"
    elif expected_breakable:
        assert step["full_delta"] == 0 and step["pw_delta"] == 1 and step["breakable_delta"] == 1, (
            f"{loc}: expected BreakableACLGraphWrapper._replay on coordinated prefill, got {step}"
        )
    else:
        num_pw_wrappers = stats["num_pw_wrappers"]
        assert got == (0, 1, 0, num_pw_wrappers), (
            f"{loc}: expected compiled PIECEWISE replay ({num_pw_wrappers} segments), got {step}"
        )


def _check_window_locksteps(
    case: dict[str, Any],
    worker_stats: list[dict[str, Any]],
    window_name: str,
) -> tuple[list[int], list[int], int]:
    """Correlate forward traces across all workers before filtering dummy steps."""
    case_name = case["name"]
    dp_size = case["data_parallel_size"]
    tp_size = case["tensor_parallel_size"]
    expected_mode = case["expected_cudagraph_mode"]
    expected_breakable = case["expected_breakable"]
    max_capture_size = int(case["compilation_config"]["max_cudagraph_capture_size"])

    step_lists = [stats[window_name]["steps"] for stats in worker_stats]
    n_steps = len(step_lists[0])
    assert n_steps > 0 and all(len(sl) == n_steps for sl in step_lists), (
        f"{case_name} ({window_name}): misaligned forward counts across workers: {[len(sl) for sl in step_lists]}"
    )

    active_prefill_counts: list[int] = []
    active_decode_full_counts: list[int] = [0] * len(worker_stats)
    oversized_forwards = 0

    for worker_idx, steps in enumerate(step_lists):
        dp_rank = worker_idx // tp_size
        expected_local_prompts = len(_slice_prompts(case["prompts"][window_name], dp_rank, dp_size))
        active_steps = [s for s in steps if not s["dummy"]]
        active_prefills = [s for s in active_steps if s["has_prefill"]]
        assert len(active_prefills) >= 1, (
            f"{case_name} {window_name} worker {worker_idx}: no active prefill steps ({steps})"
        )
        assert sum(s["num_new_reqs"] for s in active_steps) == expected_local_prompts, (
            f"{case_name} {window_name} worker {worker_idx}: expected {expected_local_prompts} admitted prompts, "
            f"got {sum(s['num_new_reqs'] for s in active_steps)}"
        )
        assert len(active_steps) >= _SAMPLING_PARAMS.max_tokens, (
            f"{case_name} {window_name} worker {worker_idx}: expected >= {_SAMPLING_PARAMS.max_tokens} active steps, "
            f"got {len(active_steps)}"
        )
        active_prefill_counts.append(len(active_prefills))

    for step_idx in range(n_steps):
        lockstep = [sl[step_idx] for sl in step_lists]
        any_prefill = any(s["has_prefill"] for s in lockstep)
        any_oversized = any((not s["dummy"]) and s["total_tokens"] > max_capture_size for s in lockstep)
        if any_oversized:
            oversized_forwards += 1
        if window_name == "short":
            assert not any_oversized, (
                f"{case_name} short step {step_idx}: exceeded max_cudagraph_capture_size={max_capture_size} "
                f"({lockstep})"
            )

        for worker_idx, (stats, step) in enumerate(zip(worker_stats, lockstep)):
            _assert_step_dispatch(
                case_name,
                window_name,
                step_idx,
                worker_idx,
                stats,
                step,
                expected_mode=expected_mode,
                expected_breakable=expected_breakable,
                any_prefill=any_prefill,
                any_oversized=any_oversized,
            )
            if not step["dummy"] and not step["has_prefill"] and step["full_delta"] == 1:
                active_decode_full_counts[worker_idx] += 1

    for worker_idx, decode_full in enumerate(active_decode_full_counts):
        assert decode_full >= 1, f"{case_name} {window_name} worker {worker_idx}: expected >= 1 active FULL decode step"

    return active_prefill_counts, active_decode_full_counts, oversized_forwards


def check_graph_stats(case: dict[str, Any], worker_stats: list[dict[str, Any]]) -> None:
    """Validate ACLGraph mode, capture counts, memory budget, and correlated lockstep replays."""
    dp_size = case["data_parallel_size"]
    tp_size = case["tensor_parallel_size"]
    expected_workers = dp_size * tp_size
    assert len(worker_stats) == expected_workers, (
        f"{case['name']}: expected stats from {expected_workers} workers, got {len(worker_stats)}"
    )

    for worker_idx, stats in enumerate(worker_stats):
        for window_name in ("short", "long"):
            window = stats[window_name]
            assert window["empty_exec_dispatches"] == 0 and window["empty_exec_replays"] == 0, (
                f"{case['name']} worker {worker_idx} ({window_name}): graph work on empty finalize call: {window}"
            )

    if case.get("enforce_eager", False):
        for worker_idx, stats in enumerate(worker_stats):
            dp_rank = worker_idx // tp_size
            expected_local_short = len(_slice_prompts(case["prompts"]["short"], dp_rank, dp_size))
            assert stats["cudagraph_mode"] == "NONE", f"{case['name']} worker {worker_idx}: {stats}"
            for key in _EAGER_ZERO_KEYS:
                assert stats[key] == 0, f"{case['name']} worker {worker_idx}: expected {key}=0, got {stats}"
            active_short = [s for s in stats["short"]["steps"] if not s["dummy"]]
            assert len(active_short) >= _SAMPLING_PARAMS.max_tokens, (
                f"{case['name']} worker {worker_idx}: eager short run executed too few active steps ({active_short})"
            )
            assert sum(s["num_new_reqs"] for s in active_short) == expected_local_short, (
                f"{case['name']} worker {worker_idx}: eager short run saw unexpected prompt count ({active_short})"
            )
        return

    expected_mode = case["expected_cudagraph_mode"]
    expected_breakable = case["expected_breakable"]
    max_capture_mem_gib = case["baseline_capture_mem"] * case["capture_mem_tolerance"]
    max_mem_expected = max_capture_mem_gib * (1024**3)

    for worker_idx, stats in enumerate(worker_stats):
        assert stats["cudagraph_mode"] == expected_mode, (
            f"{case['name']} worker {worker_idx}: expected mode {expected_mode}, got {stats['cudagraph_mode']}"
        )
        assert stats["use_breakable_cg"] is expected_breakable, (
            f"{case['name']} worker {worker_idx}: expected use_breakable_cg={expected_breakable}, "
            f"got {stats['use_breakable_cg']}"
        )
        assert stats["capture_triggers"] >= 1 and stats["num_full_graphs"] > 0, (
            f"{case['name']} worker {worker_idx}: missing graph capture ({stats})"
        )
        if expected_breakable:
            assert stats["num_breakable_graphs"] > 0 and stats["num_pw_graphs"] == 0, (
                f"{case['name']} worker {worker_idx}: unexpected breakable graph counts ({stats})"
            )
        elif expected_mode == "FULL_AND_PIECEWISE":
            assert stats["num_pw_wrappers"] > 0 and stats["num_pw_graphs"] > 0, (
                f"{case['name']} worker {worker_idx}: no PIECEWISE graphs captured ({stats})"
            )
            assert stats["num_breakable_graphs"] == 0 and stats["breakable_replays"] == 0, (
                f"{case['name']} worker {worker_idx}: unexpected breakable graphs/replays ({stats})"
            )
        else:
            assert (
                stats["num_pw_graphs"] == 0
                and stats["num_breakable_graphs"] == 0
                and stats["pw_dispatches"] == 0
                and stats["breakable_replays"] == 0
            ), f"{case['name']} worker {worker_idx}: unexpected PW/breakable state in FULL mode ({stats})"

    short_prefills, short_decode_fulls, _ = _check_window_locksteps(case, worker_stats, "short")
    _, long_decode_fulls, long_oversized_forwards = _check_window_locksteps(case, worker_stats, "long")
    assert long_oversized_forwards > 0, (
        f"{case['name']}: expected >= 1 oversized forward exceeding "
        f"max_cudagraph_capture_size={case['compilation_config']['max_cudagraph_capture_size']} in long window"
    )

    for worker_idx, stats in enumerate(worker_stats):
        dp_rank = worker_idx // tp_size
        mem_bytes = stats["npugraph_memory_bytes"]
        assert 0 < mem_bytes < max_mem_expected, (
            f"{case['name']} worker {worker_idx}: capture memory out of budget. "
            f"Used: {mem_bytes / (1024**3):.2f} GiB, Expected: (0, {max_capture_mem_gib:.2f}) GiB"
        )

        print(
            f"[{case['name']}] dp={dp_rank} worker={worker_idx}: "
            f"mem={mem_bytes / (1024**3):.3f}GiB, "
            f"short_prefills={short_prefills[worker_idx]}, "
            f"short_decode_full={short_decode_fulls[worker_idx]}, long_decode_full={long_decode_fulls[worker_idx]}, "
            f"long_oversized_forwards={long_oversized_forwards}, "
            f"totals(full={stats['full_dispatches']}, pw={stats['pw_dispatches']}, "
            f"breakable={stats['breakable_replays']}, npu_replays={stats['npu_replays']})",
            flush=True,
        )


def _slice_prompts(prompts: list[str], rank: int, world_size: int) -> list[str]:
    chunk_size = len(prompts) // world_size
    start_idx = rank * chunk_size
    end_idx = start_idx + chunk_size if rank < world_size - 1 else len(prompts)
    return prompts[start_idx:end_idx]


def _write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, path)


def _restore_logprob_keys(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # JSON serializes dict keys as strings; restore int token IDs for accuracy checks.
    for out in outputs:
        out["logprobs"] = [{int(k): v for k, v in step.items()} for step in out["logprobs"]]
    return outputs


def _run_worker_process(
    rank: int,
    local_rank: int,
    world_size: int,
    cur_case: dict[str, Any],
    master_ip: str,
    master_port: int,
    result_path: str,
) -> None:
    """Spawned DP-rank entry point that runs inference and writes outputs/stats to JSON."""
    os.environ.update(
        {
            "VLLM_DP_RANK": str(rank),
            "VLLM_DP_RANK_LOCAL": str(local_rank),
            "VLLM_DP_SIZE": str(world_size),
            "VLLM_DP_MASTER_IP": master_ip,
            "VLLM_DP_MASTER_PORT": str(master_port),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "HCCL_DETERMINISTIC": "strict",
        }
    )
    os.environ.pop("VLLM_USE_BREAKABLE_CUDAGRAPH", None)
    for key, value in cur_case.get("env_vars", {}).items():
        os.environ[key] = str(value)

    llm = None
    stats_installed = False
    succeeded = False
    try:
        local_short_prompts = _slice_prompts(cur_case["prompts"]["short"], rank, world_size)
        local_long_prompts = _slice_prompts(cur_case["prompts"]["long"], rank, world_size)

        llm_kwargs: dict[str, Any] = {
            "model": cur_case["model"],
            "max_model_len": 1024,
            "quantization": cur_case["quantization"],
            "tensor_parallel_size": cur_case["tensor_parallel_size"],
            "enable_expert_parallel": cur_case["enable_expert_parallel"],
            "all2all_backend": cur_case.get("all2all_backend", "allgather_reducescatter"),
            "trust_remote_code": True,
            "worker_extension_cls": _WORKER_EXTENSION_CLS,
        }
        if "max_num_seqs" in cur_case:
            llm_kwargs["max_num_seqs"] = cur_case["max_num_seqs"]
        if cur_case.get("enforce_eager", False):
            llm_kwargs["enforce_eager"] = True
        else:
            llm_kwargs["compilation_config"] = cur_case["compilation_config"]
        if "additional_config" in cur_case:
            llm_kwargs["additional_config"] = cur_case["additional_config"]

        llm = LLM(**llm_kwargs)
        llm.collective_rpc("aclgraph_stats", args=("install",))
        stats_installed = True

        compiled_outputs_short = llm.generate(local_short_prompts, _SAMPLING_PARAMS)
        llm.collective_rpc("aclgraph_stats", args=("end_short",))
        compiled_outputs_long = llm.generate(local_long_prompts, _SAMPLING_PARAMS)
        worker_stats = llm.collective_rpc("aclgraph_stats", args=("collect",))
        stats_installed = False

        _write_json_atomic(
            result_path,
            {
                "rank": rank,
                "worker_stats": worker_stats,
                "short": _extract_outputs(compiled_outputs_short, local_short_prompts),
                "long": _extract_outputs(compiled_outputs_long, local_long_prompts),
            },
        )
        succeeded = True
    finally:
        if llm is not None and stats_installed:
            with contextlib.suppress(Exception):
                llm.collective_rpc("aclgraph_stats", args=("collect",))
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
            _exit()


def _exit() -> None:
    from vllm_ascend.ascend_config import clear_ascend_config

    clear_ascend_config()
    cleanup_dist_env_and_memory()
    gc.collect()


def _run_spawned_workers(
    target: Any,
    args_per_rank: list[tuple[Any, ...]],
    timeout: float = 600.0,
    label: str = "case",
) -> list[dict[str, Any]]:
    """Run spawned workers that each write a JSON result file, with fail-fast and cleanup."""
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix=f"{label}_") as tmp_dir:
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
                    raise RuntimeError(f"{label}: worker(s) failed with exit codes {failed}")
                if all(p.exitcode == 0 for p in workers):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    alive = [p.pid for p in workers if p.is_alive()]
                    raise TimeoutError(f"{label}: timed out after {timeout:.1f}s waiting for workers (alive: {alive})")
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
                raise RuntimeError(f"{label}: worker rank {rank} exited 0 without writing result file")
            with open(result_path, encoding="utf-8") as f:
                results.append(json.load(f))
        return sorted(results, key=lambda item: item["rank"])


def _run_case(cur_case: dict[str, Any]) -> dict[str, Any]:
    """Launch spawned DP workers for a case, reassemble outputs, and check graph stats."""
    dp_size = cur_case["data_parallel_size"]
    port = get_open_port()
    args_per_rank = [(rank, rank, dp_size, cur_case, "127.0.0.1", port) for rank in range(dp_size)]
    all_dp_results = _run_spawned_workers(_run_worker_process, args_per_rank, label=cur_case["name"])

    short_outputs: list[dict[str, Any]] = []
    long_outputs: list[dict[str, Any]] = []
    worker_stats: list[dict[str, Any]] = []

    for res in all_dp_results:
        worker_stats.extend(res["worker_stats"])
        short_outputs.extend(_restore_logprob_keys(res["short"]))
        long_outputs.extend(_restore_logprob_keys(res["long"]))

    assert len(short_outputs) == len(cur_case["prompts"]["short"]), f"{cur_case['name']}: incomplete short outputs"
    assert len(long_outputs) == len(cur_case["prompts"]["long"]), f"{cur_case['name']}: incomplete long outputs"

    check_graph_stats(cur_case, worker_stats)
    return {
        "short": short_outputs,
        "long": long_outputs,
        "worker_stats": worker_stats,
    }


@wait_until_npu_memory_free(0.7)
def test_qwen_aclgraph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("HCCL_DETERMINISTIC", "strict")

    baseline = _run_case(CASE_QWEN_EAGER)
    compiled = _run_case(CASE_QWEN_ACLGRAPH)

    check_accuracy(baseline["short"], compiled["short"])
    check_accuracy(baseline["long"], compiled["long"])


@wait_until_npu_memory_free(0.7)
def test_deepseek_aclgraph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("HCCL_DETERMINISTIC", "strict")

    # Share one eager baseline across both DeepSeek graph modes to avoid
    # redundant 4-card startup while keeping each graph check same-device.
    baseline = _run_case(CASE_DS_EAGER)

    for cur_case in (CASE_DS_ACLGRAPH, CASE_DS_BREAKABLE_ACLGRAPH):
        compiled = _run_case(cur_case)
        check_accuracy(baseline["short"], compiled["short"])
        check_accuracy(baseline["long"], compiled["long"])
