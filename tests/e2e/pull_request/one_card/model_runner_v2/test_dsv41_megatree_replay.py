# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare DSV4.1 A5 DSpark MegaTree in eager execution and FULL decode replay."""

from __future__ import annotations

import os
from typing import Any

import pytest

_DEPTH = 7
_BUDGET = 15
_TOPK = 8
_WIDTH = _BUDGET + 1
_TARGET = os.environ.get("DSV41_TARGET_MODEL", "")
_DRAFT = os.environ.get("DSV41_DRAFT_MODEL", "")


class DSV41TreeReplayWorker:
    """Observe DSV4.1 A5 tree commits and graph counters before proposal overwrite."""

    model_runner: Any

    def install_tree_probe(self) -> None:
        import torch
        from vllm.config import CUDAGraphMode

        from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDSparkTreeSpeculator

        speculator = getattr(self.model_runner, "speculator", None)
        assert isinstance(speculator, AscendDSparkTreeSpeculator), (
            "DSV4.1 replay requires AscendDSparkTreeSpeculator"
        )
        assert speculator.tree_shape.depth == _DEPTH
        assert speculator.tree_shape.budget == _BUDGET
        assert speculator.tree_shape.topk == _TOPK

        self._torch = torch
        self._full_mode = CUDAGraphMode.FULL
        self._snapshots: list[dict[str, torch.Tensor]] = []
        self._full_replays = 0
        self._commit_calls = 0
        self._post_fallbacks = 0
        self._query_fallbacks = 0
        self._warmup_captures: int | None = None
        self._post_warmup_captures = 0
        self._decode_loop_d2h_syncs = 0

        verify_state = getattr(speculator, "verify_state", None)
        assert verify_state is not None, "Expected A5TreeVerifyState bound on speculator"
        orig_commit = verify_state.commit_step

        def observe_commit(batch, num_sampled):
            acceptance = getattr(batch, "tree_acceptance", None)
            layout = getattr(batch, "tree_layout", None)
            is_full = getattr(batch, "tree_graph", None) is not None
            if acceptance is not None and layout is not None:
                self._commit_calls += 1
                if is_full:
                    self._full_replays += 1
                # Clone on device only; defer CPU transfer until read_tree_replays().
                self._snapshots.append(
                    {
                        "parents": layout.parents[0].clone(),
                        "counts": layout.num_nodes[0].clone(),
                        "endpoint_node": acceptance.endpoint_node[0].clone(),
                        "num_accepted": acceptance.num_accepted[0].clone(),
                        "num_sampled": acceptance.num_sampled[0].clone(),
                    }
                )
            return orig_commit(batch, num_sampled)

        verify_state.commit_step = observe_commit
        self._speculator = speculator

    def mark_warmup_complete(self) -> None:
        stats = getattr(getattr(self._speculator, "graph_stats", None), "snapshot", None)
        if callable(stats):
            total = sum(phase.get("captures", 0) for phase in stats().values())
        else:
            total = 0
        self._warmup_captures = total
        self._snapshots.clear()
        self._full_replays = 0
        self._commit_calls = 0

    def read_tree_replays(self) -> dict[str, Any]:
        """Transfer deferred snapshots to CPU outside the decode loop."""
        torch = self._torch
        snapshots = self._snapshots
        full_replays = self._full_replays
        self._snapshots = []
        self._full_replays = 0
        stats_fn = getattr(getattr(self._speculator, "graph_stats", None), "snapshot", None)
        snapshot = stats_fn() if callable(stats_fn) else {}
        total_captures = sum(phase.get("captures", 0) for phase in snapshot.values())
        if self._warmup_captures is not None:
            self._post_warmup_captures = max(0, total_captures - self._warmup_captures)
        post_fallbacks = sum(phase.get("fallbacks", 0) for name, phase in snapshot.items() if "post" in name)
        query_fallbacks = sum(phase.get("fallbacks", 0) for name, phase in snapshot.items() if "query" in name)

        if len(snapshots) >= 2:
            parents = torch.stack([s["parents"] for s in snapshots]).cpu()
            parents_changed = bool(not torch.equal(parents[1:], parents[:-1]))
            endpoints = [int(x) for x in torch.stack([s["endpoint_node"] for s in snapshots]).cpu().tolist()]
            accepted = [int(x) for x in torch.stack([s["num_accepted"] for s in snapshots]).cpu().tolist()]
            sampled = [int(x) for x in torch.stack([s["num_sampled"] for s in snapshots]).cpu().tolist()]
            counts = [int(x) for x in torch.stack([s["counts"] for s in snapshots]).cpu().tolist()]
        else:
            parents_changed = False
            endpoints = []
            accepted = []
            sampled = []
            counts = []

        return {
            "replays": full_replays,
            "snapshot_count": len(snapshots),
            "commit_calls": self._commit_calls,
            "parents_changed": parents_changed,
            "post_warmup_captures": self._post_warmup_captures,
            "post_fallbacks": post_fallbacks + self._post_fallbacks,
            "query_fallbacks": query_fallbacks + self._query_fallbacks,
            "decode_loop_d2h_syncs": self._decode_loop_d2h_syncs,
            "endpoints": endpoints,
            "accepted": accepted,
            "sampled": sampled,
            "counts": counts,
        }


def _check_serial_oracle_invariants(report: dict[str, Any]) -> None:
    """Validate every accepted-path snapshot against serial tree invariants."""
    for idx, (acc, samp, endpoint, count) in enumerate(
        zip(report["accepted"], report["sampled"], report["endpoints"], report["counts"])
    ):
        assert 0 <= acc <= _DEPTH, f"step {idx}: accepted {acc} out of [0, {_DEPTH}]"
        assert samp == acc + 1, f"step {idx}: expected num_sampled={acc + 1}, got {samp}"
        assert 0 <= endpoint <= count <= _BUDGET, f"step {idx}: invalid endpoint={endpoint}, count={count}"


def _run_dsv41_outputs(*, tree_enabled: bool, eager: bool) -> tuple[list[list[int]], list[dict[str, Any]]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from tests.e2e.conftest import VllmRunner

    speculative_config: dict[str, Any] = {
        "method": "dspark",
        "num_speculative_tokens": _DEPTH,
        "enforce_eager": eager,
    }
    if _DRAFT:
        speculative_config["model"] = _DRAFT

    additional_config: dict[str, Any] = {
        "tree_spec_decode": {
            "enabled": tree_enabled,
            "budget": _BUDGET,
            "topk": _TOPK,
        }
    }

    kwargs: dict[str, Any] = {
        "dtype": "bfloat16",
        "block_size": 128,
        "max_model_len": 512,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 512,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "enforce_eager": eager,
        "speculative_config": speculative_config,
        "additional_config": additional_config,
        "compilation_config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [_DEPTH + 1, _WIDTH],
        },
    }
    if tree_enabled:
        kwargs["worker_extension_cls"] = f"{__name__}.DSV41TreeReplayWorker"

    with VllmRunner(_TARGET, **kwargs) as runner:
        model = runner.model
        if tree_enabled:
            model.collective_rpc("install_tree_probe")
            model.collective_rpc("mark_warmup_complete")
        tokenizer = model.get_tokenizer()
        tokens = tokenizer.encode(
            "Continue the sequence: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, " * 3,
            add_special_tokens=False,
        )
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=48)
        outputs: list[list[int]] = []
        reports: list[dict[str, Any]] = []
        for length in (2, _BUDGET + 2):
            prompt = TokensPrompt(prompt_token_ids=tokens[:length])
            assert len(prompt["prompt_token_ids"]) == length
            result = model.generate([prompt], params, use_tqdm=False)[0]
            assert len(result.outputs[0].token_ids) == params.max_tokens
            outputs.append(list(result.outputs[0].token_ids))
            if tree_enabled:
                [report] = model.collective_rpc("read_tree_replays")
                reports.append(report)
                _check_serial_oracle_invariants(report)
                assert report["post_warmup_captures"] == 0, report
                assert report["post_fallbacks"] == 0 and report["query_fallbacks"] == 0, report
                assert report["decode_loop_d2h_syncs"] == 0, report
                if eager:
                    assert report["replays"] == 0, (length, report)
                else:
                    assert report["replays"] >= 2 and report["parents_changed"], (length, report)
        return outputs, reports


@pytest.mark.e2e_coverage(
    arch="deepseek_v41",
    feature="spec_decode,aclgraph",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager,full_decode_only",
)
def test_dsv41_megatree_replay_matches_eager_and_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("A5 NPU hardware is required for DSV4.1 MegaTree replay test")
    if not _TARGET:
        pytest.skip("Set DSV41_TARGET_MODEL (and optionally DSV41_DRAFT_MODEL) to a validated single-card fixture")

    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    baseline, _ = _run_dsv41_outputs(tree_enabled=False, eager=True)
    eager, eager_reports = _run_dsv41_outputs(tree_enabled=True, eager=True)
    replay, replay_reports = _run_dsv41_outputs(tree_enabled=True, eager=False)

    assert eager == baseline, "Tree eager output must match native DSpark baseline token-for-token"
    assert replay == eager, "FULL_DECODE_ONLY replay output must match tree eager token-for-token"
    assert all(r["post_warmup_captures"] == 0 for r in replay_reports)
    assert all(r["post_fallbacks"] == 0 and r["query_fallbacks"] == 0 for r in replay_reports)
    assert all(r["replays"] >= 2 and r["parents_changed"] for r in replay_reports)
    assert len(eager_reports) == len(replay_reports) == 2
