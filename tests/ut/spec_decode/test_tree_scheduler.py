# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for DSV4.1 A5 tree scheduler B/K separation and metrics."""

from __future__ import annotations

import ast
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
TREE_CONFIG_PATH = ROOT / "tree_config.py"
TREE_SCHEDULER_PATH = ROOT / "core/tree_scheduler.py"

TreeSpecDecodeConfig = runpy.run_path(str(TREE_CONFIG_PATH))["TreeSpecDecodeConfig"]


def _load_tree_scheduler_module(monkeypatch: pytest.MonkeyPatch, scheduler_cls: type, async_scheduler_cls: type):
    """Load core/tree_scheduler.py with lightweight CPU scheduler stubs."""
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.sched.scheduler",
        NS(Scheduler=scheduler_cls, SpecDecodingStats=_FakeStats),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.core.sched.async_scheduler",
        NS(AsyncScheduler=async_scheduler_cls),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.tree_config",
        NS(TreeSpecDecodeConfig=TreeSpecDecodeConfig),
    )
    return runpy.run_path(str(TREE_SCHEDULER_PATH))


class _FakeStats:
    def __init__(self, num_spec_tokens: int):
        self.num_spec_tokens = num_spec_tokens
        self.num_draft_tokens = 0
        self.num_accepted_tokens = 0
        self.num_verified_tokens = 0
        self.num_accepted_tokens_per_pos = [0] * num_spec_tokens

    @classmethod
    def new(cls, num_spec_tokens: int) -> "_FakeStats":
        return cls(num_spec_tokens)


class _FakeRequestMetrics:
    def __init__(self, num_spec_tokens: int):
        self.num_spec_tokens = num_spec_tokens

    @classmethod
    def new(cls, num_spec_tokens: int) -> "_FakeRequestMetrics":
        return cls(num_spec_tokens)


def _make_base_schedulers(config: NS):
    """Build minimal sync/async Scheduler stubs matching pinned V2 core semantics."""

    class FakeScheduler:
        def __init__(self, *args, **kwargs):
            self.vllm_config = config
            self.num_spec_tokens = config.speculative_config.num_speculative_tokens
            self.num_lookahead_tokens = getattr(config.scheduler_config, "num_lookahead_tokens", 0)
            self._decode_step_tokens = 1 + self.num_spec_tokens + self.num_lookahead_tokens
            self.collect_stats = True
            self.requests: dict[str, NS] = {}
            self.last_placeholder_len: int | None = None
            self.last_stats_depth: int | None = None

        def schedule(self, throttle_prefills: bool = False):
            # Core initializes num_spec_tokens_to_schedule from self.num_spec_tokens (B).
            out = NS(
                num_spec_tokens_to_schedule=self.num_spec_tokens,
                skip_drafts=getattr(self, "_skip_drafts", False),
                scheduled_spec_decode_tokens={},
            )
            self._update_after_schedule(out)
            return out

        def _update_after_schedule(self, scheduler_output):
            pass

        def add_request(self, request):
            self.requests[request.request_id] = request

        def make_spec_decoding_stats(
            self,
            spec_decoding_stats,
            num_draft_tokens: int,
            num_accepted_tokens: int,
            num_verified_tokens: int,
        ):
            if spec_decoding_stats is None:
                spec_decoding_stats = _FakeStats.new(self.num_spec_tokens)
            self.last_stats_depth = spec_decoding_stats.num_spec_tokens
            assert num_draft_tokens <= spec_decoding_stats.num_spec_tokens
            assert num_verified_tokens <= spec_decoding_stats.num_spec_tokens
            spec_decoding_stats.num_draft_tokens += num_draft_tokens
            spec_decoding_stats.num_accepted_tokens += num_accepted_tokens
            spec_decoding_stats.num_verified_tokens += num_verified_tokens
            return spec_decoding_stats

    class FakeAsyncScheduler(FakeScheduler):
        def _update_after_schedule(self, scheduler_output):
            super()._update_after_schedule(scheduler_output)
            # Matches vllm/v1/core/sched/async_scheduler.py:22.
            placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
            self.last_placeholder_len = len(placeholders)
            for req in self.requests.values():
                req.spec_token_ids = placeholders

    return FakeScheduler, FakeAsyncScheduler


def _b15_k8_config(additional_key: str = "tree_spec_decode", lookahead: int = 0) -> NS:
    return NS(
        additional_config={additional_key: {"enabled": True, "budget": 15, "topk": 8}},
        speculative_config=NS(method="dspark", num_speculative_tokens=7),
        scheduler_config=NS(num_lookahead_tokens=lookahead),
    )


def test_tree_scheduler_source_declares_schedule_boundary():
    """Verify _TreeBudget defines the K worker-depth schedule boundary."""
    tree = ast.parse(TREE_SCHEDULER_PATH.read_text(encoding="utf-8"))
    budget_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_TreeBudget"
    )
    methods = {node.name for node in budget_cls.body if isinstance(node, ast.FunctionDef)}
    assert "schedule" in methods, "_TreeBudget must override schedule() to publish tree_depth (K)"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("lookahead", [0, 2])
def test_bk_separation_and_admission_width(monkeypatch: pytest.MonkeyPatch, is_async: bool, lookahead: int):
    cfg = _b15_k8_config(lookahead=lookahead)
    sync_cls, async_cls = _make_base_schedulers(cfg)
    mod = _load_tree_scheduler_module(monkeypatch, sync_cls, async_cls)
    cls = mod["TreeAsyncScheduler"] if is_async else mod["TreeScheduler"]

    sched = cls()
    assert sched.num_spec_tokens == 15
    assert sched.tree_depth == 7
    assert sched._decode_step_tokens == 1 + 15 + lookahead

    req = NS(request_id="req-0", spec_token_ids=[], spec_decode_metrics=_FakeRequestMetrics(15))
    sched.add_request(req)

    output = sched.schedule()
    # Worker receives draft depth K=7, never budget B=15.
    assert output.num_spec_tokens_to_schedule == 7
    if is_async:
        # AsyncScheduler placeholders were allocated with B=15 before override.
        assert sched.last_placeholder_len == 15
        assert req.spec_token_ids == [-1] * 15


def test_skipped_proposals_keep_depth_contract(monkeypatch: pytest.MonkeyPatch):
    cfg = _b15_k8_config()
    sync_cls, async_cls = _make_base_schedulers(cfg)
    mod = _load_tree_scheduler_module(monkeypatch, sync_cls, async_cls)
    sched = mod["TreeAsyncScheduler"]()
    sched._skip_drafts = True
    output = sched.schedule()
    assert output.skip_drafts is True
    assert output.num_spec_tokens_to_schedule == 7
    assert sched.num_spec_tokens == 15


def test_tree_scheduler_stats_depth_histogram_and_scalar_totals(monkeypatch: pytest.MonkeyPatch):
    cfg = _b15_k8_config()
    sync_cls, async_cls = _make_base_schedulers(cfg)
    mod = _load_tree_scheduler_module(monkeypatch, sync_cls, async_cls)
    sched = mod["TreeScheduler"]()

    req = NS(request_id="req-1", spec_decode_metrics=_FakeRequestMetrics(15))
    sched.add_request(req)
    assert req.spec_decode_metrics.num_spec_tokens == 7

    stats = sched.make_spec_decoding_stats(
        None,
        num_draft_tokens=15,
        num_accepted_tokens=4,
        num_verified_tokens=16,
    )
    assert stats is not None
    assert stats.num_spec_tokens == 7
    assert len(stats.num_accepted_tokens_per_pos) == 7
    assert stats.num_draft_tokens == 15
    assert stats.num_accepted_tokens == 4
    assert stats.num_verified_tokens == 16
    assert sched.last_stats_depth == 7


def test_tree_scheduler_config_uses_tree_spec_decode_key():
    cfg = _b15_k8_config()
    parsed = TreeSpecDecodeConfig.parse(cfg.additional_config["tree_spec_decode"])
    parsed.validate_backend(cfg.speculative_config)
    assert (parsed.enabled, parsed.budget, parsed.topk) == (True, 15, 8)
    with pytest.raises(ValueError):
        TreeSpecDecodeConfig.parse({"enabled": True, "budget": 64, "topk": 8})
