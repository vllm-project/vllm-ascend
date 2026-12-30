# mypy: ignore-errors
"""``logits_finite`` under batch-sharded sampling, with TP ranks simulated in one process."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu import model_runner as gpu_model_runner
from vllm.v1.worker.gpu.sample.batch_shard import shard_owners

from vllm_ascend.observability.runtime_guard import batch_sharded
from vllm_ascend.observability.runtime_guard.detector.logits_finite import LogitsFiniteDetector
from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager
from vllm_ascend.observability.runtime_guard.hooks import runtime_guard_sample_tokens
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor

NAN, INF = float("nan"), float("inf")
VOCAB = 6


class _Sharder:
    """Host mirror of ``BatchSharder.shard_sampler_inputs``."""

    def __init__(self, rank, owners, tp_size):
        self.rank, self.owners, self.tp_size = rank, np.asarray(owners), tp_size

    def shard_sampler_inputs(self, batch, grammar_output):
        order = np.argsort(self.owners, kind="stable")
        cu = batch.cu_num_logits_np
        rows = [i for r in order for i in batch.logits_indices[cu[r] : cu[r + 1]].tolist()]
        per_rank = np.bincount(self.owners, weights=np.diff(cu), minlength=self.tp_size).astype(int).tolist()
        local = SimpleNamespace(num_reqs=int((self.owners == self.rank).sum()), num_draft_tokens=0)
        meta = SimpleNamespace(num_logits_per_rank=per_rank, num_local_logits=per_rank[self.rank])
        return local, torch.tensor(rows, dtype=torch.int64), grammar_output, meta


def _batch(rows_per_req, prefix=2):
    """Each request has ``prefix`` prompt tokens ahead of its sampling rows."""
    qsl = np.concatenate([[0], np.cumsum([n + prefix for n in rows_per_req])])
    cu = np.concatenate([[0], np.cumsum(rows_per_req)])
    indices = [i for r, n in enumerate(rows_per_req) for i in range(qsl[r + 1] - n, qsl[r + 1])]
    return SimpleNamespace(
        req_ids=[f"r{i}" for i in range(len(rows_per_req))],
        num_reqs=len(rows_per_req),
        num_draft_tokens=0,
        idx_mapping_np=np.arange(len(rows_per_req)),
        query_start_loc_np=qsl,
        cu_num_logits_np=cu,
        logits_indices=torch.tensor(indices, dtype=torch.int64),
    )


class _Group:
    def __init__(self, monkeypatch, rows_per_req, tp_size=2, owners=None, item_sync=False):
        self.mp = monkeypatch
        self.batch = _batch(rows_per_req)
        self.tp_size = tp_size
        self.owners = shard_owners(len(rows_per_req), tp_size) if owners is None else np.asarray(owners)
        # One padding column past the vocab, which must be ignored.
        self.hidden = torch.zeros(int(self.batch.query_start_loc_np[-1]), VOCAB + 1)
        self.hidden[:, VOCAB] = NAN
        self.det = LogitsFiniteDetector(runner=SimpleNamespace())
        self.det._enabled = True
        self.det._item_sync = item_sync
        self.enabled = True
        self.prompt_logprobs = False
        self.mask_after_scan = False
        self.gathers = 0

    def poison(self, row, value=NAN):
        self.hidden[self.batch.logits_indices[row], 0] = value

    def _runner(self, rank, sharded=True):
        manager = object.__new__(DetectorManager)
        manager._detection_gate = None
        manager._logits_finite_det = self.det
        guard = object.__new__(RuntimeGuardProcessor)
        guard.detectors = manager
        guard.is_fully_off = lambda: False
        guard.needs_sample_phase_hooks = lambda: False
        guard.run_sample_phase = lambda sample_fn, **_: sample_fn()
        guard.runtime_config = SimpleNamespace(detector_get=lambda *_: self.enabled)
        guard.action_executor = SimpleNamespace(is_action_leader=lambda: rank == 0)

        out = SimpleNamespace(num_sampled=None, num_rejected=None)
        model = SimpleNamespace(compute_logits=lambda h: h[:, :VOCAB].clone(), compute_logits_local=lambda h: h)
        return SimpleNamespace(
            runtime_guard=guard,
            execute_model_state=SimpleNamespace(input_batch=self.batch, finished_req_ids=[]),
            postprocess_sampled=lambda *a: None,
            batch_sharder=_Sharder(rank, self.owners, self.tp_size) if sharded else None,
            model=model,
            model_state=SimpleNamespace(
                select_sample_hidden_states=lambda h, b: h[b.logits_indices],
                compute_sample_logits=lambda h: model.compute_logits(h),
            ),
            device="cpu",
            vocab_size=VOCAB,
            masked_token_ids=torch.tensor([1]) if self.mask_after_scan else None,
            rejection_sampler=None,
            sampler=MagicMock(return_value=out),
            out=out,
        )

    def _step(self, runner, rank, all_gather, sample=None):
        def exchange(logits, splits, num_local):
            start = sum(splits[:rank])
            return logits[start : start + num_local].clone()

        def counted_gather(block, dim):
            self.gathers += 1
            return all_gather(block)

        self.mp.setattr(gpu_model_runner, "all_to_all_vocab_shards", exchange)
        self.mp.setattr(gpu_model_runner, "gather_sampler_output", lambda *a, **k: runner.out)
        self.mp.setattr(batch_sharded, "tensor_model_parallel_all_gather", counted_gather)

        def sample_tokens(r, grammar_output):
            (sample or gpu_model_runner.GPUModelRunner.sample)(r, self.hidden, self.batch, grammar_output)
            if self.prompt_logprobs:
                r.model.compute_logits(self.hidden)
            return None

        runtime_guard_sample_tokens(sample_tokens)(runner, None)
        assert gpu_model_runner.all_to_all_vocab_shards is exchange
        if runner.batch_sharder is not None:
            assert "shard_sampler_inputs" not in vars(runner.batch_sharder)

    def run(self, failing_rank=None):
        """Run followers first to capture their blocks, then the leader."""
        blocks = {}
        classify = batch_sharded.classify_logits_rows

        def step(rank, all_gather):
            def scan(logits):
                if rank == failing_rank:
                    raise RuntimeError("scan failed")
                return classify(logits)

            self.mp.setattr(batch_sharded, "classify_logits_rows", scan)
            self._step(self._runner(rank), rank, all_gather)

        for rank in range(1, self.tp_size):
            step(rank, lambda b, rank=rank: blocks.setdefault(rank, b.clone()).repeat(self.tp_size))
        step(0, lambda b: torch.cat([b] + [blocks[r] for r in range(1, self.tp_size)]))
        return [(a.req_id, a.detail["logits_row"], a.detail["finite_kind"]) for a in self.det.check_deferred()]


@pytest.mark.parametrize("item_sync", [False, True])
@pytest.mark.parametrize(
    "rows_per_req, tp_size, owners",
    [
        ([1, 1, 1, 1], 2, None),  # plain decode
        ([2, 2, 2, 2], 2, None),  # local rows == number of requests
        ([1, 3, 2, 4, 1], 3, None),  # uneven shards
        ([2, 2], 4, None),  # ranks without requests
        ([1, 2, 3], 2, [1, 1, 0]),  # owners fixed by the draft cache
    ],
)
def test_sharded_alerts_match_unsharded(monkeypatch, rows_per_req, tp_size, owners, item_sync):
    group = _Group(monkeypatch, rows_per_req, tp_size, owners, item_sync)
    cu = group.batch.cu_num_logits_np
    for req, value in zip(range(len(rows_per_req) - 1, 0, -1), (NAN, INF, -INF)):
        group.poison(cu[req + 1] - 1, value)

    group.det.check_all(
        logits=group.hidden[group.batch.logits_indices, :VOCAB],
        logits_indices=group.batch.logits_indices,
        input_batch=group.batch,
    )
    expected = [(a.req_id, a.detail["logits_row"], a.detail["finite_kind"]) for a in group.det.check_deferred()]
    assert expected

    assert group.run() == expected
    assert group.gathers == tp_size


def test_sharded_scan_ignores_masking_and_prompt_logprobs(monkeypatch):
    group = _Group(monkeypatch, [1, 1, 1])
    group.mask_after_scan = True
    group.prompt_logprobs = True
    group.hidden[1, 0] = NAN  # prompt-only token of r0
    assert group.run() == []


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_failed_scan_still_gathers_and_drops_step(monkeypatch, failing_rank):
    group = _Group(monkeypatch, [1, 1, 1, 1])
    group.poison(0)
    group.poison(1)
    assert group.run(failing_rank=failing_rank) == []
    assert group.gathers == 2


def test_no_gather_when_detector_off(monkeypatch):
    group = _Group(monkeypatch, [1, 1])
    group.enabled = False
    group.poison(1)
    assert group.run() == []
    assert group.gathers == 0


@pytest.mark.parametrize("has_sharder", [False, True])
def test_unsharded_sample_keeps_compute_logits_check(monkeypatch, has_sharder):
    """Covers sharding off, and a runner that overrides ``sample`` without sharding."""
    group = _Group(monkeypatch, [1, 1])
    group.poison(1)
    override = (lambda r, h, b, g: r.model.compute_logits(h[b.logits_indices])) if has_sharder else None
    group._step(group._runner(0, sharded=has_sharder), 0, lambda b: b, sample=override)
    assert [a.req_id for a in group.det.check_deferred()] == ["r1"]
    assert group.gathers == 0
