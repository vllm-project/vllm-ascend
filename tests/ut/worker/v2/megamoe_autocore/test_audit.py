# SPDX-License-Identifier: Apache-2.0
"""End-to-end CPU trace format checks, using the actual consensus protocol."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from vllm_ascend.worker.v2.megamoe_autocore.audit import audit, replay
from vllm_ascend.worker.v2.megamoe_autocore.config import Config
from vllm_ascend.worker.v2.megamoe_autocore.consensus import Consensus
from vllm_ascend.worker.v2.megamoe_autocore.controller import Calibration, Controller, Sample


def fixture(steps=120):
    cal = Calibration("ep16:0", 130000, 1, {20: 50000, 24: 48000, 28: 51000}, 50000, 0.01, 128, 50, 250, 1000)
    cfg = Config(mode="adaptive", calibration=cal)
    policy = Controller(cfg, cal)
    ranks = list(range(16))
    peers = [Consensus(rank) for rank in ranks]
    manifest = dict(dp=ranks, ep=ranks, config=asdict(cfg))
    traces = [
        [
            dict(
                kind="startup",
                rank=rank,
                bucket="ep16",
                manifest=manifest,
                ready=[20, 24, 28],
                ledger=[
                    dict(cores=n, descriptor="FULL", layers=60, graph_epoch=1, blocks=100, free=999 + rank)
                    for n in cfg.candidates
                ],
            )
        ]
        for rank in ranks
    ]
    history = {}
    for step in range(1, steps + 1):
        # As in Runtime.encode, the proposal precedes consumption of the
        # sample sent over that same DP collective.
        target = policy.propose()
        cols = [
            peer.encode_local(
                step > 1, 7, completed=step - 1, proposal=target if peer.rank == 0 and not peer.pending_cores else None
            )
            for peer in peers
        ]
        plans = [peer.resolve_group(cols) for peer in peers]
        plan = plans[0]
        lead = traces[0]
        old = step - cfg.lag
        if old in history:
            sample = history.pop(old)
            lead.append(
                dict(
                    event="sample",
                    **asdict(sample),
                    watermark=step - 1,
                    slow_rank=old % 16,
                    target_graph_us=35000,
                    wall_us_per_step=50000,
                    span=1,
                )
            )
            previous = policy.decision
            policy.observe(sample)
            if previous is not policy.decision:
                lead.append(dict(kind="decision", step_id=step, **policy.decision))
        if not plan.eligible:
            policy.reset(plan.reason)
            lead.append(dict(event="reset", reason=plan.reason))
        else:
            history[step] = Sample(step, plan.cores, cal.baseline_us[plan.cores], 130000, 1, "ep16:0", step * 50000)
            policy.dispatched(step, plan.cores)
            lead.append(
                dict(
                    event="dispatch",
                    step_id=step,
                    cores=plan.cores,
                    proposed=policy.proposal,
                    committed=policy.committed,
                )
            )
        for rank, (rows, decision) in enumerate(zip(traces, plans)):
            row = asdict(decision)
            row.update(
                kind="step",
                rank=rank,
                graph_epoch=1,
                group_epoch=1,
                mapping_epoch=0,
                config_epoch=plan.policy_epoch,
                eligibility_reason=row.pop("reason"),
                local_eligible=step > 1,
                valid=step > 1,
                reason="" if step > 1 else "incomplete_timing",
                rows=256,
                requests=64,
                padded=256,
                uniform=4,
                kv_mean=130000,
                verified=192,
                drafted=192,
                accepted=100,
                route_rows=1234,
                target_graph_us=35000,
                device_step_us=None,
            )
            if step > 1:
                row["device_step_us"] = history[step].device_step_us - (rank != step % 16)
            else:
                row.update(graph_id=-1, target_graph_us=None)
            rows.append(row)
    return traces


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.traces = fixture()
        self.files = []
        for rows in self.traces:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as handle:
                path = Path(handle.name)
                self.addCleanup(path.unlink, missing_ok=True)
                self.files.append(path)
                handle.writelines(json.dumps(row) + "\n" for row in rows)

    def save(self, rank):
        self.files[rank].write_text("".join(json.dumps(row) + "\n" for row in self.traces[rank]), encoding="utf-8")

    def test_full_replay_and_prefix(self):
        report = audit(self.files[::-1])
        self.assertEqual(report["samples"], 114)
        self.assertEqual(report["steps"], 120)
        self.assertEqual(report["native_steps"], 1)
        self.assertEqual(report["switches"], 5)
        self.assertEqual(report["unsampled_launches"], 5)
        self.assertAlmostEqual(report["acceptance_rate"], 100 / 192)
        trace = self.traces[0]
        cfg = Config.parse(trace[0]["manifest"]["config"])
        decisions = replay(trace, cfg)
        self.assertTrue(any(row["proposed"] != row["cores"] for row in decisions))
        self.assertEqual(decisions[-1]["committed"], 24)
        self.traces[6].pop()
        self.save(6)
        with self.assertRaisesRegex(ValueError, "unequal rank lengths"):
            audit(self.files)
        self.assertEqual(audit(self.files, through_step=110)["steps"], 110)

    def test_invalid_evidence(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            audit(self.files[:-1])
        with self.assertRaisesRegex(ValueError, "aligned samples"):
            audit(self.files, min_samples=115)
        for rank, key, value, match in (
            (1, "policy_epoch", 666, "rank plan mismatch"),
            (2, "graph_id", 3, "rank plan mismatch"),
            (3, "device_step_us", 999999, "aggregation mismatch"),
            (4, "valid", False, "invalid target workload"),
            (5, "step_id", 49, "expected rank"),
            (6, "verified", 191, "invalid target workload"),
        ):
            with self.subTest(key=key):
                row = self.traces[rank][50]
                old, row[key] = row[key], value
                self.save(rank)
                with self.assertRaisesRegex(ValueError, match):
                    audit(self.files)
                row[key] = old
                self.save(rank)

    def test_tampered_proposal_or_confirmation(self):
        lead = self.traces[0]
        row = next(r for r in lead if r.get("event") == "dispatch" and r["proposed"] != r["cores"])
        row["proposed"] = row["cores"]
        self.save(0)
        with self.assertRaisesRegex(ValueError, "policy replay mismatch"):
            audit(self.files)
        row["proposed"] = 24
        score = next(r for r in lead if r.get("action") == "score")
        score["net_us"] += 1
        self.save(0)
        with self.assertRaisesRegex(ValueError, "decision mismatch"):
            audit(self.files)

    def test_group_wide_ack_failure_and_lost_sample(self):
        for rank, rows in enumerate(self.traces):
            row = next(r for r in rows if r.get("applied"))
            row["ack_mask"] = 32767
            self.save(rank)
        with self.assertRaisesRegex(ValueError, "unacknowledged"):
            audit(self.files)
        lead = self.traces[0]
        lead.remove(next(r for r in lead if r.get("event") == "sample"))
        self.save(0)
        with self.assertRaises(ValueError):
            audit(self.files)


if __name__ == "__main__":
    unittest.main()
