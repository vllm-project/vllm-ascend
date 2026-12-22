# SPDX-License-Identifier: Apache-2.0
"""CPU-only EP16 controller checks with delayed telemetry and real voting."""

import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace

from vllm_ascend.worker.v2.megamoe_autocore.audit import align_ranks, compare, noise_p95, replay
from vllm_ascend.worker.v2.megamoe_autocore.consensus import Consensus
from vllm_ascend.worker.v2.megamoe_autocore.controller import Calibration, Controller, Sample, score_aba


def config(**updates):
    return SimpleNamespace(
        **(
            dict(
                mode="adaptive",
                fixed_cores=20,
                safe_cores=20,
                initial_cores=20,
                candidates=(20, 24, 28),
                fast_window_steps=8,
                transition_steps=2,
                min_residence_steps=32,
                slow_window_steps=128,
                min_relative_gain=0.02,
                max_aba_drift=0.03,
                confirmations=2,
                trial_budget_steps=64,
                trial_budget_period_steps=1024,
                commit_lead_steps=2,
                event_ring_size=256,
            )
            | updates
        )
    )


BASE = Calibration.from_dict(
    dict(
        bucket="ep16/g1/m0",
        kv_mean=130000,
        route_skew=1.12,
        baseline_us={"20": 50000, "24": 48000, "28": 51000},
        wall20_us=51000,
        noise_p95=0.012,
        horizon=128,
        control_us=50,
        switch_us=250,
        trial_us=1500,
    )
)


def sample(step, cores=20, us=50000):
    return Sample(step, cores, us, BASE.kv_mean, BASE.route_skew, BASE.bucket, 50000 * step)


def run(cfg, cal=BASE, steps=125, lag=4, wall=50000, adjust=lambda s: s):
    policy = Controller(cfg, cal)
    peers = [Consensus(i, policy.committed, lead_steps=cfg.commit_lead_steps) for i in range(16)]
    trace, queue, history = [], {}, []
    for step in range(1, steps + 1):
        if step > lag:
            event = adjust(queue.pop(step - lag))
            trace.append(dict(event="sample", accepted=10, **asdict(event)))
            policy.observe(event)
        proposal = policy.propose()
        cols = [p.encode_local(True, 7, proposal=proposal if p.rank == 0 else None) for p in peers]
        plans = {p.resolve_group(cols) for p in peers}
        assert len(plans) == 1
        actual = plans.pop().cores
        policy.dispatched(step, actual)
        trace.append(
            dict(event="dispatch", step_id=step, cores=actual, proposed=policy.proposal, committed=policy.committed)
        )
        queue[step] = replace(sample(step, actual, BASE.baseline_us[actual]), completed_us=step * wall)
        history.append((actual, policy.committed, proposal, policy.decision))
    return policy, trace, history


class TestController(unittest.TestCase):
    def test_actual_dispatch_with_delayed_completions(self):
        for lag in (1, 4, 9):
            policy, _, history = run(config(), lag=lag, steps=145)
            self.assertEqual(policy.committed, 24)
            self.assertEqual(policy.trial_steps, 60)
            self.assertEqual(sum(actual != committed for actual, committed, _, _ in history), 20)
            applied = next(i for i, row in enumerate(history) if row[1] == 24)
            self.assertEqual(history[applied - 2][3]["confirmations"], 2)
            self.assertEqual(history[applied - 2][1:3], (20, 24))
            self.assertTrue(all(row[1] == 20 for row in history[:applied]))

    def test_missing_evidence_fixed_shadow_and_single_candidate(self):
        for cfg, cal, actual in (
            (config(), None, 20),
            (config(mode="fixed", fixed_cores=28), BASE, 28),
            (config(candidates=(20,)), BASE, 20),
            (config(mode="shadow"), BASE, 20),
            (config(), replace(BASE, noise_p95=0.08), 20),
        ):
            policy, _, history = run(cfg, cal)
            self.assertEqual({row[0] for row in history}, {actual})
            self.assertEqual(policy.trial_steps, 0)
            if cfg.mode == "shadow":
                self.assertEqual(policy.proposal, 24)

    def test_no_forced_retest_or_promotion_on_failure(self):
        expensive = replace(BASE, control_us=3000)
        policy, _, history = run(config(), expensive, steps=170)
        self.assertEqual(policy.trial_steps, 30)
        self.assertLess(policy.decision["net_us"], 0)
        self.assertEqual({row[1] for row in history}, {20})

    def test_both_confirmations_must_pay_back(self):
        policy, _, history = run(config(), replace(BASE, trial_us=150000))
        self.assertEqual(policy.trial_steps, 60)
        self.assertGreater(policy.decision["net_us"], 0)
        self.assertLess(policy.decision["cumulative_net_us"], 0)
        self.assertEqual({row[1] for row in history}, {20})

    def test_slow_guard_uses_observed_span(self):
        policy, _, history = run(
            config(),
            wall=55000,
            steps=290,
            adjust=lambda s: s if s.step_id % 5 == 0 else replace(s, completed_us=None),
        )
        self.assertIn(24, {row[1] for row in history})
        self.assertEqual(policy.committed, 20)
        guard = next(row[3] for row in history if row[3].get("reason") == "wall_regression")
        self.assertEqual((guard["span"], guard["wall_us_per_step"]), (130, 55000))

    def test_second_confirmation_cancelled_by_mapping_or_load_change(self):
        for change in (dict(bucket="ep16/g1/m1"), dict(kv_mean=131073), dict(route_skew=1.5)):
            policy, _, history = run(
                config(),
                adjust=lambda s, change=change: replace(s, **change) if s.step_id == 70 else s,
            )
            self.assertEqual({row[1] for row in history}, {20})
            self.assertGreater(policy.trial_steps, 30)
            self.assertLess(policy.trial_steps, 60)

    def test_missing_and_late_sample(self):
        p = Controller(config(), BASE)
        for step in range(1, 42):
            p.dispatched(step, 20)
            if step < 40:
                p.observe(sample(step))
        p.observe(sample(41))
        self.assertEqual(p.decision["reason"], "sample_order")
        p.observe(sample(40))
        self.assertEqual(p.propose(), 20)
        self.assertEqual(p.trial_steps, 9)

    def test_degradation_trigger_and_budget(self):
        cal = replace(BASE, baseline_us={20: 50000, 24: 50500, 28: 51000})

        def drift(s):
            us = 54000 if 32 < s.step_id <= 48 else (50000 if s.cores == 20 else 48000)
            return replace(s, device_step_us=us)

        policy, _, history = run(config(), cal, adjust=drift, steps=170)
        self.assertEqual(policy.committed, 24)
        self.assertEqual(policy.trial_steps, 60)
        self.assertIn("degradation", {row[3].get("trigger") for row in history})

    def test_aba_cost_drift_comparability_and_interpolation(self):
        samples = [sample(i + 1, (20, 24, 20)[i // 10], (50400, 48800, 49600)[i // 10]) for i in range(30)]
        result = score_aba(samples, config(), BASE)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["gain"], 0.024)
        self.assertAlmostEqual(result["drift"], 0.016)
        self.assertAlmostEqual(result["net_us"], 128 * 1150 - 1500 - 250)
        for change in (dict(noise_p95=0.025), dict(horizon=8, trial_us=11750)):
            self.assertFalse(score_aba(samples, config(), replace(BASE, **change))["passed"])
        samples[10] = replace(samples[10], device_step_us=500000)
        self.assertFalse(score_aba(samples, config(), BASE)["passed"])
        late = [replace(s, completed_us=s.completed_us + 1000000) if s.step_id > 20 else s for s in samples]
        self.assertAlmostEqual(score_aba(late, config(), BASE)["ref_us"], 50400 - 800 / 4)
        skewed = [replace(s, route_skew=1.22 if s.cores == 24 else 1.03) for s in samples]
        self.assertFalse(score_aba(skewed, config(), BASE)["comparable"])

    def test_replay_insensitive_to_acceptance_and_quality(self):
        _, trace, history = run(config())
        reference = replay(trace, config(), BASE)
        self.assertEqual(
            [row["proposed"] for row in reference], [row["proposed"] for row in trace if row["event"] == "dispatch"]
        )
        changed = [row | dict(accepted=0, output_tps=0, acceptance_rate=0) for row in trace]
        changed.insert(12, dict(event="quality", verified=42, accepted=42))
        self.assertTrue(compare(replay(changed, config(), BASE), reference))
        with self.assertRaises(ValueError):
            compare(reference[:-1], reference)

    def test_rank_alignment_and_aa_calibration(self):
        records = [
            dict(
                step_id=step,
                rank=r,
                device_step_us=200 if r == step else 100,
                group_epoch=1,
                graph_epoch=1,
                policy_epoch=1,
                graph_id=20,
                cores=20,
            )
            for step in (1, 2)
            for r in range(16)
        ]
        self.assertEqual(list(align_ranks(records)), [(1, 200, 1), (2, 200, 2)])
        with self.assertRaises(ValueError):
            list(align_ranks(records[:-1]))
        records[-1]["cores"] = 24
        with self.assertRaises(ValueError):
            list(align_ranks(records))
        self.assertAlmostEqual(noise_p95(([999, 999] + [101] * 8 + [999, 999] + [99] * 8) * 20), 0.02)
        with self.assertRaises(ValueError):
            noise_p95([10] * 30)

    def test_invalid_calibration(self):
        for key, value in (
            ("wall20_us", 0),
            ("noise_p95", float("nan")),
            ("horizon", True),
            ("trial_us", -1),
            ("baseline_us", {"20": 50000}),
        ):
            with self.assertRaises(ValueError):
                Calibration.from_dict(asdict(BASE) | {key: value})


if __name__ == "__main__":
    unittest.main()
