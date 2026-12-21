# SPDX-License-Identifier: Apache-2.0
"""Policy-v2 regression cases. Use runtime ordering: vote, observe, dispatch."""

import json
import unittest
from dataclasses import asdict, replace

from vllm_ascend.worker.v2.megamoe_autocore.config import Config
from vllm_ascend.worker.v2.megamoe_autocore.consensus import Consensus
from vllm_ascend.worker.v2.megamoe_autocore.controller import Calibration, Controller, Sample

CFG = Config(mode="adaptive", min_relative_gain=0.01)
CAL = Calibration(
    "epoch1",
    131700,
    1.12,
    {20: 36675, 24: 36200, 28: 39687},
    36667,
    0.01335,
    512,
    293,
    175,
    586,
    {20: 0.0011, 24: 0.00855, 28: 0.00936},
)


class Rig:
    def __init__(self, cal=CAL, cfg=CFG):
        self.c = Controller(cfg, cal)
        self.votes = [Consensus(r) for r in range(16)]
        self.data = {}
        self.i = self.now = 0
        self.log = []
        self.recover = self.cancel = False

    def reset(self, reason):
        self.c.reset(reason)
        self.data.clear()
        self.after_reset()

    def after_reset(self):
        self.recover = self.votes[0].cores != self.c.recovery_target
        self.cancel = bool(self.votes[0].pending_cores)

    def tick(self, times=None, wall=36667, gap=False, epoch="epoch1"):
        self.i += 1
        self.now += wall
        c, v, i = self.c, self.votes[0], self.i
        target = c.propose()
        offer = target if not v.pending_cores and target != v.cores else None
        cols = [
            p.encode_local(
                True,
                7,
                completed=i - 1,
                proposal=offer if p is v else None,
                cancel=self.cancel and p is v,
                hold=self.recover and p is v and v.cores != c.recovery_target,
            )
            for p in self.votes
        ]
        self.cancel = False
        plans = {p.resolve_group(cols) for p in self.votes}
        assert len(plans) == 1
        plan = plans.pop()
        assert not plan.applied or plan.ack_mask == 65535
        sample = self.data.pop(i - c.cfg.lag, None)
        if gap:
            self.reset("missing_route")
        elif sample is not None:
            old = c.decision
            c.observe(sample)
            if c.decision is not old:
                self.log.append((i, c.decision))
                if c.decision["action"] == "reset":
                    self.after_reset()
        if plan.reason and plan.reason != "holding":
            self.reset(plan.reason)
        if plan.eligible:
            n = plan.cores
            us = (times or c.cal.baseline_us)[n]
            self.data[i] = Sample(i, n, us, CAL.kv_mean, CAL.route_skew, epoch, self.now)
            c.dispatched(i, n)
            if self.recover and n == c.recovery_target:
                self.recover = False
        assert c.trial_steps <= c.cfg.trial_budget_steps
        return plan

    def run(self, steps, **kwargs):
        return [self.tick(**kwargs) for _ in range(steps)]

    def probes(self):
        return [(step, d["candidate"]) for step, d in self.log if d["action"] == "probe"]


class TestPaired(unittest.TestCase):
    def test_gate_and_legacy(self):
        for cal, cfg, wanted in (
            (CAL, CFG, 24),
            (CAL, replace(CFG, min_relative_gain=0.02), 20),
            (replace(CAL, paired_noise=None), CFG, 20),
            (replace(CAL, paired_noise={20: 0.014, 24: 0.008, 28: 0.001}), CFG, 20),
            (replace(CAL, paired_noise={20: 0.001, 24: 0.008, 28: 0.1}), CFG, 24),
            (replace(CAL, control_us=475), CFG, 20),
            (replace(CAL, horizon=3), CFG, 20),
        ):
            r = Rig(cal, cfg)
            r.run(130)
            self.assertEqual(r.c.committed, wanted)
            self.assertEqual(r.c.trial_steps, 60 if wanted == 24 else 0)

    def test_two_sided_confirmation(self):
        # First gain 0.90% clears its own control cost, not the paired floor.
        for second, wanted in ((0.013, 24), (0.010, 20), (0.006, 20), (-0.001, 20)):
            r = Rig()
            for i in range(1, 130):
                gain = 0.009 if i < 71 else second
                r.tick({20: 36675, 24: 36675 * (1 - gain)})
            self.assertEqual(r.c.committed, wanted)
            self.assertEqual(r.c.trial_steps, 60)
            self.assertAlmostEqual(r.log[-1][1]["mean_gain"], (0.009 + second) / 2)

    def test_interrupted_attempt_can_retry_with_budget_and_cooldown(self):
        r = Rig()
        r.run(48)
        r.tick(gap=True)
        self.assertGreater(r.c.trial_steps, 0)
        r.run(1000)
        self.assertEqual(len(r.probes()), 1)
        r.run(150)
        self.assertEqual(len(r.probes()), 2)
        self.assertGreaterEqual(r.probes()[1][0] - r.probes()[0][0], 1024)
        self.assertEqual(r.c.committed, 24)

    def test_no_endless_retry_or_negative_upgrade_on_degradation(self):
        r = Rig()
        r.run(3400, times={20: 36675, 24: 37000})
        self.assertEqual(len(r.probes()), 3)
        self.assertEqual(r.c.committed, 20)
        r = Rig(replace(CAL, baseline_us={20: 50000, 24: 45000, 28: 49000}, wall20_us=50000))
        r.run(300)
        r.run(940, times={20: 50000, 24: 48000, 28: 46500})
        self.assertEqual(r.c.committed, 24)
        self.assertEqual([n for _, n in r.probes()], [24, 20])
        self.assertGreaterEqual(r.probes()[1][0], 1024)

    def test_safety_latch_through_offer_ack_and_live_b(self):
        # A controlled clock creates exactly two consecutive slow windows
        # ending on the proposal, ACK, application or middle of B, respectively.
        fast28 = replace(CAL, baseline_us={20: 50000, 24: 45000, 28: 42000}, wall20_us=50000)
        base = Rig(fast28)
        changes = base.run(1230, wall=50000)
        first_b = next(p.step_id for p in changes if p.cores == 28)
        for offset in (-2, -1, 0, 4):
            r = Rig(fast28)
            when = first_b + offset
            r.run(when - 1, wall=50000)
            # Force only the two window inputs, leaving real votes, ACKs,
            # delayed samples and transitions to the production controller.
            end = r.data[when - CFG.lag]
            r.c._anchor = (end.step_id - 128, end.completed_us - 128 * 55000)
            r.c._slow_bad = 1
            p = r.tick(wall=50000)
            self.assertEqual(r.log[-1][1].get("reason"), "wall_regression")
            self.assertTrue(r.c.safety_requested)
            self.assertEqual(r.c.propose(), 20)
            after = r.run(12, wall=50000)
            self.assertEqual(r.c.committed, 20)
            self.assertFalse(r.recover or r.c.safety_requested or r.votes[0].pending_cores)
            self.assertEqual(after[-1].cores, 20)
            self.assertTrue(any(x.applied and x.cores == 20 for x in after))
            self.assertFalse(any(x.applied and x.cores == 28 for x in after))
            self.assertEqual(p.cores, 24 if offset < 0 else 28)

    def test_double_slow_real_windows_and_geometry(self):
        r = Rig()
        r.run(130)
        self.assertEqual(r.c.committed, 24)
        r.run(400, wall=40000)
        self.assertEqual(r.c.committed, 20)
        self.assertTrue(any(d.get("reason") == "wall_regression" for _, d in r.log))
        self.assertEqual(Calibration.from_dict(json.loads(json.dumps(asdict(CAL)))), CAL)
        for change in (dict(lag=6), dict(fast_window_steps=7), dict(confirmations=3)):
            with self.assertRaises(ValueError):
                Controller(replace(CFG, **change), CAL)
        for invalid in ({20: 0.001}, {20: 0.001, 24: float("nan"), 28: 0.01}):
            with self.assertRaises(ValueError):
                replace(CAL, paired_noise=invalid)
