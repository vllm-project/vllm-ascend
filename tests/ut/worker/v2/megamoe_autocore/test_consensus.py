# SPDX-License-Identifier: Apache-2.0
"""Transport-independent simulation of one control column per EP rank."""

import unittest

from vllm_ascend.worker.v2.megamoe_autocore.consensus import (
    WIDTH,
    Consensus,
    ProtocolError,
    core_mask,
    eligible_batch,
    validate_startup,
)

ALL = core_mask([20, 24, 28])


class TestEligibility(unittest.TestCase):
    def test_unpadded_and_uniform(self):
        batch = dict(requests=64, rows=256, drafts=[3] * 64, pure_decode=True, graph_ready=True)
        self.assertTrue(eligible_batch(**batch))
        for change in (
            dict(requests=0, rows=0),
            dict(requests=58, rows=232),
            dict(requests=58),
            dict(rows=255),
            dict(drafts=[3] * 63),
            dict(drafts=[3] * 62 + [2, 4]),
            dict(pure_decode=False),
            dict(graph_ready=False),
            dict(dummy=True),
            dict(skip_drafts=True),
            dict(compressed=True),
            dict(lora=True),
            dict(overlap=True),
        ):
            with self.subTest(change=change):
                self.assertFalse(eligible_batch(**(batch | change)))

    def test_startup(self):
        ranks = list(range(16))
        manifests = [{"g": [20, 24, 28], "mode": "adaptive"}] * 16
        validate_startup(ranks, ranks, manifests)
        for ep in (ranks[::-1], ranks[1:], ranks[:15] + [0]):
            with self.assertRaises(ProtocolError):
                validate_startup(ranks, ep, manifests)
        with self.assertRaises(ProtocolError):
            validate_startup(ranks, ranks, manifests[:-1] + [{"g": [20, 24, 28], "mode": "fixed"}])


class TestConsensus(unittest.TestCase):
    def setUp(self):
        self.peers = [Consensus(i) for i in range(16)]

    def columns(self, proposal=None, faults=None, **options):
        defaults = dict(eligible=True, ready_mask=ALL) | options
        columns = []
        for i, peer in enumerate(self.peers):
            args = defaults | (faults or {}).get(i, {})
            columns.append(peer.encode_local(proposal=proposal if i == 0 else None, **args))
        self.assertTrue(all(len(col) == WIDTH for col in columns))
        return columns

    def step(self, *args, **kwargs):
        columns = self.columns(*args, **kwargs)
        plans = [peer.resolve_group(columns) for peer in self.peers]
        self.assertEqual(len(set(plans)), 1)
        return plans[0]

    def test_switch_sequence(self):
        for epoch, (old, new) in enumerate([(20, 24), (24, 28), (28, 24), (24, 20)]):
            p = self.step(new)
            self.assertEqual((p.cores, p.pending_cores, p.policy_epoch), (old, new, epoch))
            self.assertEqual(p.apply_at, p.step_id + 2)
            q = self.step()
            self.assertEqual((q.cores, q.ack_mask, q.applied), (old, 0xFFFF, False))
            r = self.step()
            self.assertEqual((r.cores, r.policy_epoch, r.applied, r.pending_cores), (new, epoch + 1, True, 0))

    def test_nack_cancel_and_drop_on_apply_step(self):
        for fault, reason, cores in (
            (dict(ack=False), "nack", 20),
            (dict(cancel=True), "cancelled", 20),
            (dict(eligible=False), "ineligible", 0),
            (dict(graph_id=2), "graph_mismatch", 0),
            (dict(mapping_epoch=1), "mapping_mismatch", 0),
        ):
            self.step(24)
            self.step()
            p = self.step(faults={15: fault})
            self.assertEqual((p.cores, p.reason, p.pending_cores), (cores, reason, 0))
            self.assertEqual(self.step().cores, 20)

    def test_hold_until_recovered(self):
        self.step(24)
        self.step()
        self.assertEqual(self.step().cores, 24)
        self.assertEqual(self.step(faults={5: dict(eligible=False)}).cores, 0)
        p = self.step(20, faults={0: dict(hold=True)})
        self.assertEqual((p.cores, p.pending_cores, p.reason), (0, 20, "holding"))
        self.assertEqual(self.step().cores, 0)
        self.assertEqual(self.step().cores, 20)

    def test_missing_variant_is_removed_until_revalidation(self):
        self.step(24)
        p = self.step(faults={7: dict(ready_mask=core_mask([20, 28]))})
        self.assertEqual((p.cores, p.pending_cores, p.reason), (20, 0, "nack"))
        self.assertEqual(self.step(24).reason, "candidate_unavailable")
        self.step(28)
        self.step()
        self.assertEqual(self.step().cores, 28)
        p = self.step(20, faults={11: dict(ready_mask=core_mask([20]))})
        self.assertEqual((p.cores, p.pending_cores, p.reason), (0, 20, "current_unavailable"))
        self.assertEqual(self.step().cores, 0)
        self.assertEqual(self.step().cores, 20)
        self.assertEqual(self.step(faults={3: dict(ready_mask=core_mask([24, 28]))}).reason, "safe_unavailable")
        self.assertEqual(self.step().cores, 0)

    def test_mapping_epoch_and_watermark(self):
        self.step(24)
        self.assertEqual(self.step(mapping_epoch=1).reason, "mapping_changed")
        p = self.step(24, mapping_epoch=1, completed=2, faults={10: dict(completed=1)})
        self.assertEqual((p.completed, p.pending_cores), (1, 24))
        p = self.step(mapping_epoch=1, completed=3, faults={10: dict(completed=0)})
        self.assertEqual((p.reason, p.pending_cores, p.completed), ("watermark_regressed", 0, 1))

    def test_fast_rank_regression_hidden_by_group_minimum(self):
        self.step()
        self.step(24, faults={3: dict(completed=1)})
        p = self.step()
        self.assertEqual((p.reason, p.pending_cores, p.completed), ("watermark_regressed", 0, 0))

    def test_current_graph_lost_during_trial(self):
        self.step(24)
        self.step()
        self.step()
        self.step(28)
        self.step()
        p = self.step(faults={0: dict(ready_mask=core_mask([20, 28]))})
        self.assertEqual((p.reason, p.pending_cores, p.cores), ("current_unavailable", 0, 0))
        self.step(20)
        self.step()
        self.assertEqual(self.step().cores, 20)

    def test_fail_closed(self):
        stale = self.columns()
        self.step()
        cols = self.columns()
        for faulty in (
            stale,
            cols[:15],
            cols[::-1],
            cols[:1] * 16,
            self.columns(faults={8: dict(observed_cores=24)}),
            cols[:-1] + [Consensus(15, graph_epoch=2).encode_local(True, ALL)],
        ):
            for peer in self.peers:
                with self.assertRaises(ProtocolError):
                    peer.resolve_group(faulty)

    def test_late_proposal_does_not_catch_up(self):
        self.peers = [Consensus(i, lead_steps=3) for i in range(16)]
        self.step()
        columns = self.columns(24)
        # Replay a proposal with a shorter lead than the negotiated value.
        leader = Consensus(0)
        leader.resolve_group([Consensus(i).encode_local(True, ALL) for i in range(16)])
        columns[0] = leader.encode_local(True, ALL, proposal=24)
        for peer in self.peers:
            self.assertEqual(peer.resolve_group(columns).reason, "late")
        self.assertEqual(self.step().cores, 20)
