# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from vllm_ascend.worker.v2.av_policy import Budget, DecodePolicy, Prices, joint_choice


class Event:
    ready = False
    time: float

    def record(self):
        self.ready = False

    def query(self):
        return self.ready

    def elapsed_time(self, other):
        assert self.ready and other.ready
        return other.time - self.time


class TestDecodePolicy(TestCase):
    def test_delayed_samples_and_shadow_budget(self):
        drafts = np.array([3, 3])
        batch = SimpleNamespace(
            num_scheduled_tokens=drafts + 1,
            num_draft_tokens_np=drafts,
            has_prefill=False,
            idx_mapping_np=np.array([1, 0]),
            num_tokens=8,
        )
        manager = SimpleNamespace(
            cost_tables=(np.ones(3), np.full(9, 8.0)),
            num_speculative_steps=3,
            _max_total_logits=8,
            _stale_idx=0,
            _stale_confidences=[SimpleNamespace(np=np.full((2, 3), 0.8))],
            req_states=SimpleNamespace(num_computed_tokens_np=np.full(2, 2048)),
        )
        policy = DecodePolicy(SimpleNamespace(cost_mode="shadow"), [4, 8], Event)
        events = []
        for q in [4, 8] * 8:
            plan = policy.plan(manager, batch)
            self.assertEqual(plan.k, 6)
            policy.start(8, q)
            end = 9 if q == 4 else 28
            for event, time in zip(policy.active, (0, 8, end, end + 1)):
                event.time = time
            events.extend(policy.active)
            policy.finish()
            if len(events) == 32:
                self.assertIsNone(policy.plan(manager, batch).online_k)
                for event in events:
                    event.ready = True
                events.clear()
        plan = policy.plan(manager, batch)
        self.assertEqual((plan.k, plan.online_k), (6, 2))
        policy.config.cost_mode = "online"
        self.assertEqual(policy.plan(manager, batch).k, 2)
        manager.req_states.num_computed_tokens_np.fill(4096)
        self.assertIsNone(policy.plan(manager, batch).online_k)
        batch.has_prefill = True
        self.assertIsNone(policy.plan(manager, batch))

    def test_joint_graph_accounts_for_peer_time_and_local_logit_cap(self):
        # Our rank cannot use more than four logits. The other rank can use
        # eight, but G8 costs twice as much and yields only one extra token.
        plan = Budget(2, np.array([2, 2.5, 3]), Prices(np.array([4, 6]), np.ones(3)), 2, True)

        def exchange(tensor):
            if tensor.ndim == 2:
                tensor[1] = torch.tensor([2, 1, 8])
            else:
                tensor[1] = torch.tensor([[4, 8], [3, 4], [5, 10]])

        self.assertEqual(joint_choice(plan, np.array([4, 8]), 0, 2, exchange), 4)
        plan.prices.forward[0] = 9
        self.assertIsNone(joint_choice(plan, np.array([4, 8]), 0, 2, exchange))

    def test_veto_prevents_mismatched_curve_exchange(self):
        plan = Budget(2, np.array([2, 3]), Prices(np.array([4, 6]), np.ones(2)), 1, True)
        for peer in ([0, 0, 0], [1, 1, 4], [2, 0, 4], [2, 1, 3]):
            with self.subTest(peer=peer):

                def exchange(tensor, peer=peer):
                    self.assertEqual(tensor.ndim, 2)
                    tensor[1] = torch.tensor(peer)

                self.assertIsNone(joint_choice(plan, np.array([4, 8]), 0, 2, exchange))
