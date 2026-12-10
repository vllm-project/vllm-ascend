# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from vllm_ascend.ops.fused_moe import moe_comm_method


class TestMoECommMethodCache(TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(moe_comm_method._MoECommMethods, {}, clear=True))
        for name in ("AllGatherCommImpl", "AlltoAllCommImpl", "MC2CommImpl", "FusedMC2CommImpl"):
            self.stack.enter_context(
                patch.object(
                    moe_comm_method,
                    name,
                    side_effect=lambda config: SimpleNamespace(
                        token_dispatcher=SimpleNamespace(top_k=config.experts_per_token),
                    ),
                )
            )

    def make_config(self, top_k=8, ep_size=1, num_experts=256, num_local_experts=256):
        return SimpleNamespace(
            experts_per_token=top_k,
            ep_size=ep_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
        )

    def test_target_and_draft_keep_their_own_dispatchers(self):
        for ep_size in (1, 2):
            for first_k, second_k in ((8, 4), (4, 8)):
                with self.subTest(ep_size=ep_size, first_k=first_k):
                    moe_comm_method._MoECommMethods.clear()
                    first = self.make_config(first_k, ep_size)
                    second = self.make_config(second_k, ep_size)
                    moe_comm_method.setup_moe_comm_method(first)
                    original = {comm_type: method for (comm_type, _), method in moe_comm_method._MoECommMethods.items()}
                    moe_comm_method.setup_moe_comm_method(second)
                    for comm_type, first_method in original.items():
                        second_method = moe_comm_method.get_moe_comm_method(comm_type, second)
                        self.assertIs(moe_comm_method.get_moe_comm_method(comm_type, first), first_method)
                        self.assertIsNot(second_method, first_method)
                        self.assertEqual(first_method.token_dispatcher.top_k, first_k)
                        self.assertEqual(second_method.token_dispatcher.top_k, second_k)

    def test_equivalent_config_looks_up_existing_method(self):
        config = self.make_config()
        moe_comm_method.setup_moe_comm_method(config)
        for (comm_type, _), method in moe_comm_method._MoECommMethods.items():
            self.assertIs(moe_comm_method.get_moe_comm_method(comm_type, self.make_config()), method)

    def test_expert_counts_still_isolate_methods(self):
        config = self.make_config()
        moe_comm_method.setup_moe_comm_method(config)
        for comm_type, _ in moe_comm_method._MoECommMethods:
            for other in (self.make_config(num_experts=128), self.make_config(num_local_experts=128)):
                self.assertIsNone(moe_comm_method.get_moe_comm_method(comm_type, other))

    def test_missing_config_does_not_return_a_configured_method(self):
        moe_comm_method.setup_moe_comm_method(self.make_config())
        for comm_type, _ in moe_comm_method._MoECommMethods:
            self.assertIsNone(moe_comm_method.get_moe_comm_method(comm_type))
