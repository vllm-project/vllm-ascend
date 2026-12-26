# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.qwen4_exp import model


class TestMoeHcFusion(TestCase):
    def setUp(self):
        self.x = torch.randn(3, 8)
        self.pair = (self.x, -self.x)
        self.runner = Mock(spec=model.AscendMoERunner, return_value=self.pair)
        self.original = Mock(return_value=self.x)
        self.mlp = SimpleNamespace(
            forward=self.original, experts=self.runner, replicate_shared_expert=False, is_sequence_parallel=False
        )
        self.layer = SimpleNamespace(mlp=self.mlp, use_hc_sequence_parallel=False, use_sequence_parallel=False)

    def configure(self, enabled=True):
        with patch.object(model, "get_ascend_config") as get_config:
            get_config.return_value.ascend_fusion_config.fuse_moe_hc_add = enabled
            model.configure_moe_hc_fusion([self.layer])

    def test_preserves_original_forward_for_tensor_consumers(self):
        self.configure(enabled=False)
        self.assertIs(self.mlp.forward, self.original)
        self.layer.use_hc_sequence_parallel = True
        self.configure()
        self.assertIs(self.mlp.forward, self.original)
        self.layer.use_hc_sequence_parallel = False
        self.mlp.replicate_shared_expert = True
        self.configure()
        self.assertIs(self.mlp.forward, self.original)
        self.mlp.replicate_shared_expert = False
        self.mlp.experts = Mock()
        self.configure()
        self.assertIs(self.mlp.forward, self.original)

    def test_runner_can_decline_deferral(self):
        self.configure()
        self.assertIs(self.mlp.forward(self.x), self.pair)
        self.assertTrue(self.runner.call_args.kwargs["can_defer_add"])
        self.runner.return_value = self.x.flatten()
        torch.testing.assert_close(self.mlp.forward(self.x), self.x)

    def test_only_local_sp_rows_can_be_deferred(self):
        self.layer.use_hc_sequence_parallel = self.layer.use_sequence_parallel = True
        self.mlp.is_sequence_parallel = True
        self.configure()
        self.assertIs(self.mlp.forward(self.x), self.x)
        self.assertIs(self.mlp.forward(self.x, already_sequence_parallel=True), self.pair)
        self.runner.assert_called_once()
