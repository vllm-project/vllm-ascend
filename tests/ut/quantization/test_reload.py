# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import unittest
from types import SimpleNamespace

import torch
from vllm.model_executor.model_loader.reload.direct import record_checkpoint_layout

from vllm_ascend.quantization.reload import WeightPreservationPolicy, WeightReloadGroup, validate_weight_preservation


class TestWeightPreservation(unittest.TestCase):
    def test_reload_mode_and_draft_namespace(self):
        model = torch.nn.Module()
        layer = model.proj = torch.nn.Linear(4, 4, bias=False)
        layer.weight_scale = torch.nn.Parameter(torch.ones(4))
        layer._weight_reload_group = WeightReloadGroup(
            ("weight", "weight_scale"),
            direct=WeightPreservationPolicy.FORBID_PRESERVATION,
            layerwise=WeightPreservationPolicy.ALLOW_WHOLE_GROUP_ONLY,
        )
        patterns = ["draft.*.weight_scale"]
        config = SimpleNamespace(model_config=SimpleNamespace(sleep_preserve_parameter_names=patterns))
        validate_weight_preservation(model, config)
        with self.assertRaisesRegex(RuntimeError, "draft.proj.weight_scale"):
            validate_weight_preservation(model, config, is_draft=True)

        # Separate patterns can preserve an entire layer. A live bias makes it partial again.
        patterns.append("draft.proj.weight")
        validate_weight_preservation(model, config, is_draft=True)
        layer.bias = torch.nn.Parameter(torch.ones(4))
        with self.assertRaisesRegex(RuntimeError, "partially preserve"):
            validate_weight_preservation(model, config, is_draft=True)
        patterns[:] = ["draft.*"]
        validate_weight_preservation(model, config, is_draft=True)
        record_checkpoint_layout(model)
        with self.assertRaisesRegex(RuntimeError, "full update"):
            validate_weight_preservation(model, config, is_draft=True)
