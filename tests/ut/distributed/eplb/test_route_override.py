#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Unit tests for the route override measurement hook (CPU only)."""

import json
import os
import tempfile
import unittest

import torch

from vllm_ascend.distributed.eplb.lplb import route_override

ENV_VAR = "VLLM_ASCEND_ROUTE_OVERRIDE"
LAYER = "model.layers.3.mlp"


class TestRouteOverride(unittest.TestCase):
    def setUp(self):
        route_override.reset_state()
        self._old_env = os.environ.get(ENV_VAR)
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg_path = os.path.join(self._tmp.name, "route_override.json")
        os.environ[ENV_VAR] = self.cfg_path

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = self._old_env
        self._tmp.cleanup()
        route_override.reset_state()

    def write_cfg(self, **kw):
        cfg = {"share": 1.0, "period_steps": 0, "seed": 7, "hot_experts": [[17, 33]]}
        cfg.update(kw)
        with open(self.cfg_path, "w") as f:
            json.dump(cfg, f)
        route_override.reset_state()  # pretend the stat throttle window has passed

    def test_disabled_without_env(self):
        os.environ.pop(ENV_VAR)
        route_override.reset_state()
        ids = torch.tensor([[1, 2], [3, 4]])
        self.assertFalse(route_override.active())
        out = route_override.apply(ids, LAYER)
        self.assertTrue(torch.equal(out, ids))

    def test_disabled_when_share_zero(self):
        self.write_cfg(share=0.0)
        self.assertFalse(route_override.active())

    def test_invalid_json_disables(self):
        with open(self.cfg_path, "w") as f:
            f.write("{not json")
        route_override.reset_state()
        self.assertFalse(route_override.active())

    def test_layer_index(self):
        self.assertEqual(route_override.override_layer_index("model.layers.11.mlp"), 11)
        self.assertEqual(route_override.override_layer_index("mlp.gate"), -1)

    def test_rotation(self):
        cfg = {"hot_experts": [[17, 33, 5, 48]], "period_steps": 2}
        self.assertEqual(route_override.hot_expert_for(cfg, 0, 0), 17)
        self.assertEqual(route_override.hot_expert_for(cfg, 0, 1), 17)
        self.assertEqual(route_override.hot_expert_for(cfg, 0, 2), 33)
        self.assertEqual(route_override.hot_expert_for(cfg, 0, 8), 17)  # wraps
        self.assertEqual(route_override.hot_expert_for(cfg, 0, 9), 17)  # wraps to row head
        cfg0 = {"hot_experts": [[17, 33]], "period_steps": 0}
        self.assertEqual(route_override.hot_expert_for(cfg0, 0, 5), 17)

    def test_layer_index_from_row(self):
        self.write_cfg(hot_experts=[[17, 33]])
        cfg = route_override._load()
        self.assertEqual(route_override.hot_expert_for(cfg, 1, 0), 17)  # row 0 reused

    def test_phase_counts_per_layer(self):
        self.write_cfg()
        route_override._load()
        self.assertEqual(route_override.next_phase(LAYER), 0)
        self.assertEqual(route_override.next_phase(LAYER), 1)
        self.assertEqual(route_override.next_phase("model.layers.4.mlp"), 0)

    def test_apply_forces_all_when_share_one(self):
        self.write_cfg(share=1.0)
        ids = torch.tensor([[1, 2], [17, 3], [4, 5]])
        out = route_override.apply(ids, LAYER)
        # rows without the hot expert become [17, x]; the row already containing
        # 17 is kept (ids must stay unique)
        self.assertEqual(out[0].tolist(), [17, 2])
        self.assertEqual(out[1].tolist(), [17, 3])
        self.assertEqual(out[2].tolist(), [17, 5])
        self.assertTrue(torch.equal(ids, torch.tensor([[1, 2], [17, 3], [4, 5]])))

    def test_apply_share_fraction_and_determinism(self):
        self.write_cfg(share=0.5, seed=7)
        torch.manual_seed(0)
        ids = torch.randint(0, 64, (4096, 6), dtype=torch.int32)
        ids[:, 0] = 0
        out1 = route_override.apply(ids, LAYER)
        share = (out1[:, 0] == 17).float().mean().item()
        self.assertGreater(share, 0.4)
        self.assertLess(share, 0.6)
        route_override.reset_state()
        out2 = route_override.apply(ids, LAYER)
        self.assertTrue(torch.equal(out1, out2))  # same phase -> same pattern
        route_override.reset_state()
        route_override._state["phase"][LAYER] = 1
        out3 = route_override.apply(ids, LAYER)
        self.assertFalse(torch.equal(out1, out3))  # next phase -> new stream

    def test_apply_untouched_when_layer_unknown(self):
        self.write_cfg()
        ids = torch.tensor([[1, 2]])
        self.assertTrue(torch.equal(route_override.apply(ids, "mlp.gate"), ids))

    def test_hot_reload_picks_up_mtime(self):
        self.write_cfg(share=1.0)
        ids = torch.tensor([[1, 2]])
        out_a = route_override.apply(ids, LAYER)
        route_override.reset_state()
        self.write_cfg(hot_experts=[[9, 8]])
        out_b = route_override.apply(ids, LAYER)
        self.assertEqual(out_a[0, 0].item(), 17)
        self.assertEqual(out_b[0, 0].item(), 9)


if __name__ == "__main__":
    unittest.main()
