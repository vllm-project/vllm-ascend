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
"""计时打点测试（2026-11-21）：

- host 端到端（零同步、常开）：debug 关闭也有数；早退调用同样计数；
  与 debug 同步计时互不污染。
- debug 同步口径四段拆分：count/ar/solve/map 逐段连续，和 = total；
  AR 未执行时 ar 段 ≈ 分支判断开销。
"""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner


def _small_placement():
    """4 rank / 8 逻辑专家 / 每 rank 3 槽（与 test_lplb._small_case 同构）。"""
    rank_slots = [
        [0, 1, 4],
        [2, 3, 4],
        [4, 5, 0],
        [6, 7, 2],
    ]
    n_logical = 8
    m = torch.full((len(rank_slots), n_logical), -1, dtype=torch.int64)
    for r, slots in enumerate(rank_slots):
        for s, e in enumerate(slots):
            m[r, e] = s
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return m, log2phy


class _TimingBase(unittest.TestCase):
    def _make_planner(self, debug: bool) -> LplbPlanner:
        cfg = SimpleNamespace(lplb_min_tokens=0, lplb_dikin_iters=5, lplb_debug=debug)
        planner = LplbPlanner(cfg)
        planner.device = torch.device("cpu")
        planner.solve_count = torch.zeros((), dtype=torch.int64)
        planner.avail_fail_count = torch.zeros((), dtype=torch.int64)
        global_map, log2phy = _small_placement()
        planner.update_layer_tables(0, global_map, log2phy)
        return planner

    @staticmethod
    def _batch() -> torch.Tensor:
        g = torch.Generator().manual_seed(20261121)
        return torch.randint(0, 8, (64, 8), generator=g)


class TestHostTimingAlwaysOn(_TimingBase):
    """零同步 host 包裹：非 debug 形态（生产口径）也有数。"""

    def test_counts_calls_without_debug(self):
        p = self._make_planner(debug=False)
        self.assertEqual(p._host_n, 0)
        out = p.redirect(0, self._batch(), False, None)
        self.assertIsNotNone(out)
        p.redirect(0, self._batch(), False, None)
        p.redirect(99, self._batch(), False, None)  # 早退（无表）同样计数
        self.assertEqual(p._host_n, 3)
        self.assertGreater(p._host_sum_ms, 0.0)
        self.assertGreater(p._host_max_ms, 0.0)
        # debug 关闭：同步口径不计数、不被 host 计时污染
        self.assertEqual(p._time_n, 0)
        self.assertEqual(sum(p._time_sum.values()), 0.0)

    def test_metrics_exposure(self):
        p = self._make_planner(debug=False)
        for _ in range(3):
            p.redirect(0, self._batch(), False, None)
        m = p.metrics()
        self.assertEqual(m["host_calls"], 3)
        self.assertGreater(m["avg_host_ms"], 0.0)
        self.assertGreater(m["max_host_ms"], 0.0)
        self.assertIn("avg_ar_ms", m)  # AR 独立段已暴露
        self.assertEqual(m["timed_calls"], 0)


class TestDebugSegmentSplit(_TimingBase):
    """debug 同步口径：count/ar/solve/map 四段连续，和 = total。"""

    def test_segments_sum_to_total_without_ar(self):
        p = self._make_planner(debug=True)
        p.redirect(0, self._batch(), need_all_reduce=False, ep_group=None)
        self.assertEqual(p._time_n, 1)
        s = p._time_sum
        self.assertEqual(set(s), {"count", "ar", "solve", "map", "total"})
        seg_sum = s["count"] + s["ar"] + s["solve"] + s["map"]
        self.assertAlmostEqual(seg_sum, s["total"], delta=max(1e-6, s["total"] * 1e-6))
        # 未执行 AR：ar 段仅为分支判断开销（µs 级）
        self.assertLess(s["ar"], 0.1)

    def test_exception_still_counts_host(self):
        """_redirect_impl 抛异常时 host 计数不丢（finally 语义）。"""
        p = self._make_planner(debug=False)

        def _boom(*args, **kwargs):
            raise RuntimeError("injected")

        p._redirect_impl = _boom
        with self.assertRaises(RuntimeError):
            p.redirect(0, self._batch(), False, None)
        self.assertEqual(p._host_n, 1)


if __name__ == "__main__":
    unittest.main()
