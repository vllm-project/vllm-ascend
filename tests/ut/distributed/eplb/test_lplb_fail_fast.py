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
"""LPLB fail-fast 门禁单元测试（show1126f 教训：融合档 100% 运行期回退、
仅计数器无日志、自检没看计数器 → 门禁全绿）。

- _on_kernel_fallback：计数、首次告警（此后仅计数）、fail_fast 重抛
- 启动期：fail_fast=true 时 lplb_npu 扩展/solve_fused 算子缺失直接拒绝启动
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from vllm_ascend.distributed.eplb.lplb import planner as planner_mod
from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner


def _cfg(**overrides) -> SimpleNamespace:
    base = dict(
        lplb_min_tokens=0,
        lplb_dikin_iters=5,
        lplb_debug=False,
        lplb_use_npu_solve=False,
        lplb_use_npu_count_map=False,
        lplb_use_fused_solve=False,
        lplb_refine_from=1,
        lplb_use_relief_solve=False,
        lplb_relief_passes=3,
        lplb_fail_fast=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestOnKernelFallback(unittest.TestCase):
    def setUp(self):
        self.planner = LplbPlanner(_cfg())
        logger_patch = mock.patch.object(planner_mod.logger, "warning")
        self.warning_mock = logger_patch.start()
        self.addCleanup(logger_patch.stop)

    def _raise_inside_except(self):
        try:
            raise ValueError("内核异常")
        except ValueError:
            self.planner._on_kernel_fallback("npu_solve_error")

    def test_counts_and_warns_once(self):
        self._raise_inside_except()
        self._raise_inside_except()
        self._raise_inside_except()
        self.assertEqual(self.planner.gate_reject["npu_solve_error"], 3)
        warned_calls = [
            c for c in self.warning_mock.call_args_list if "npu_solve_error" in str(c)
        ]
        self.assertEqual(len(warned_calls), 1, "同原因只打首次告警，避免回退风暴刷屏")

    def test_distinct_reasons_warn_independently(self):
        self._raise_inside_except()
        try:
            raise RuntimeError("map 异常")
        except RuntimeError:
            self.planner._on_kernel_fallback("npu_map_error")
        self.assertEqual(
            self.planner.gate_reject, {"npu_solve_error": 1, "npu_map_error": 1}
        )
        self.assertEqual(self.warning_mock.call_count, 2)

    def test_fail_fast_reraises_active_exception(self):
        planner = LplbPlanner(_cfg(lplb_fail_fast=True))
        with self.assertRaises(ValueError):
            try:
                raise ValueError("内核异常")
            except ValueError:
                planner._on_kernel_fallback("npu_fused_error")
        # 重抛前仍完成计数与首次告警（观测先于失败）
        self.assertEqual(planner.gate_reject["npu_fused_error"], 1)


class TestFailFastStartup(unittest.TestCase):
    """fail_fast=true 时内核/算子缺失必须在启动期拒绝，不静默降级。"""

    def test_missing_extension_rejected(self):
        with mock.patch.object(planner_mod, "kernel_available", lambda: False):
            with self.assertRaises(RuntimeError):
                LplbPlanner(_cfg(lplb_use_npu_solve=True, lplb_fail_fast=True))

    def test_missing_extension_falls_back_without_fail_fast(self):
        with mock.patch.object(planner_mod, "kernel_available", lambda: False):
            planner = LplbPlanner(_cfg(lplb_use_npu_solve=True))
            self.assertFalse(planner.use_npu_solve, "默认保持回退韧性")

    def test_missing_fused_op_rejected(self):
        # 五参 schema 的 solve 算子存在（走完 refine_from 探测），但无 solve_fused
        fake_solve = SimpleNamespace(
            default=SimpleNamespace(_schema=SimpleNamespace(arguments=[1] * 5))
        )
        fake_ops = SimpleNamespace(solve=fake_solve)
        with mock.patch.object(planner_mod, "kernel_available", lambda: True), \
             mock.patch.object(planner_mod.torch.ops, "lplb_npu", fake_ops, create=True):
            with self.assertRaises(RuntimeError):
                LplbPlanner(_cfg(lplb_use_npu_solve=True, lplb_use_fused_solve=True, lplb_fail_fast=True))


if __name__ == "__main__":
    unittest.main()
