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
"""LPLB fail-fast gate unit tests.

Motivation: a kernel tier once degraded on 100% of its runtime calls
with only a counter as evidence and no log line, and the verification
gate still showed green.  Hence:
- _on_kernel_fallback: count, warn once per reason (afterwards only
  counted, no warning storm), re-raise under fail_fast
- startup: with fail_fast=true a missing extension or a missing arm
  operator must abort the launch instead of silently degrading every
  layer to static binding
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from vllm_ascend.distributed.eplb.lplb import planner as planner_mod
from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner


def _cfg(**overrides) -> SimpleNamespace:
    base = dict(
        lplb_min_tokens=0,
        lplb_debug=False,
        lplb_fail_fast=False,
        lplb_route_solver="gj",
        lplb_max_dup=4,
        lplb_relief_passes=3,
        lplb_refine_from=1,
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
            raise ValueError("kernel error")
        except ValueError:
            self.planner._on_kernel_fallback("npu_solve_error")

    def test_counts_and_warns_once(self):
        for _ in range(3):
            self._raise_inside_except()
        self.assertEqual(self.planner.gate_reject["npu_solve_error"], 3)
        warned_calls = [c for c in self.warning_mock.call_args_list if "npu_solve_error" in str(c)]
        self.assertEqual(len(warned_calls), 1, "one first-occurrence warning per reason, no fallback storm")

    def test_distinct_reasons_warn_independently(self):
        self._raise_inside_except()
        try:
            raise RuntimeError("map error")
        except RuntimeError:
            self.planner._on_kernel_fallback("npu_map_error")
        self.assertEqual(self.planner.gate_reject, {"npu_solve_error": 1, "npu_map_error": 1})
        self.assertEqual(self.warning_mock.call_count, 2)

    def test_fail_fast_reraises_active_exception(self):
        planner = LplbPlanner(_cfg(lplb_fail_fast=True))
        with self.assertRaises(ValueError):
            try:
                raise ValueError("kernel error")
            except ValueError:
                planner._on_kernel_fallback("npu_fused_error")
        # counting and the first warning still happen before the re-raise
        # (observability precedes failure)
        self.assertEqual(planner.gate_reject["npu_fused_error"], 1)


class TestFailFastStartup(unittest.TestCase):
    """With fail_fast=true, missing kernels must abort at startup."""

    def test_missing_extension_rejected(self):
        with mock.patch.object(planner_mod, "kernel_available", lambda: False), self.assertRaises(RuntimeError):
            LplbPlanner(_cfg(lplb_fail_fast=True))

    def test_missing_extension_falls_back_without_fail_fast(self):
        # production keeps the fallback resilience: warn and keep every
        # layer on static binding
        with mock.patch.object(planner_mod, "kernel_available", lambda: False):
            planner = LplbPlanner(_cfg())
            self.assertFalse(planner._kernels_ready)

    def test_missing_relief_op_rejected(self):
        # the extension is registered but the relief-arm operator is not
        # (e.g. an older build): relief + fail_fast must abort
        fake_ops = SimpleNamespace(lplb_route=object(), lplb_solve=object(), lplb_count_idx=object())
        with (
            mock.patch.object(planner_mod, "kernel_available", lambda: True),
            mock.patch.object(planner_mod.torch, "ops", SimpleNamespace(_C_ascend=fake_ops)),
            self.assertRaises(RuntimeError),
        ):
            LplbPlanner(_cfg(lplb_route_solver="relief", lplb_fail_fast=True))

    def test_missing_route_op_rejected(self):
        # same for the gj arm without lplb_route
        fake_ops = SimpleNamespace(lplb_solve=object(), lplb_count_idx=object())
        with (
            mock.patch.object(planner_mod, "kernel_available", lambda: True),
            mock.patch.object(planner_mod.torch, "ops", SimpleNamespace(_C_ascend=fake_ops)),
            self.assertRaises(RuntimeError),
        ):
            LplbPlanner(_cfg(lplb_route_solver="gj", lplb_fail_fast=True))

    def test_missing_arm_op_warns_without_fail_fast(self):
        fake_ops = SimpleNamespace(lplb_solve=object(), lplb_count_idx=object())
        with (
            mock.patch.object(planner_mod, "kernel_available", lambda: True),
            mock.patch.object(planner_mod.torch, "ops", SimpleNamespace(_C_ascend=fake_ops)),
        ):
            planner = LplbPlanner(_cfg(lplb_route_solver="gj"))
            self.assertFalse(planner._has_route)


if __name__ == "__main__":
    unittest.main()
