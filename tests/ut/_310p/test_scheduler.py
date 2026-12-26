# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend._310p.scheduler import AsyncScheduler310, Scheduler310


class TestColdAdmission(unittest.TestCase):
    def test_cold_split(self):
        for cls in (Scheduler310, AsyncScheduler310):
            for prefix in (False, True):
                with (
                    self.subTest(cls=cls, prefix=prefix),
                    patch.object(Scheduler, "__init__", return_value=None),
                    patch.object(Scheduler, "_mamba_block_aligned_split", return_value=4) as split,
                ):
                    scheduler = object.__new__(cls)
                    scheduler.need_mamba_block_aligned_split = prefix
                    scheduler.has_mamba_layers = True
                    scheduler.num_spec_tokens = 7
                    scheduler.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
                    scheduler.__init__()
                    self.assertTrue(scheduler.need_mamba_block_aligned_split)
                    req = SimpleNamespace(num_tokens=1, num_computed_tokens=0)
                    self.assertEqual(scheduler._mamba_block_aligned_split(req, 8), 1)
                    split.assert_not_called()
                    req.num_tokens = 129
                    self.assertEqual(scheduler._mamba_block_aligned_split(req, 8, 128), 4 if prefix else 8)
                    if prefix:
                        split.assert_called_once_with(req, 8, 128, 0)
