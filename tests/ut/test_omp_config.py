#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from vllm_ascend import omp_config


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class TestCgroupOmpConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.proc_cgroup = self.root / "proc_self_cgroup"
        _write(self.proc_cgroup, "")
        self.patches: list[Any] = [
            patch.object(omp_config, "_PROC_SELF_CGROUP", str(self.proc_cgroup)),
            patch.object(omp_config, "_CGROUP_V2_ROOT", str(self.root / "sys")),
            patch.object(omp_config, "_CGROUP_V1_ROOT", str(self.root / "sys" / "cpu")),
            patch.object(omp_config.OmpConfigState, "auto_configured_threads", None),
            patch.object(omp_config.sys, "platform", "linux"),
            patch.dict(os.environ, {}, clear=False),
        ]
        for p in self.patches:
            p.start()
        os.environ.pop(omp_config.OMP_NUM_THREADS, None)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_v1_quota_records_budget_without_publishing_env(self):
        cg = self.root / "sys" / "cpu,cpuacct" / "kubepods" / "pod1" / "ctr1"
        _write(cg / "cpu.cfs_quota_us", "1600000\n")
        _write(cg / "cpu.cfs_period_us", "100000\n")
        _write(self.proc_cgroup, "1:cpu,cpuacct:/kubepods/pod1/ctr1\n")

        self.assertEqual(omp_config.cgroup_cpu_limit(), 16.0)
        self.assertEqual(omp_config.configure_omp_threads_from_cgroup(), 16)
        self.assertNotIn(omp_config.OMP_NUM_THREADS, os.environ)
        self.assertEqual(omp_config.auto_configured_omp_threads(), 16)

    def test_v2_cpu_max_and_hierarchy_tightest_quota(self):
        parent = self.root / "sys" / "kubepods"
        child = parent / "pod1" / "ctr1"
        _write(parent / "cpu.max", "3200000 100000\n")
        _write(child / "cpu.max", "1600000 100000\n")
        _write(self.proc_cgroup, "0::/kubepods/pod1/ctr1\n")

        self.assertEqual(omp_config.cgroup_cpu_limit(), 16.0)
        self.assertEqual(omp_config.configure_omp_threads_from_cgroup(), 16)
        self.assertNotIn(omp_config.OMP_NUM_THREADS, os.environ)
        self.assertEqual(omp_config.auto_configured_omp_threads(), 16)

    def test_missing_or_unlimited_quota_does_not_modify_env(self):
        cases = {
            "v2_max": (
                "0::/kubepods/pod1/ctr1\n",
                {"kubepods/pod1/ctr1/cpu.max": "max 100000\n"},
            ),
            "v1_unlimited": (
                "1:cpu,cpuacct:/kubepods/pod1/ctr1\n",
                {"cpu,cpuacct/kubepods/pod1/ctr1/cpu.cfs_quota_us": "-1\n"},
            ),
            "v1_missing_period": (
                "1:cpu,cpuacct:/kubepods/pod1/ctr1\n",
                {"cpu,cpuacct/kubepods/pod1/ctr1/cpu.cfs_quota_us": "1600000\n"},
            ),
            "no_files": ("0::/kubepods/pod1/ctr1\n", {}),
        }
        for name, (cgroup_entry, files) in cases.items():
            with self.subTest(name=name):
                _write(self.proc_cgroup, cgroup_entry)
                for rel, content in files.items():
                    _write(self.root / "sys" / rel, content)
                self.assertIsNone(omp_config.configure_omp_threads_from_cgroup())
                self.assertNotIn(omp_config.OMP_NUM_THREADS, os.environ)
                self.assertIsNone(omp_config.auto_configured_omp_threads())

    def test_explicit_omp_num_threads_takes_precedence(self):
        cg = self.root / "sys" / "cpu,cpuacct" / "ctr1"
        _write(cg / "cpu.cfs_quota_us", "1600000\n")
        _write(cg / "cpu.cfs_period_us", "100000\n")
        _write(self.proc_cgroup, "1:cpu,cpuacct:/ctr1\n")
        os.environ[omp_config.OMP_NUM_THREADS] = "4"

        self.assertIsNone(omp_config.configure_omp_threads_from_cgroup())
        self.assertEqual(os.environ[omp_config.OMP_NUM_THREADS], "4")
        self.assertIsNone(omp_config.auto_configured_omp_threads())

    def test_auto_threads_synced_to_loaded_torch(self):
        fake_torch = SimpleNamespace(set_num_threads=MagicMock())
        with (
            patch.object(omp_config.OmpConfigState, "auto_configured_threads", 16),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            omp_config.apply_auto_omp_threads_to_torch()
        fake_torch.set_num_threads.assert_called_once_with(16)

    def test_core_published_omp_threads_not_overridden_in_torch(self):
        """Core's per-worker OMP_NUM_THREADS must not be overwritten by the plugin."""
        cg = self.root / "sys" / "cpu,cpuacct" / "ctr1"
        _write(cg / "cpu.cfs_quota_us", "1600000\n")
        _write(cg / "cpu.cfs_period_us", "100000\n")
        _write(self.proc_cgroup, "1:cpu,cpuacct:/ctr1\n")
        os.environ[omp_config.OMP_NUM_THREADS] = "2"
        os.environ["VLLM_OMP_NUM_THREADS_SET_BY_VLLM"] = "1"
        fake_torch = SimpleNamespace(set_num_threads=MagicMock())

        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertIsNone(omp_config.configure_omp_threads_from_cgroup())
            self.assertIsNone(omp_config.auto_configured_omp_threads())
            omp_config.apply_auto_omp_threads_to_torch()
        fake_torch.set_num_threads.assert_not_called()
        self.assertEqual(os.environ[omp_config.OMP_NUM_THREADS], "2")

    def test_explicit_omp_threads_not_overridden_in_torch(self):
        fake_torch = SimpleNamespace(set_num_threads=MagicMock())
        os.environ[omp_config.OMP_NUM_THREADS] = "4"
        with (
            patch.object(omp_config.OmpConfigState, "auto_configured_threads", 16),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            omp_config.apply_auto_omp_threads_to_torch()
        fake_torch.set_num_threads.assert_not_called()
