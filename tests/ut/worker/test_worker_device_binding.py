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
import io
import os
from types import SimpleNamespace
from unittest.mock import patch

from tests.ut.base import TestBase
from vllm_ascend.worker.worker import NPUWorker

WORKER_MODULE = "vllm_ascend.worker.worker"


class TestNPUWorkerDeviceBinding(TestBase):
    def setUp(self):
        self.worker = NPUWorker.__new__(NPUWorker)
        self.worker.rank = 2
        self.worker.local_rank = 2
        self.worker.device = "npu:2"
        self.worker._clean_shutdown = True
        self.worker._unclean_exit_reporter_armed = False
        self.worker.vllm_config = SimpleNamespace(watchdog_config=SimpleNamespace(dump_on_termination=False))
        self.current_platform = self.mock_worker_attribute("current_platform")
        self.logger = self.mock_worker_attribute("logger")
        self.get_watch_dog = self.mock_worker_attribute("get_watch_dog")

    def mock_worker_attribute(self, name):
        patcher = patch(f"{WORKER_MODULE}.{name}")
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_describe_worker_device_reports_full_binding(self):
        self.current_platform.device_id_to_physical_device_id.return_value = 10
        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "8,9,10,11,12,13,14,15"}):
            desc = self.worker._describe_worker_device()
        self.current_platform.device_id_to_physical_device_id.assert_called_once_with(2)
        self.assertIn("global_rank=2", desc)
        self.assertIn("local_rank=2", desc)
        self.assertIn("device=npu:2", desc)
        self.assertIn("physical_npu=10", desc)
        self.assertIn("ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15", desc)

    def test_describe_worker_device_skips_physical_npu_when_mapping_is_none(self):
        self.current_platform.device_id_to_physical_device_id.return_value = None
        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}):
            desc = self.worker._describe_worker_device()
        self.assertIn("global_rank=2", desc)
        self.assertNotIn("physical_npu=", desc)

    def test_describe_worker_device_survives_mapping_failure(self):
        self.current_platform.device_id_to_physical_device_id.side_effect = RuntimeError("CANN lookup failed")
        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}):
            desc = self.worker._describe_worker_device()
        self.assertIn("global_rank=2", desc)
        self.assertNotIn("physical_npu=", desc)

    def test_report_unclean_exit_warns_when_shutdown_was_skipped(self):
        self.worker._clean_shutdown = False
        with (
            patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}),
            patch.object(self.worker, "_describe_worker_device", return_value="global_rank=2 device=npu:2"),
        ):
            self.worker._report_unclean_exit()
        self.logger.warning.assert_called_once()
        fmt, desc = self.logger.warning.call_args.args
        self.assertIn("abnormal exit", fmt)
        self.assertEqual(desc, "global_rank=2 device=npu:2")
        self.get_watch_dog.return_value.handle_failure.assert_not_called()

    def test_report_unclean_exit_dumps_stack_when_dump_on_termination_enabled(self):
        self.worker._clean_shutdown = False
        self.worker.vllm_config.watchdog_config.dump_on_termination = True
        with (
            patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}),
            patch.object(self.worker, "_describe_worker_device", return_value="global_rank=2 device=npu:2"),
        ):
            self.worker._report_unclean_exit()
        self.get_watch_dog.return_value.handle_failure.assert_called_once_with("abnormal exit without shutdown()")
        self.logger.warning.assert_called_once()

    def test_report_unclean_exit_skips_stack_dump_when_dump_on_termination_disabled(self):
        self.worker._clean_shutdown = False
        with (
            patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0"}),
            patch.object(self.worker, "_describe_worker_device", return_value="global_rank=2 device=npu:2"),
        ):
            self.worker._report_unclean_exit()
        self.get_watch_dog.return_value.handle_failure.assert_not_called()

    def test_report_unclean_exit_is_silent_after_clean_shutdown(self):
        self.worker._clean_shutdown = True
        self.worker.vllm_config.watchdog_config.dump_on_termination = True
        self.worker._report_unclean_exit()
        self.logger.warning.assert_not_called()
        self.get_watch_dog.return_value.handle_failure.assert_not_called()

    def test_report_unclean_exit_swallows_teardown_failures(self):
        self.worker._clean_shutdown = False
        self.worker.vllm_config.watchdog_config.dump_on_termination = True
        self.get_watch_dog.return_value.handle_failure.side_effect = RuntimeError("watchdog is gone")
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.worker._report_unclean_exit()
        self.get_watch_dog.return_value.handle_failure.assert_called_once()
        # The binding line is emitted before the watchdog dump, so a teardown
        # failure in handle_failure must not swallow it.
        self.logger.warning.assert_called_once()
        self.assertIn("failed to report unclean exit", stderr.getvalue())

    def test_disarm_unclean_exit_reporter_unregisters_handler(self):
        self.worker._unclean_exit_reporter_armed = True
        with patch(f"{WORKER_MODULE}.atexit") as atexit:
            self.worker._disarm_unclean_exit_reporter()
        atexit.unregister.assert_called_once_with(self.worker._report_unclean_exit)
        self.assertFalse(self.worker._unclean_exit_reporter_armed)

    def test_disarm_unclean_exit_reporter_is_noop_when_not_armed(self):
        self.worker._unclean_exit_reporter_armed = False
        with patch(f"{WORKER_MODULE}.atexit") as atexit:
            self.worker._disarm_unclean_exit_reporter()
        atexit.unregister.assert_not_called()
        self.assertFalse(self.worker._unclean_exit_reporter_armed)

    def test_disarm_unclean_exit_reporter_is_idempotent(self):
        self.worker._unclean_exit_reporter_armed = True
        with patch(f"{WORKER_MODULE}.atexit") as atexit:
            self.worker._disarm_unclean_exit_reporter()
            self.worker._disarm_unclean_exit_reporter()
        atexit.unregister.assert_called_once()
