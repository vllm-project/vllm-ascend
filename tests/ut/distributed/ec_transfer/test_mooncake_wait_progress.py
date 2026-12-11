# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only scheduling regressions; also runnable directly without an NPU."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/distributed/ec_transfer/ec_connector/mooncake/progress.py"
SPEC = importlib.util.spec_from_file_location("ec_wait_progress_under_test", SOURCE)
progress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(progress)


class WaitProgressTest(unittest.TestCase):
    def setUp(self):
        self.timeout = patch.object(progress, "get_wait_timeout", return_value=3000)
        self.timeout.start()
        self.addCleanup(self.timeout.stop)

    def setup_engine(self, preload=False):
        consumer = SimpleNamespace(
            _progress_while_waiting=True,
            _preload_while_waiting=preload,
            _drain_push_notifications=Mock(),
            prepare_wait_loads=Mock(return_value=object()),
        )
        engine = SimpleNamespace(
            scheduler=SimpleNamespace(get_ec_connector=lambda: SimpleNamespace(_scheduler=consumer), requests={}),
            model_executor=SimpleNamespace(collective_rpc=Mock()),
        )
        return engine, consumer

    def test_disabled_preserves_original_wait(self):
        engine, consumer = self.setup_engine()
        consumer._progress_while_waiting = False
        original = Mock(return_value="original")
        self.assertEqual(progress.wait_with_ec_progress(engine, object(), original), "original")
        consumer._drain_push_notifications.assert_not_called()

    def test_arrival_consumed_before_model_result(self):
        engine, consumer = self.setup_engine()
        future = SimpleNamespace(poll=Mock(side_effect=[False, False, True]), result=Mock(return_value=17))
        with patch.object(progress.time, "sleep") as sleep:
            self.assertEqual(progress.wait_with_ec_progress(engine, future, Mock()), 17)
        self.assertEqual(consumer._drain_push_notifications.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        consumer.prepare_wait_loads.assert_not_called()

    def test_preload_is_serial_rpc_and_bounded_to_one_inflight(self):
        engine, consumer = self.setup_engine(preload=True)
        pending = SimpleNamespace(done=lambda: False)
        engine.model_executor.collective_rpc.return_value = pending
        future = SimpleNamespace(poll=Mock(side_effect=[False, False, True]), result=lambda: 9)
        with patch.object(progress.time, "sleep"):
            self.assertEqual(progress.wait_with_ec_progress(engine, future, Mock()), 9)
        engine.model_executor.collective_rpc.assert_called_once_with(
            progress.load_encoder_caches, args=(consumer.prepare_wait_loads.return_value,), non_block=True
        )
        self.assertIs(engine._ec_preload_future, pending)

    def test_completed_load_result_keeps_ordered_fallback(self):
        engine, consumer = self.setup_engine()
        engine._ec_preload_future = SimpleNamespace(done=lambda: True, result=lambda: ["ack"])
        future = SimpleNamespace(poll=lambda: True, result=lambda: 0)
        with patch.object(progress, "consume_load_results") as consume:
            progress.wait_with_ec_progress(engine, future, Mock())
        consume.assert_called_once_with(consumer, ["ack"])
        self.assertIsNone(engine._ec_preload_future)

    def test_model_failure_is_not_swallowed(self):
        engine, _ = self.setup_engine()
        future = SimpleNamespace(poll=lambda: True, result=Mock(side_effect=ValueError("model failed")))
        with self.assertRaisesRegex(ValueError, "model failed"):
            progress.wait_with_ec_progress(engine, future, Mock())

    def test_load_failure_is_not_swallowed(self):
        engine, _ = self.setup_engine()
        engine._ec_preload_future = SimpleNamespace(
            done=lambda: True, result=Mock(side_effect=RuntimeError("worker failed"))
        )
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            progress.wait_with_ec_progress(engine, SimpleNamespace(poll=lambda: False), Mock())

    def test_unsupported_executor_fails_explicitly(self):
        engine, _ = self.setup_engine()
        with self.assertRaisesRegex(RuntimeError, "polling MultiprocExecutor"):
            progress.wait_with_ec_progress(engine, object(), Mock())

    def test_missing_model_response_still_times_out(self):
        engine, _ = self.setup_engine()
        future = SimpleNamespace(poll=lambda: False)
        with (
            patch.object(progress.time, "monotonic", side_effect=[0, 3001]),
            self.assertRaisesRegex(TimeoutError, "Model output timed out"),
        ):
            progress.wait_with_ec_progress(engine, future, Mock())

    def test_executor_failure_does_not_spin_forever(self):
        engine, _ = self.setup_engine()
        engine.model_executor.is_failed = True
        with self.assertRaisesRegex(RuntimeError, "Executor failed"):
            progress.wait_with_ec_progress(engine, SimpleNamespace(poll=lambda: False), Mock())

    def test_process_override_retains_input_handling_and_progresses(self):
        engine, consumer = self.setup_engine()
        handled = []

        class Base:
            def _wait_for_output(self, future):
                return future.result()

        class Proc(Base):
            def _wait_for_output(self, future):
                handled.append("original input and abort processing")
                future.poll()
                return future.result()

        core = SimpleNamespace(EngineCore=Base, EngineCoreProc=Proc)
        future = SimpleNamespace(poll=Mock(side_effect=[False, False, True]), result=Mock(return_value=23))
        with patch.dict(sys.modules, {"vllm.v1.engine.core": core}), patch.object(progress.time, "sleep"):
            progress.install_ec_progress_wait()
            installed = Proc._wait_for_output
            progress.install_ec_progress_wait()
            self.assertIs(Proc._wait_for_output, installed)
            self.assertEqual(Proc._wait_for_output(engine, future), 23)
        self.assertEqual(handled, ["original input and abort processing"])
        self.assertEqual(consumer._drain_push_notifications.call_count, 3)

    def test_preload_uses_existing_encoder_cache_without_forward(self):
        cache, metadata = {}, object()
        consumer = SimpleNamespace(
            _is_receiving_rank=True,
            start_load_caches=Mock(),
            build_connector_worker_meta=Mock(return_value="completion"),
        )
        transfer = SimpleNamespace(get_ec_transfer=lambda: SimpleNamespace(_worker=consumer))
        runner = SimpleNamespace(ec_connector=SimpleNamespace(encoder_cache=cache), execute_model=Mock())
        with patch.dict(sys.modules, {"vllm.distributed.ec_transfer": transfer}):
            result = progress.load_encoder_caches(SimpleNamespace(model_runner=runner), metadata)
        self.assertEqual(result, "completion")
        consumer.start_load_caches.assert_called_once_with(metadata, cache)
        runner.execute_model.assert_not_called()

    def test_short_model_wait_progresses_inside_process_poll_window(self):
        engine, consumer = self.setup_engine()

        class Base:
            def _wait_for_output(self, future):
                return future.result()

        class Proc(Base):
            def _wait_for_output(self, future):
                while not future.poll():
                    future.wait_briefly([], 101.0)
                # The model finished before upstream's one-second spin expired.
                self.assert_before_result()
                return future.result()

        engine.assert_before_result = lambda: self.assertEqual(consumer._drain_push_notifications.call_count, 3)
        future = SimpleNamespace(
            poll=Mock(side_effect=[False, False, True, True]),
            wait_briefly=Mock(),
            result=Mock(return_value=7),
        )
        core = SimpleNamespace(EngineCore=Base, EngineCoreProc=Proc)
        with (
            patch.dict(sys.modules, {"vllm.v1.engine.core": core}),
            patch.object(progress.time, "monotonic", return_value=100),
        ):
            progress.install_ec_progress_wait()
            self.assertEqual(Proc._wait_for_output(engine, future), 7)
        self.assertEqual(future.wait_briefly.call_count, 2)
        for args, _ in future.wait_briefly.call_args_list:
            self.assertAlmostEqual(args[1], 100.001)

    def test_non_receiving_stage_does_not_access_model_runner(self):
        transfer = SimpleNamespace(
            get_ec_transfer=lambda: SimpleNamespace(_worker=SimpleNamespace(_is_receiving_rank=False))
        )
        with patch.dict(sys.modules, {"vllm.distributed.ec_transfer": transfer}):
            self.assertIsNone(progress.load_encoder_caches(object(), object()))


if __name__ == "__main__":
    unittest.main()
