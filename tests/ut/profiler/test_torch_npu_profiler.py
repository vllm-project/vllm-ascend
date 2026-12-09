from unittest.mock import MagicMock, patch

from vllm.config import ProfilerConfig

from tests.ut.base import TestBase


class TestTorchNPUProfilerWrapper(TestBase):
    def test_start_creates_a_fresh_profiler_for_each_session(self):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        first, second = MagicMock(), MagicMock()

        with patch.object(TorchNPUProfilerWrapper, "_create_profiler", side_effect=[first, second]) as mock_create:
            wrapper = TorchNPUProfilerWrapper(profiler_config, "dp0_pp0_tp0_dcp0_ep0_rank0")
            mock_create.assert_not_called()
            wrapper.start()
            self.assertIs(wrapper.profiler, first)
            wrapper.stop()
            self.assertIsNone(wrapper.profiler)
            wrapper.start()
            self.assertIs(wrapper.profiler, second)
            wrapper.stop()

    def test_start_stop_delegate_to_underlying_profiler(self):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        mock_profiler = MagicMock()

        with patch.object(TorchNPUProfilerWrapper, "_create_profiler", return_value=mock_profiler):
            wrapper = TorchNPUProfilerWrapper(profiler_config, "trace_name")
            wrapper.start()
            wrapper.stop()

        mock_profiler.start.assert_called_once()
        mock_profiler.stop.assert_called_once()

    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler._ExperimentalConfig", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.profile", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.tensorboard_trace_handler", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ExportType", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ProfilerLevel", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.AiCMetrics", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ProfilerActivity", create=True)
    def test_create_profiler_enabled(
        self,
        mock_profiler_activity,
        mock_aic_metrics,
        mock_profiler_level,
        mock_export_type,
        mock_trace_handler,
        mock_profile,
        mock_experimental_config,
        mock_get_ascend_config,
    ):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        mock_get_ascend_config.side_effect = RuntimeError("Ascend config is not initialized")

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
            torch_profiler_with_stack=True,
            torch_profiler_with_memory=True,
        )

        mock_export_type.Text = "Text"
        mock_profiler_level.Level1 = "Level1"
        mock_aic_metrics.PipeUtilization = "PipeUtilization"
        mock_profiler_activity.CPU = "CPU"
        mock_profiler_activity.NPU = "NPU"

        mock_trace_handler_instance = MagicMock()
        mock_trace_handler.return_value = mock_trace_handler_instance
        mock_profiler_instance = MagicMock()
        mock_profile.return_value = mock_profiler_instance

        wrapper = TorchNPUProfilerWrapper(
            profiler_config,
            "warmup_dp0_pp0_tp0_dcp0_ep0_rank0",
        )
        wrapper.start()

        mock_experimental_config.assert_called_once()
        config_kwargs = mock_experimental_config.call_args.kwargs
        expected_config = {
            "export_type": "Text",
            "profiler_level": "Level1",
            "msprof_tx": False,
            "aic_metrics": "PipeUtilization",
            "l2_cache": False,
            "op_attr": False,
            "data_simplification": True,
            "record_op_args": False,
            "gc_detect_threshold": None,
        }
        for key, expected_value in expected_config.items():
            self.assertEqual(config_kwargs[key], expected_value)

        mock_trace_handler.assert_called_once_with(
            profiler_config.torch_profiler_dir,
            worker_name="warmup_dp0_pp0_tp0_dcp0_ep0_rank0",
        )

        mock_profile.assert_called_once()
        profile_kwargs = mock_profile.call_args.kwargs
        self.assertEqual(profile_kwargs["activities"], ["CPU", "NPU"])
        self.assertTrue(profile_kwargs["profile_memory"])
        self.assertEqual(profile_kwargs["with_modules"], True)
        self.assertIs(profile_kwargs["with_stack"], False)
        self.assertEqual(profile_kwargs["on_trace_ready"], mock_trace_handler_instance)
        self.assertIs(wrapper.profiler, mock_profiler_instance)
        wrapper.stop()

    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler._ExperimentalConfig", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.profile", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.tensorboard_trace_handler", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ExportType", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ProfilerLevel", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.AiCMetrics", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ProfilerActivity", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    def test_create_profiler_op_stack_is_opt_in(
        self,
        mock_get_ascend_config,
        mock_profiler_activity,
        mock_aic_metrics,
        mock_profiler_level,
        mock_export_type,
        mock_trace_handler,
        mock_profile,
        mock_experimental_config,
    ):
        """torch_npu's with_stack needs both the profiler flag and the Ascend opt-in."""
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        # (torch_profiler_with_stack, torch_npu_profiler_with_stack) -> (with_modules, with_stack)
        cases = [
            (True, False, True, False),
            (True, True, True, True),
            (False, True, False, False),
            (False, False, False, False),
        ]
        for profiler_with_stack, ascend_opt_in, expected_modules, expected_stack in cases:
            with self.subTest(profiler_with_stack=profiler_with_stack, ascend_opt_in=ascend_opt_in):
                mock_profile.reset_mock()
                mock_get_ascend_config.return_value = MagicMock(
                    msmonitor_use_daemon=False,
                    torch_npu_profiler_with_stack=ascend_opt_in,
                )
                profiler_config = ProfilerConfig(
                    profiler="torch",
                    torch_profiler_dir="/path/to/traces",
                    torch_profiler_with_stack=profiler_with_stack,
                )

                wrapper = TorchNPUProfilerWrapper(profiler_config, "test_trace")
                wrapper.start()
                wrapper.stop()

                mock_profile.assert_called_once()
                profile_kwargs = mock_profile.call_args.kwargs
                self.assertIs(profile_kwargs["with_modules"], expected_modules)
                self.assertIs(profile_kwargs["with_stack"], expected_stack)

    def test_create_profiler_disabled(self):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = ProfilerConfig(profiler=None, torch_profiler_dir="")

        with self.assertRaises(RuntimeError) as cm:
            TorchNPUProfilerWrapper(profiler_config, "test_trace")

        self.assertIn("Unrecognized profiler: None", str(cm.exception))

    def test_create_profiler_empty_dir(self):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = MagicMock(delay_iterations=0, max_iterations=0)
        profiler_config.profiler = "torch"
        profiler_config.torch_profiler_dir = ""

        with self.assertRaises(RuntimeError) as cm:
            TorchNPUProfilerWrapper(profiler_config, "test_trace")

        self.assertIn("torch_profiler_dir cannot be empty", str(cm.exception))

    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    def test_create_profiler_raises_when_msmonitor_enabled(self, mock_get_ascend_config):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        mock_get_ascend_config.return_value = MagicMock(msmonitor_use_daemon=True)
        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )

        with self.assertRaises(RuntimeError) as cm:
            TorchNPUProfilerWrapper(profiler_config, "test_trace")

        self.assertIn(
            "additional_config.msmonitor_use_daemon and torch profiler cannot be enabled at the same time.",
            str(cm.exception),
        )

    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler._ExperimentalConfig", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.profile", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.tensorboard_trace_handler", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ExportType", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ProfilerLevel", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.AiCMetrics", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler.ProfilerActivity", create=True)
    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    def test_create_profiler_with_msmonitor_disabled(
        self,
        mock_get_ascend_config,
        mock_profiler_activity,
        mock_aic_metrics,
        mock_profiler_level,
        mock_export_type,
        mock_trace_handler,
        mock_profile,
        mock_experimental_config,
    ):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        mock_ascend_config = MagicMock()
        mock_ascend_config.msmonitor_use_daemon = False
        mock_get_ascend_config.return_value = mock_ascend_config

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )
        mock_export_type.Text = "Text"
        mock_profiler_level.Level1 = "Level1"
        mock_aic_metrics.PipeUtilization = "PipeUtilization"
        mock_profiler_activity.CPU = "CPU"
        mock_profiler_activity.NPU = "NPU"
        mock_profile.return_value = MagicMock()

        wrapper = TorchNPUProfilerWrapper(profiler_config, "test_trace")
        wrapper.start()
        wrapper.stop()

        mock_profile.assert_called_once()

    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    def test_create_profiler_config_enables_msmonitor(self, mock_get_ascend_config):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        mock_ascend_config = MagicMock()
        mock_ascend_config.msmonitor_use_daemon = True
        mock_get_ascend_config.return_value = mock_ascend_config
        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )

        with self.assertRaises(RuntimeError) as cm:
            TorchNPUProfilerWrapper(profiler_config, "test_trace")

        self.assertIn(
            "additional_config.msmonitor_use_daemon and torch profiler cannot be enabled at the same time.",
            str(cm.exception),
        )

    def test_profiler_step_returns_true(self):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
        )

        with patch.object(TorchNPUProfilerWrapper, "_create_profiler", return_value=MagicMock()):
            wrapper = TorchNPUProfilerWrapper(profiler_config, "trace_name")

        self.assertTrue(wrapper._profiler_step())

    def test_step_calls_underlying_start_after_delay_iterations(self):
        """Work matches vLLM WorkerProfiler: first N worker steps defer _start."""
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
            delay_iterations=3,
            max_iterations=0,
        )
        mock_profiler = MagicMock()

        with patch.object(TorchNPUProfilerWrapper, "_create_profiler", return_value=mock_profiler):
            wrapper = TorchNPUProfilerWrapper(profiler_config, "trace_name")

            wrapper.start()
            mock_profiler.start.assert_not_called()

            wrapper.step()
            wrapper.step()
            mock_profiler.start.assert_not_called()

            wrapper.step()
            mock_profiler.start.assert_called_once()
            wrapper.stop()

    def test_step_stops_underlying_profiler_after_max_iterations(self):
        """Work matches vLLM WorkerProfiler: stop when recorded steps exceed max_iterations."""
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir="/path/to/traces",
            delay_iterations=0,
            max_iterations=1,
        )
        mock_profiler = MagicMock()

        with patch.object(TorchNPUProfilerWrapper, "_create_profiler", return_value=mock_profiler):
            wrapper = TorchNPUProfilerWrapper(profiler_config, "trace_name")

            wrapper.start()
            mock_profiler.start.assert_called_once()
            mock_profiler.stop.assert_not_called()

            wrapper.step()
            mock_profiler.stop.assert_not_called()

            wrapper.step()
            mock_profiler.stop.assert_called_once()

    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler", create=True)
    def test_session_override_restores_startup_stack_without_changing_modules(self, native, get_ascend_config):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        for modules, default, override in ((True, False, True), (True, True, False), (False, False, True)):
            with self.subTest(modules=modules, default=default, override=override):
                native.profile.reset_mock()
                get_ascend_config.return_value = MagicMock(
                    msmonitor_use_daemon=False,
                    torch_npu_profiler_with_stack=default,
                )
                config = ProfilerConfig(
                    profiler="torch",
                    torch_profiler_dir="/path/to/traces",
                    torch_profiler_with_stack=modules,
                )
                wrapper = TorchNPUProfilerWrapper(config, "trace_name")

                for kwargs in ({"with_stack": override}, None):
                    wrapper.set_profiler_kwargs(kwargs)
                    wrapper.start()
                    wrapper.stop()

                effective = [
                    (call.kwargs["with_stack"], call.kwargs["with_modules"]) for call in native.profile.call_args_list
                ]
                self.assertEqual(effective, [(override, modules), (default, modules)])

    def test_rejected_override_leaves_profiler_inactive(self):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        config = ProfilerConfig(profiler="torch", torch_profiler_dir="/path/to/traces")
        wrapper = TorchNPUProfilerWrapper(config, "trace_name")

        for value in ("false", 0, None):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, r"profiler_kwargs\.with_stack must be a boolean"),
            ):
                wrapper.set_profiler_kwargs({"with_stack": value})
        self.assertFalse(wrapper.is_running)
        self.assertIsNone(wrapper.profiler)

    @patch("vllm.platforms.current_platform")
    def test_executor_checks_with_stack_before_worker_dispatch(self, platform):
        from vllm.v1.executor.abstract import Executor

        platform.device_type = "npu"
        executor = MagicMock(spec=Executor)
        executor.vllm_config = MagicMock()
        executor.vllm_config.parallel_config.worker_cls = "vllm_ascend.worker.worker.NPUWorker"
        with self.assertRaisesRegex(ValueError, r"profiler_kwargs\.with_stack must be a boolean"):
            Executor.profile(executor, profiler_kwargs={"with_stack": "false"})
        executor.collective_rpc.assert_not_called()

        kwargs = {"with_stack": False}
        Executor.profile(executor, profiler_kwargs=kwargs)
        executor.collective_rpc.assert_called_once_with(
            "profile", args=(True, None), kwargs={"profiler_kwargs": kwargs}
        )

    @patch("vllm_ascend.profiler.torch_npu_profiler.get_ascend_config")
    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler", create=True)
    def test_delayed_session_keeps_accepted_override_and_cancels_cleanly(self, native, get_ascend_config):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        get_ascend_config.return_value = MagicMock(msmonitor_use_daemon=False, torch_npu_profiler_with_stack=False)
        config = ProfilerConfig(profiler="torch", torch_profiler_dir="/path/to/traces", delay_iterations=1)
        wrapper = TorchNPUProfilerWrapper(config, "trace_name")

        wrapper.set_profiler_kwargs({"with_stack": True})
        wrapper.start()
        wrapper.set_profiler_kwargs({"with_stack": False})
        wrapper.set_output_name("ignored_duplicate")
        wrapper.start()
        native.profile.assert_not_called()
        wrapper.step()
        self.assertIs(native.profile.call_args.kwargs["with_stack"], True)
        self.assertEqual(native.tensorboard_trace_handler.call_args.kwargs["worker_name"], "trace_name")
        wrapper.stop()

        native.profile.reset_mock()
        wrapper.set_profiler_kwargs({"with_stack": True})
        wrapper.start()
        wrapper.stop()
        native.profile.assert_not_called()
        wrapper.start()
        wrapper.step()
        self.assertIs(native.profile.call_args.kwargs["with_stack"], False)
        wrapper.stop()

    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler", create=True)
    def test_immediate_creation_failure_is_reported_and_can_retry(self, native):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        config = ProfilerConfig(profiler="torch", torch_profiler_dir="/path/to/traces")
        wrapper = TorchNPUProfilerWrapper(config, "trace_name")
        recovered = MagicMock()
        native.profile.side_effect = [RuntimeError("native creation failed"), recovered]

        with self.assertRaisesRegex(RuntimeError, "native creation failed"):
            wrapper.start()
        self.assertIsNone(wrapper.profiler)
        wrapper.start()
        recovered.start.assert_called_once()
        wrapper.stop()

    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler", create=True)
    def test_start_and_stop_failures_release_native_instance(self, native):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        config = ProfilerConfig(profiler="torch", torch_profiler_dir="/path/to/traces")
        wrapper = TorchNPUProfilerWrapper(config, "trace_name")
        start_failure, stop_failure, recovered = MagicMock(), MagicMock(), MagicMock()
        start_failure.start.side_effect = RuntimeError("native start failed")
        stop_failure.stop.side_effect = RuntimeError("native stop failed")
        native.profile.side_effect = [start_failure, stop_failure, recovered]

        with self.assertRaisesRegex(RuntimeError, "native start failed"):
            wrapper.start()
        self.assertIsNone(wrapper.profiler)
        start_failure.stop.assert_called_once()
        wrapper.start()
        wrapper.stop()
        self.assertIsNone(wrapper.profiler)
        self.assertFalse(wrapper.is_running)
        wrapper.start()
        recovered.start.assert_called_once()
        wrapper.stop()

    @patch("vllm_ascend.profiler.torch_npu_profiler.torch_npu.profiler", create=True)
    def test_delayed_creation_failure_allows_new_session_without_stop(self, native):
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        config = ProfilerConfig(profiler="torch", torch_profiler_dir="/path/to/traces", delay_iterations=1)
        wrapper = TorchNPUProfilerWrapper(config, "trace_name")
        recovered = MagicMock()
        native.profile.side_effect = [RuntimeError("native creation failed"), recovered]

        wrapper.set_profiler_kwargs({"with_stack": True})
        wrapper.start()
        wrapper.step()
        self.assertIsNone(wrapper.profiler)
        self.assertFalse(wrapper.is_running)
        wrapper.start()
        wrapper.step()
        recovered.start.assert_called_once()
        self.assertIs(native.profile.call_args.kwargs["with_stack"], False)
        wrapper.stop()
