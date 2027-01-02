#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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

from contextlib import suppress
from typing import Any

import torch_npu
from vllm.config import ProfilerConfig
from vllm.profiler.wrapper import WorkerProfiler

from vllm_ascend.ascend_config import get_ascend_config


class TorchNPUProfilerWrapper(WorkerProfiler):
    """Subclass of vLLM ``WorkerProfiler`` that wires in ``torch_npu.profiler``."""

    def __init__(self, profiler_config: ProfilerConfig, trace_name: str) -> None:
        super().__init__(profiler_config)
        if profiler_config.profiler != "torch":
            raise RuntimeError(f"Unrecognized profiler: {profiler_config.profiler}")
        if not profiler_config.torch_profiler_dir:
            raise RuntimeError("torch_profiler_dir cannot be empty.")
        msmonitor_use_daemon = False
        with_op_stack = False
        data_simplification = True
        with suppress(RuntimeError):
            ascend_config = get_ascend_config()
            msmonitor_use_daemon = ascend_config.msmonitor_use_daemon
            with_op_stack = ascend_config.torch_npu_profiler_with_stack
            data_simplification = ascend_config.torch_npu_profiler_data_simplification
        if msmonitor_use_daemon:
            raise RuntimeError(
                "additional_config.msmonitor_use_daemon and torch profiler cannot be enabled at the same time."
            )
        self._profiler_config = profiler_config
        self._trace_name = trace_name
        self._default_with_stack = bool(profiler_config.torch_profiler_with_stack and with_op_stack)
        self._with_stack_override: bool | None = None
        self._default_data_simplification = bool(data_simplification)
        self._data_simplification_override: bool | None = None
        self.profiler: Any = None

    def set_output_name(self, worker_name: str) -> None:
        if not self._active:
            self._trace_name = worker_name

    def set_profiler_kwargs(self, profiler_kwargs: dict | None) -> None:
        # An accepted session is active even before its delayed start.
        if self._active:
            return
        if profiler_kwargs is None:
            self._with_stack_override = None
            self._data_simplification_override = None
            return
        if "with_stack" in profiler_kwargs:
            with_stack = profiler_kwargs["with_stack"]
            if not isinstance(with_stack, bool):
                raise ValueError("profiler_kwargs.with_stack must be a boolean.")
            self._with_stack_override = with_stack
        else:
            self._with_stack_override = None
        if "data_simplification" in profiler_kwargs:
            data_simplification = profiler_kwargs["data_simplification"]
            if not isinstance(data_simplification, bool):
                raise ValueError("profiler_kwargs.data_simplification must be a boolean.")
            self._data_simplification_override = data_simplification
        else:
            self._data_simplification_override = None

    def _create_profiler(self, with_stack: bool, data_simplification: bool = True) -> Any:
        profiler_config = self._profiler_config
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            export_type=torch_npu.profiler.ExportType.Text,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            msprof_tx=False,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            op_attr=False,
            data_simplification=data_simplification,
            record_op_args=False,
            gc_detect_threshold=None,
        )

        return torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            with_stack=with_stack,
            profile_memory=profiler_config.torch_profiler_with_memory,
            # Preserve the mapping from the vLLM flag to Ascend module hierarchy collection.
            with_modules=profiler_config.torch_profiler_with_stack,
            experimental_config=experimental_config,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                profiler_config.torch_profiler_dir,
                worker_name=self._trace_name,
            ),
        )

    def _start(self) -> None:
        with_stack = self._with_stack_override
        self._with_stack_override = None
        data_simplification = self._data_simplification_override
        self._data_simplification_override = None
        profiler = self._create_profiler(
            self._default_with_stack if with_stack is None else with_stack,
            self._default_data_simplification if data_simplification is None else data_simplification,
        )
        try:
            profiler.start()
        except Exception:
            with suppress(Exception):
                profiler.stop()
            raise
        self.profiler = profiler

    def _call_start(self) -> None:
        if self._delay_iters:
            # The worker step logs start failures and continues inference.
            super()._call_start()
            if not self.is_running:
                self.stop()
            return
        try:
            self._start()
        except Exception:
            # For an immediate start, let the engine report the failure to the caller.
            self._active = False
            raise
        self._running = True

    def _stop(self) -> None:
        profiler = self.profiler
        self.profiler = None
        if profiler is not None:
            profiler.stop()

    def stop(self) -> None:
        super().stop()
        # A delayed session may be stopped before _start consumes its override.
        self._with_stack_override = None
        self._data_simplification_override = None

    def _profiler_step(self) -> bool:
        return True
