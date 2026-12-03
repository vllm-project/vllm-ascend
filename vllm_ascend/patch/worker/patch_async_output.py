# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput

from vllm_ascend.worker.sentinel.npu_worker_sentinel import fault_barrier_wrapper


class FaultTolerantAsyncOutput(AsyncModelRunnerOutput):
    """Quarantine the worker if materializing its async output fails."""

    def __init__(self, output: AsyncModelRunnerOutput) -> None:
        self._output = output

    @fault_barrier_wrapper
    def get_output(self) -> ModelRunnerOutput:
        return self._output.get_output()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._output.get_kv_connector_output()

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_output"), name)
