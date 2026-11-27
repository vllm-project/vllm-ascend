# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step GS32 status checked after native MRV2 output copies complete."""

from threading import Event

import torch
from vllm.distributed import get_tp_group
from vllm.v1.outputs import AsyncModelRunnerOutput


class QuantizationValidityState:
    """A failed asynchronous check also rejects subsequent in-flight outputs."""

    def __init__(self):
        self.failed = Event()

    def check(self):
        if self.failed.is_set():
            raise RuntimeError("Quantized expert forward failed validity checks.")


class AsyncQuantizationValidity(AsyncModelRunnerOutput):
    def __init__(self, validity, main_stream, copy_stream, state):
        self.state = state
        state.check()
        # This reduction creates an independent snapshot on the main stream,
        # before the next forward can zero/rewrite the graph's stable views.
        # DP1 only (GS32 already requires PP1): TP covers every expert rank.
        # Non-reply ranks may never have their AsyncOutput.get_output called.
        self.failed_device = get_tp_group().all_reduce((~validity.all()).to(torch.int32).reshape(1))
        self.failed_cpu = torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True)
        self.copy_stream = copy_stream
        with torch.npu.stream(copy_stream):
            copy_stream.wait_stream(main_stream)
            self.failed_cpu.copy_(self.failed_device, non_blocking=True)
            # A non-reply rank may discard its output before the copy finishes.
            self.failed_device.record_stream(copy_stream)

    def _check_completed_copy(self):
        # The caller has completed the native copy event or fallback stream.
        if self.failed_cpu.item():
            self.state.failed.set()
        self.state.check()

    def wrap_output(self, output):
        if isinstance(output, AsyncModelRunnerOutput):
            self.output = output
            # Preserve worker timing attachment to the original runner output.
            self.model_runner_output = output.model_runner_output
            return self
        # Unusual no-output/synchronous paths must not lose the final check.
        self.copy_stream.synchronize()
        self._check_completed_copy()
        return output

    def get_output(self):
        self.state.check()
        # Native AsyncOutput.get_output waits for its copy event. The status
        # copy was queued on that same stream before the native output copies,
        # so no second event or synchronization is needed for this snapshot.
        output = self.output.get_output()
        self._check_completed_copy()
        return output
