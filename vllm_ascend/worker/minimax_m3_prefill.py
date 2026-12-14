# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.distributed.parallel_state import get_pp_group
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.worker.worker import NPUWorker


class MiniMaxM3PrefillWorker(NPUWorker):
    """Overlap one pipeline send with the next MiniMax M3 prefill forward."""

    def load_model(self) -> None:
        super().load_model()
        self._send_buffers: dict[str, torch.Tensor] | None = None
        if get_pp_group().is_last_rank or not self.vllm_config.scheduler_config.async_scheduling:
            return
        model = getattr(self.model_runner.get_model(), "model", None)
        if getattr(model, "pp_sharded", False):
            self._send_buffers = {}

    def _forward_with_pp(self, scheduler_output: SchedulerOutput):
        if self._send_buffers is None or not scheduler_output.total_num_scheduled_tokens:
            return super()._forward_with_pp(scheduler_output)

        try:
            output = self._receive_and_forward(scheduler_output)
        finally:
            self._wait_for_pp_send()
        if not isinstance(output, IntermediateTensors):
            return output

        # Auxiliary states may alias the next receive. Only send private, contiguous copies.
        staged = output.tensors.copy()
        with torch.inference_mode():
            for key, tensor in output.tensors.items():
                if not isinstance(tensor, torch.Tensor):
                    continue
                slot = self._send_buffers.get(key)
                if (
                    not isinstance(slot, torch.Tensor)
                    or slot.shape != tensor.shape
                    or slot.dtype != tensor.dtype
                    or slot.device != tensor.device
                ):
                    slot = torch.empty_like(tensor, memory_format=torch.contiguous_format)
                staged[key] = slot.copy_(tensor)
        self._send_buffers = staged
        return IntermediateTensors(staged)
