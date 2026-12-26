# SPDX-License-Identifier: Apache-2.0
import torch
from vllm import envs
from vllm.models.mistral.mistral5.nvidia.wide_residual import WideResidualConnection  # type: ignore[import-not-found]
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950


class AscendWideResidualConnection(WideResidualConnection):
    """Fuse the retained stream and shared update for Mistral 5 prefill."""

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        if (
            not HAS_TRITON
            or self.num_residuals != 3
            or update.ndim != 2
            or update.shape[0] < 64
            or update.shape[1] not in (3072, 5632)
            or hidden_states.shape != (update.shape[0], 3 * update.shape[1])
            or hidden_states.device.type != "npu"
            or update.device != hidden_states.device
            or hidden_states.dtype != torch.bfloat16
            or update.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or not update.is_contiguous()
            or envs.VLLM_BATCH_INVARIANT
            or not is_950()
        ):
            return super().write(hidden_states, update)

        from vllm_ascend.ops.triton.mistral.wide_residual import wide_residual_write

        write = 2 * torch.sigmoid(self.write_logit.float())
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        return wide_residual_write(hidden_states, update, retention.bfloat16(), write.bfloat16())
