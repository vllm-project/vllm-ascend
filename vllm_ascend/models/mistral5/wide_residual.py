# SPDX-License-Identifier: Apache-2.0
import torch
from vllm import envs
from vllm.models.mistral.mistral5.nvidia.wide_residual import (  # type: ignore[import-not-found]
    WideResidualConnection,
    WideResidualReadout,
)

from vllm_ascend.device.device_config import is_950

_FLASH_HIDDEN_SIZE = 5632
_MIN_BMM_ROWS = 64


class AscendWideResidualReadout(WideResidualReadout):
    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.ndim != 2
            or hidden_states.shape[0] < _MIN_BMM_ROWS
            or self.num_residuals != 3
            or hidden_states.shape[-1] != self.num_residuals * _FLASH_HIDDEN_SIZE
            or hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or envs.VLLM_BATCH_INVARIANT
            or not is_950()
        ):
            return super().read(hidden_states)

        residuals = hidden_states.unflatten(-1, (self.num_residuals, _FLASH_HIDDEN_SIZE))
        factors = torch.sigmoid(self.read_logit.float()).to(residuals.dtype)
        weights = factors.view(1, self.num_residuals, 1).expand(residuals.shape[0], -1, -1)
        # Contract the same three BF16 streams as a batched matrix-vector product.
        return torch.bmm(residuals.transpose(1, 2), weights).squeeze(-1)


class AscendWideResidualConnection(WideResidualConnection, AscendWideResidualReadout):
    """Keep upstream residual writes and use the Ascend readout."""
