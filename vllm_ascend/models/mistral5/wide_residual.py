# SPDX-License-Identifier: Apache-2.0
import torch
from vllm import envs
from vllm.models.mistral.mistral5.nvidia.wide_residual import (  # type: ignore[import-not-found]
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
)

from vllm_ascend.device.device_config import is_950

_FLASH_HIDDEN_SIZE = 5632
_MIN_BMM_ROWS = 64


def _try_flash_readout(
    hidden_states: torch.Tensor, read_logit: torch.Tensor, num_residuals: int
) -> torch.Tensor | None:
    if (
        hidden_states.ndim != 2
        or hidden_states.shape[0] < _MIN_BMM_ROWS
        or num_residuals != 3
        or hidden_states.shape[-1] != num_residuals * _FLASH_HIDDEN_SIZE
        or hidden_states.device.type != "npu"
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or envs.VLLM_BATCH_INVARIANT
        or not is_950()
    ):
        return None

    residuals = hidden_states.unflatten(-1, (num_residuals, _FLASH_HIDDEN_SIZE))
    factors = torch.sigmoid(read_logit.float()).to(residuals.dtype)
    weights = factors.view(1, num_residuals, 1).expand(residuals.shape[0], -1, -1)
    # Contract the same three BF16 streams as a batched matrix-vector product.
    return torch.bmm(residuals.transpose(1, 2), weights).squeeze(-1)


class AscendWideResidualReadout(WideResidualReadout):
    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = _try_flash_readout(hidden_states, self.read_logit, self.num_residuals)
        return super().read(hidden_states) if output is None else output


class AscendWideResidualConnection(WideResidualConnection):
    """Keep upstream residual writes and use the Ascend readout."""

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = _try_flash_readout(hidden_states, self.read_logit, self.num_residuals)
        return super().read(hidden_states) if output is None else output

    def write_and_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        reads: tuple[WideRead, ...],
        *,
        reduce_update: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        if (
            reduce_update
            or envs.VLLM_BATCH_INVARIANT
            or hidden_states.device.type != "npu"
            or hidden_states.dtype not in (torch.bfloat16, torch.float32)
            or update.dtype != torch.bfloat16
            or self.num_residuals != 3
            or not 1 <= len(reads) <= 2
            or not all(read.norm.weight.dtype == torch.bfloat16 for read in reads)
            or not is_950()
        ):
            return super().write_and_read(
                hidden_states, update, extra_update, reads, reduce_update=reduce_update
            )

        args = [
            (read.readout.read_logit, read.norm.weight, read.norm.variance_epsilon, True, False)
            for read in reads
        ]
        streams, *outputs = torch.ops.vllm.mistral5_fused_wide_write_read_rms_norm(
            hidden_states,
            update,
            extra_update,
            self.write_logit,
            self.retention_logit,
            self.max_forget,
            *args[0],
            *(args[1] if len(args) == 2 else (None, None, 0.0, False, False)),
        )
        return streams, tuple((outputs[i * 3], outputs[i * 3]) for i in range(len(reads)))
