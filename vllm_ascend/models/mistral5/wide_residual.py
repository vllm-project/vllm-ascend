# SPDX-License-Identifier: Apache-2.0
import torch
import torch.distributed as dist
from vllm import envs
from vllm.distributed import get_tp_group
from vllm.models.mistral.mistral5.nvidia.wide_residual import (  # type: ignore[import-not-found]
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
    """Shard eligible Nano prefill updates and use the Ascend readout."""

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = _try_flash_readout(hidden_states, self.read_logit, self.num_residuals)
        return super().read(hidden_states) if output is None else output

    def write_and_read(self, hidden_states, update, extra_update, reads, *, reduce_update=False):
        # Smaller BF16 ReduceScatter results differed from AllReduce. Keep
        # the normal AllReduce for decode and non-validated prefill sizes.
        rows, width = update.shape
        if not reduce_update or rows not in (2048, 4096) or envs.VLLM_BATCH_INVARIANT:
            return super().write_and_read(hidden_states, update, extra_update, reads, reduce_update=reduce_update)

        tp = get_tp_group()
        local_rows = rows // tp.world_size
        start = tp.rank_in_group * local_rows
        # The first write receives replicated streams. Subsequent layers
        # retain only the local token shard until the model's final read.
        if hidden_states.shape[0] == rows:
            hidden_states = hidden_states.narrow(0, start, local_rows)
        if extra_update is not None:
            extra_update = extra_update.narrow(0, start, local_rows)
        local = update.new_empty((local_rows, width))
        dist.reduce_scatter_tensor(local, update.contiguous(), group=tp.device_group)
        streams, outputs = super().write_and_read(hidden_states, local, extra_update, reads)
        gathered = []
        for normed, _ in outputs:
            full = update.new_empty((rows, width))
            dist.all_gather_into_tensor(full, normed.contiguous(), group=tp.device_group)
            gathered.append((full, full))
        return streams, tuple(gathered)
