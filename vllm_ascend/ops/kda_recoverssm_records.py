# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.models.kimi_k3.nvidia.ops.recoverssm import KDARecoverSSMRecords

from vllm_ascend.ops.triton.kda.recoverssm import allocate_kda_verify_caches

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.kda.block_verify import KDABlockVerifyWorkspace


@dataclass(frozen=True)
class AscendKDARecords(KDARecoverSSMRecords):
    decay_cache: torch.Tensor
    normalized_key_cache: torch.Tensor
    block_workspace: "KDABlockVerifyWorkspace | None" = None

    @classmethod
    def allocate(
        cls,
        max_num_reqs: int,
        num_heads: int,
        spec_query_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        block_workspace: "KDABlockVerifyWorkspace | None" = None,
    ) -> "AscendKDARecords":
        records = KDARecoverSSMRecords.allocate(max_num_reqs, num_heads, spec_query_len, head_dim, dtype, device)
        decay, normalized_key = allocate_kda_verify_caches(records.key_gate)
        return cls(records.correction, records.key_gate, decay, normalized_key, block_workspace=block_workspace)
