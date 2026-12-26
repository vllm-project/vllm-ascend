# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.models.kimi_k3.nvidia.ops.recoverssm import KDARecoverSSMRecords

from vllm_ascend.ops.triton.kda.recoverssm import allocate_kda_verify_caches

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace


@dataclass(frozen=True)
class AscendKDARecords(KDARecoverSSMRecords):
    decay_cache: torch.Tensor
    normalized_key_cache: torch.Tensor
    chunked_workspace: "KDAChunkedVerifyWorkspace | None" = None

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
        verify_dtype: torch.dtype = torch.bfloat16,
        chunked_workspace: "KDAChunkedVerifyWorkspace | None" = None,
    ) -> "AscendKDARecords":
        records = KDARecoverSSMRecords.allocate(max_num_reqs, num_heads, spec_query_len, head_dim, dtype, device)
        decay, normalized_key = allocate_kda_verify_caches(records.key_gate, dtype=verify_dtype)
        return cls(records.correction, records.key_gate, decay, normalized_key, chunked_workspace=chunked_workspace)
