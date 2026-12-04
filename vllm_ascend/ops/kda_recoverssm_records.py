# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from vllm.models.kimi_k3.nvidia.ops.recoverssm import KDARecoverSSMRecords

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.kda.recoverssm import allocate_kda_verify_caches

if TYPE_CHECKING:
    from vllm_ascend.ops.tilelang.kda_recoverssm import KDAParallelVerify


@dataclass(frozen=True)
class AscendKDARecords(KDARecoverSSMRecords):
    decay_cache: torch.Tensor | None
    normalized_key_cache: torch.Tensor | None
    parallel_verify: "KDAParallelVerify | None" = None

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
        enable_parallel_verify: bool = False,
    ) -> "AscendKDARecords":
        records = KDARecoverSSMRecords.allocate(max_num_reqs, num_heads, spec_query_len, head_dim, dtype, device)
        decay, normalized_key = allocate_kda_verify_caches(records.key_gate)
        parallel_verify = None
        if (
            enable_parallel_verify
            and torch.device(device).type == "npu"
            and is_950()
            and HAS_TILELANG
            and find_spec("tilelang.ascend") is not None
            and head_dim == 128
            and spec_query_len in (4, 8)
            and dtype == torch.bfloat16
        ):
            from vllm_ascend.ops.tilelang.kda_recoverssm import KDAParallelVerify

            parallel_verify = KDAParallelVerify(max_num_reqs, num_heads, spec_query_len, device)
        return cls(records.correction, records.key_gate, decay, normalized_key, parallel_verify)
