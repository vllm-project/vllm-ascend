#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens


class DCPManager:
    """Partition NPU host sequence lengths for DCP drafts."""

    def __init__(
        self,
        dcp_world_size: int,
        dcp_rank: int,
        vllm_config: VllmConfig,
    ) -> None:
        self.dcp_world_size = dcp_world_size
        self.dcp_world_rank = dcp_rank
        self.vllm_config = vllm_config

    def prepare_dcp_local_seq_lens_cpu(self, seq_lens_cpu: torch.Tensor) -> torch.Tensor:
        """Partition the supplied global CPU lengths for this DCP rank."""
        return get_dcp_local_seq_lens(
            seq_lens_cpu,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_world_rank,
            cp_kv_cache_interleave_size=self.vllm_config.parallel_config.cp_kv_cache_interleave_size,
        )
