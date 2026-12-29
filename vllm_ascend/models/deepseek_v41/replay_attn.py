# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata

from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Pass each request's first valid window KV position to V4.1 SWA builders."""

    def __init__(self, replay_start: torch.Tensor) -> None:
        self.replay_start = replay_start

    def get_extra_attn_kwargs(self, attn_metadata_builder: Any, num_reqs: int) -> dict[str, Any]:
        # DSpark also builds SWA metadata with the generic V4.1 builder.
        if isinstance(attn_metadata_builder, AscendDSAV41MetadataBuilder) and isinstance(
            attn_metadata_builder.kv_cache_spec, AscendSlidingWindowMLASpec
        ):
            return {"replay_start": self.replay_start[:num_reqs]}
        return {}
