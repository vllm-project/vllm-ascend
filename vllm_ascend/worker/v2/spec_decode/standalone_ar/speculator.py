# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_metadata_factory,
    build_attn_metadata_wrapper,
)
from vllm_ascend.worker.v2.spec_decode import is_replicated_draft


class AscendStandaloneARSpeculator(StandaloneARSpeculator):
    def supports_batch_sharded_draft_logits(self) -> bool:
        # NPU draft-logits kernels index the cache by request state.
        return False

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        draft_vllm_config = getattr(self, "_draft_vllm_config", None)
        if (
            is_replicated_draft(self.speculative_config)
            and draft_vllm_config is not None
            and self.vllm_config.parallel_config is not draft_vllm_config.parallel_config
        ):
            # Use the loader's TP=1 config with the worker's own compile cache rank.
            self.vllm_config = copy.copy(self.vllm_config)
            self.vllm_config.parallel_config = draft_vllm_config.parallel_config
        return model

    def _build_attn_metadata(
        self,
        num_reqs: int,
        batch_desc: BatchExecutionDescriptor,
        query_start_loc_np: np.ndarray,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        causal: bool | Mapping[int, bool] = True,
        dcp_local_seq_lens: torch.Tensor | None = None,
        slot_mappings: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        num_tokens = int(query_start_loc_np[-1])
        positions = self.expanded_positions if step == 0 else self.input_buffers.positions
        attn_state = AscendAttentionState.DecodeOnly

        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                positions,
                num_tokens,
                attn_state=attn_state,
                parallel_config=self.vllm_config.parallel_config,
            ),
        ):
            return super()._build_attn_metadata(
                num_reqs,
                batch_desc,
                query_start_loc_np,
                seq_lens_cpu_upper_bound,
                step,
                causal,
                dcp_local_seq_lens,
                slot_mappings,
            )
