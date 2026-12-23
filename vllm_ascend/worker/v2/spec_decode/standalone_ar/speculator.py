# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.quantization.mx_scale_policy import mx_quant_scale_policy_context
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_metadata_factory,
    build_attn_metadata_wrapper,
)


class AscendStandaloneARSpeculator(StandaloneARSpeculator):
    def supports_batch_sharded_draft_logits(self) -> bool:
        # NPU draft-logits kernels index the cache by request state.
        return False

    @torch.inference_mode()
    def _run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        cudagraph_manager: Any = None,
    ) -> torch.Tensor:
        draft_config = getattr(self, "_draft_vllm_config", None)
        if draft_config is None:
            return super()._run_model(
                input_ids,
                positions,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                cudagraph_manager,
            )
        # Upstream builds the forward context with self.vllm_config (target).
        # Scope MX scale policy resolution to the standalone draft config.
        with mx_quant_scale_policy_context(draft_config):
            return super()._run_model(
                input_ids,
                positions,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                cudagraph_manager,
            )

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
