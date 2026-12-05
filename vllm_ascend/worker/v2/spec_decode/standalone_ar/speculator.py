# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.worker.v2.attn_utils import (
    build_attn_metadata_factory,
    build_attn_metadata_wrapper,
)
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendAutoRegressiveGraphMixin,
    torch_gather_wrapper,
)


class AscendStandaloneARSpeculator(AscendAutoRegressiveGraphMixin, StandaloneARSpeculator):
    # Expanded prefill already appends +1 correction token at step 0, so
    # decode step `s` (>= 1) sees `seq_len + 1 + s`.
    _decode_seq_len_step_offset: int = 1

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self._init_ascend_ar_state(device)
        self._prefill_attn_metadata: dict[str, Any] | None = None

    def capture(self, specialize_spec_tokens: bool = False) -> None:
        self.last_token_indices.zero_()
        # Reset indices to zeros to prevent stale values from prior dummy runs
        # from causing out-of-bounds indexing during capture.
        self.idx_mapping.zero_()
        self.current_draft_step.zero_()

        assert self.prefill_cudagraph_manager is not None
        if self.prefill_cudagraph_manager.use_breakable_cg:
            self.prefill_cudagraph_manager.init_breakable_cg_runner(self.model)

        input_buffers, attn_groups = self._prefill_capture_inputs()
        self.on_prefill_begin(self.max_num_reqs)
        with build_attn_metadata_wrapper():
            self.prefill_cudagraph_manager.capture(
                self._prefill,
                self.model_state,
                input_buffers,
                self.block_tables,
                attn_groups,
                self.kv_cache_config,
                progress_bar_desc="Capturing prefill CUDA graphs",
                slot_mappings_buffer=self._prefill_capture_slot_mappings(),
                specialize_spec_tokens=specialize_spec_tokens,
            )
        self.on_prefill_end(self.max_num_reqs)

        if self.num_speculative_steps == 1:
            return

        assert self.decode_cudagraph_manager is not None
        self.on_multi_step_decode_begin(self.max_num_reqs)
        with build_attn_metadata_wrapper():
            self.decode_cudagraph_manager.capture(
                self._multi_step_decode,
                self.model_state,
                self.input_buffers,
                self.block_tables,
                self.attn_groups,
                self.kv_cache_config,
                progress_bar_desc="Capturing decode CUDA graphs",
                specialize_spec_tokens=specialize_spec_tokens,
            )
        self.on_multi_step_decode_end(self.max_num_reqs)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        self.input_batch = input_batch
        with build_attn_metadata_wrapper(), torch_gather_wrapper():
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )

    def _get_draft_prefill_attn_metadata_for_graph(self) -> dict[str, Any]:
        return self._prefill_attn_metadata or {}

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
        parallel_config = getattr(self, "draft_vllm_config", self.vllm_config).parallel_config

        with (
            build_attn_metadata_wrapper(),
            build_attn_metadata_factory(
                positions,
                num_tokens,
                self.draft_is_prefilling[:num_reqs],
                attn_state=attn_state,
                parallel_config=parallel_config,
            ),
        ):
            attn_metadata = super()._build_attn_metadata(
                num_reqs,
                batch_desc,
                query_start_loc_np,
                seq_lens_cpu_upper_bound,
                step,
                causal,
                dcp_local_seq_lens,
                slot_mappings,
            )

        if step == 0:
            self._prefill_attn_metadata = attn_metadata
        elif attn_metadata is not None and hasattr(next(iter(attn_metadata.values()), None), "seq_lens_cpu"):
            self._update_decode_attn_metadata(attn_metadata, step, num_reqs)
        return attn_metadata
