# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

from .shape import active_shape
from .spec_decode import LowLatencyDSparkController

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


# Number of required positional arguments after `input_batch` in AscendDSparkSpeculator.propose
# (attn_metadata, last_hidden_states, aux_hidden_states, num_sampled, num_rejected, last_sampled,
# next_prefill_tokens, kv_connector_output, temperature, seeds).
_PROPOSE_REQUIRED_TAIL_ARGS = 10


class SpecializedDSparkSpeculator(AscendDSparkSpeculator):
    @cached_property
    def decode_controller(self):
        return LowLatencyDSparkController(
            self,
            active_shape(),
            vector_cores=torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num,
            entropy_verify=get_ascend_config().rejection_sampler_config.enable_entropy_verify,
        )

    def _prepare_graph_replay(
        self, input_batch, num_graph_reqs, last_hidden_states, aux_hidden_states, num_rejected, dummy_run
    ):
        if (
            self.model_state.draft_ready(input_batch)
            and num_graph_reqs == self.decode_controller.shape.max_reqs
            and self._num_rejected is None
            and not dummy_run
        ):
            return
        return super()._prepare_graph_replay(
            input_batch, num_graph_reqs, last_hidden_states, aux_hidden_states, num_rejected, dummy_run
        )

    def _prepare_graph_forward(self, num_reqs, attn_metadata):
        if not self.decode_controller.try_prepare_graph_forward(num_reqs, attn_metadata):
            return super()._prepare_graph_forward(num_reqs, attn_metadata)

    def _run_model(
        self, num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode=CUDAGraphMode.NONE
    ):
        with self.decode_controller.run_model_scope(num_tokens, cudagraph_runtime_mode):
            return super()._run_model(
                num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
            )

    def _sample_sequential(self, num_reqs, head_hidden):
        if not self.decode_controller.try_sample_sequential(num_reqs, head_hidden):
            return super()._sample_sequential(num_reqs, head_hidden)

    def _build_attn_metadata(
        self,
        num_reqs: int,
        batch_desc: BatchExecutionDescriptor,
        query_start_loc_np: np.ndarray,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        causal: bool | Mapping[int, bool] = True,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        if batch_desc.cg_mode == CUDAGraphMode.FULL and dcp_local_seq_lens is None:
            replay = self.decode_controller.try_replay_metadata(batch_desc, num_reqs, query_start_loc_np, causal)
            if replay is not None:
                return replay
        with self.decode_controller.markov_prep_scope(num_reqs, batch_desc):
            return super()._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                query_start_loc_np=query_start_loc_np,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=step,
                causal=causal,
                dcp_local_seq_lens=dcp_local_seq_lens,
            )

    def propose(self, input_batch, *args, **kwargs):
        # The runner passes control flags by keyword. Leave positional optional
        # arguments to the upstream implementation, including profiling calls.
        if (
            len(args) <= _PROPOSE_REQUIRED_TAIL_ARGS
            and not kwargs.get("dummy_run")
            and not kwargs.get("is_profile")
            and (kwargs.get("num_speculative_tokens") != 0 or self.model_state.force_draft)
        ):
            self.draft_graph_replay_metadata = None
            staged = self.decode_controller.try_staged_replay(input_batch)
            if staged is not None:
                return staged
        return super().propose(input_batch, *args, **kwargs)
