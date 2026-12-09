# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/input_batch.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState


class _MambaPrefillCheckpointFields(TypedDict, total=False):
    mamba_prefill_checkpoints: dict[int, dict[int, tuple[int, int]]] | None


def mamba_prefill_checkpoint_fields(
    scheduler_output: SchedulerOutput, req_ids: Sequence[str]
) -> _MambaPrefillCheckpointFields:
    if vllm_version_is("0.34.0"):
        return {}
    checkpoints = align_mamba_prefill_checkpoints(scheduler_output.mamba_prefill_checkpoints, req_ids)
    return {"mamba_prefill_checkpoints": checkpoints}


def prepare_cp_batch_req_state(batch_state: "BatchReqState | None") -> "BatchReqState | None":
    """Classify a single real prompt token before CP dispatch and partitioning.

    Every attention backend consumes the resulting execution mask. A computed
    prefix or a complete prompt makes the one-token query eligible; the first
    token of a longer uncached prompt remains prefill. Existing-prefix chunks
    need not be the final prompt chunk. Keep lifecycle flags intact and exclude
    speculative lookahead slots from the real prompt-token count.
    """
    if batch_state is None or not batch_state.has_prefill:
        return batch_state

    num_prompt_tokens = batch_state.num_scheduled_tokens
    num_draft_tokens = getattr(batch_state, "num_draft_tokens_np", None)
    if num_draft_tokens is not None:
        num_prompt_tokens = num_prompt_tokens - num_draft_tokens
    has_computed_prefix = batch_state.num_computed_prefill_tokens_np > 0
    is_complete_prompt = num_prompt_tokens == batch_state.prefill_len_np
    prefill_runs_as_decode = (
        batch_state.is_prefilling_np & (num_prompt_tokens == 1) & (has_computed_prefix | is_complete_prompt)
    )
    if not prefill_runs_as_decode.any():
        return batch_state
    if batch_state.prefill_runs_as_decode_np is not None:
        prefill_runs_as_decode |= batch_state.prefill_runs_as_decode_np
    return batch_state._replace(
        prefill_runs_as_decode_np=prefill_runs_as_decode,
        decode_graph_eligible=bool((prefill_runs_as_decode | ~batch_state.is_prefilling_np).all()),
    )


class AscendInputBuffers(InputBuffers):
    """Input buffers for Ascend NPUs."""

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        device: torch.device,
    ):
        super().__init__(
            max_num_reqs,
            max_num_tokens,
            device,
        )
        del self.query_start_loc

        # NOTE: For FULL mode we change +1 to +2 to reserve extra space for padding.
        # See _pad_query_start_loc_for_fia.
        self.query_start_loc: torch.Tensor = torch.zeros(
            max_num_reqs + 2,
            dtype=torch.int32,
            device=device,
        )

        # Create seq_lens_cpu and seq_lens_np.
        # npu's attention backend still needs seq_lens on CPU side.
        self.seq_lens_cpu: torch.Tensor = torch.zeros(
            max_num_reqs,
            dtype=torch.int32,
            device="cpu",
        )
        # seq_len_np and seq_lens_cpu share the same memory.
        # define seq_lens_np for easier calculation with numpy.
        self.seq_lens_np: np.ndarray = self.seq_lens_cpu.numpy()

        # Logical query token count, scoped to _dummy_run before graph padding.
        # None keeps the default layout for other dummy/capture paths.
        self.dummy_num_tokens: int | None = None


@dataclass
class AscendInputBatch(InputBatch):
    """Input batch for Ascend NPUs."""

    # Create seq_lens_np.
    # npu's attention backend still needs seq_lens on CPU side.
    # InputBatch gained max_query_len default field,
    # requiring the child's first field to also have a default.
    seq_lens_np: np.ndarray = None  # type: ignore[assignment, no-redef]
    # attn_state is used to build attention metadata.
    attn_state: AscendAttentionState | None = None
    is_dummy: bool = False

    @classmethod
    def make_dummy(
        cls,
        num_reqs: int,
        num_tokens: int,
        input_buffers: AscendInputBuffers,
        max_query_len: int | None = None,
        is_padding: bool = True,
        uniform_token_count: int | None = None,
    ) -> "AscendInputBatch":
        """Override the make_dummy method to calculate seq_lens_np."""
        # The incoming count includes graph padding. Save it for the model input
        # views below, while building query metadata from the original scheduled
        # count used for DP synchronization. Only _dummy_run supplies that override.
        # TODO: Remove this workaround once upstream dummy-batch preparation
        # preserves logical query lengths separately from graph padding.
        num_tokens_after_padding = num_tokens
        if input_buffers.dummy_num_tokens is not None:
            # PIECEWISE pads model inputs without adding scheduled queries.
            num_tokens = input_buffers.dummy_num_tokens
            assert num_tokens <= num_tokens_after_padding
        input_batch = InputBatch.make_dummy(
            num_reqs,
            num_tokens,
            input_buffers,
            max_query_len=max_query_len,
            is_padding=is_padding,
            **({} if vllm_version_is("0.34.0") else {"uniform_token_count": uniform_token_count}),
        )
        if num_tokens_after_padding != num_tokens:
            input_batch.num_tokens_after_padding = num_tokens_after_padding
            input_buffers.input_ids[num_tokens:num_tokens_after_padding].zero_()
            input_buffers.positions[num_tokens:num_tokens_after_padding].zero_()
            input_buffers.is_padding[num_tokens:num_tokens_after_padding].fill_(True)
            input_batch.input_ids = input_buffers.input_ids[:num_tokens_after_padding]
            input_batch.positions = input_buffers.positions[:num_tokens_after_padding]
            input_batch.is_padding = input_buffers.is_padding[:num_tokens_after_padding]
        # Main can reduce the number of active rows to preserve the uniform
        # query length. Use the upstream schedule and zero the padded rows.
        input_buffers.seq_lens_np[: input_batch.num_reqs] = input_batch.num_scheduled_tokens
        input_buffers.seq_lens_np[input_batch.num_reqs :] = 0
        seq_lens_np = input_buffers.seq_lens_np[: input_batch.num_reqs_after_padding]
        update_cos_sin(input_batch.positions)
        base_fields = {field.name: getattr(input_batch, field.name) for field in fields(InputBatch)}
        return cls(
            **base_fields,
            seq_lens_np=seq_lens_np,
            attn_state=AscendAttentionState.DecodeOnly,
            is_dummy=True,
        )
