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
from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints
from vllm.triton_utils import triton
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import (
    fused_tree_spec_prep,
    prepare_tree_decode_inputs,
    prepare_tree_spec_pos_seq_lens,
)
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance, TreeLayout


class _MambaPrefillCheckpointFields(TypedDict, total=False):
    mamba_prefill_checkpoints: dict[int, dict[int, tuple[int, int]]] | None


def mamba_prefill_checkpoint_fields(
    scheduler_output: SchedulerOutput, req_ids: Sequence[str]
) -> _MambaPrefillCheckpointFields:
    checkpoints = align_mamba_prefill_checkpoints(scheduler_output.mamba_prefill_checkpoints, req_ids)
    return {"mamba_prefill_checkpoints": checkpoints}


class AscendInputBuffers(InputBuffers):
    """Input buffers for Ascend NPUs."""

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        device: torch.device,
        use_upstream_inputs: bool = False,
        *,
        tree_enabled: bool = False,
    ):
        super().__init__(
            max_num_reqs,
            max_num_tokens,
            device,
        )
        # Input preparation must use the layout selected at allocation time.
        self.use_upstream_inputs = use_upstream_inputs
        if not use_upstream_inputs:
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

        # Logical (request count, token count), scoped to PIECEWISE dummy execution.
        # None keeps the default layout for other dummy/capture paths.
        self.dummy_batch_shape: tuple[int, int] | None = None
        # Siblings share RoPE positions but keep separate KV slots.
        self.kv_cache_positions = torch.empty_like(self.positions) if tree_enabled else None


@dataclass
class AscendInputBatch(InputBatch):
    """Input batch for Ascend NPUs."""

    # Create seq_lens_np.
    # npu's attention backend still needs seq_lens on CPU side.
    # InputBatch gained max_query_len default field,
    # requiring the child's first field to also have a default.
    seq_lens_np: np.ndarray = None  # type: ignore[assignment, no-redef]
    tree_layout: "TreeLayout | None" = None
    kv_cache_positions: torch.Tensor | None = None
    tree_acceptance: "TreeAcceptance | None" = None
    tree_target_graph_desc: "BatchExecutionDescriptor | None" = None
    # attn_state is used to build attention metadata.
    attn_state: AscendAttentionState | None = None
    is_dummy: bool = False

    @classmethod
    def make_dummy(
        cls,
        num_reqs: int,
        num_tokens: int,
        input_buffers: InputBuffers,
        max_query_len: int | None = None,
        is_padding: bool = True,
        uniform_token_count: int | None = None,
        is_prefill: bool = False,
        num_reqs_after_padding: int | None = None,
    ) -> "AscendInputBatch":
        """Override the make_dummy method to calculate seq_lens_np."""
        # The incoming count includes graph padding. Save it for the model input
        # views below, while building query metadata from the scheduled
        # shape used for DP synchronization. execute_model scopes it to dummy forwards.
        # TODO: Remove this workaround once upstream dummy-batch preparation
        # preserves logical query lengths separately from graph padding.
        num_tokens_after_padding = num_tokens
        if isinstance(input_buffers, AscendInputBuffers) and input_buffers.dummy_batch_shape is not None:
            # PIECEWISE pads model inputs without adding scheduled queries.
            num_reqs, num_tokens = input_buffers.dummy_batch_shape
            assert num_tokens <= num_tokens_after_padding
        input_batch = InputBatch.make_dummy(
            num_reqs,
            num_tokens,
            input_buffers,
            max_query_len=max_query_len,
            is_padding=is_padding,
            **(
                {"uniform_token_count": uniform_token_count}
                if vllm_version_is("0.36.0")
                else {
                    "uniform_token_count": uniform_token_count,
                    "is_prefill": is_prefill,
                    "num_reqs_after_padding": num_reqs_after_padding,
                }
            ),
        )
        if num_tokens_after_padding != num_tokens:
            input_batch.num_tokens_after_padding = num_tokens_after_padding
            input_buffers.input_ids[num_tokens:num_tokens_after_padding].zero_()
            input_buffers.positions[num_tokens:num_tokens_after_padding].zero_()
            input_buffers.is_padding[num_tokens:num_tokens_after_padding].fill_(True)
            input_batch.input_ids = input_buffers.input_ids[:num_tokens_after_padding]
            input_batch.positions = input_buffers.positions[:num_tokens_after_padding]
            input_batch.is_padding = input_buffers.is_padding[:num_tokens_after_padding]
        # Keep a view of Core's CPU lengths so set_dummy_context() updates
        # the batch in place. Ascend buffers retain the scheduled lengths.
        seq_lens_np = input_batch.seq_lens_cpu_upper_bound.numpy()
        if isinstance(input_buffers, AscendInputBuffers):
            input_buffers.seq_lens_np[: input_batch.num_reqs_after_padding] = seq_lens_np
            input_buffers.seq_lens_np[input_batch.num_reqs_after_padding :] = 0
        update_cos_sin(input_batch.positions)
        if vllm_version_is("0.36.0") and is_prefill:
            # v0.36.0's upstream make_dummy has no ``is_prefill`` kwarg and leaves
            # the prefill bookkeeping at its decode defaults; restore the
            # main-lane fields here.
            input_batch.prefill_len_np = input_batch.num_scheduled_tokens.copy()
            input_batch.is_prefilling_np = np.ones(input_batch.num_reqs, dtype=np.bool_)
            input_batch.has_prefill = True
            input_batch.decode_graph_eligible = False
        base_fields = {field.name: getattr(input_batch, field.name) for field in fields(InputBatch)}
        return cls(
            **base_fields,
            seq_lens_np=seq_lens_np,
            attn_state=AscendAttentionState.PrefillNoCache if is_prefill else AscendAttentionState.DecodeOnly,
            is_dummy=True,
        )


@dataclass
class SpecTreeInputs:
    """Prepare target inputs from request-indexed proposals in the current batch order."""

    tree_layout: "TreeLayout"
    buffers: AscendInputBuffers

    @property
    def block_t(self) -> int:
        # One root row precedes the proposal in each target query.
        return triton.next_power_of_2(1 + self.tree_layout.parents.shape[1])

    def register_warmup(self, num_new_sampled_tokens: int) -> None:
        fused_tree_spec_prep.register_warmup(
            draft_tokens_stride=self.tree_layout.tokens.stride(0),
            tree_depths_stride=self.tree_layout.depths.stride(0),
            max_num_reqs=self.buffers.seq_lens.shape[0],
            num_new_sampled_tokens=num_new_sampled_tokens,
            block_t=self.block_t,
        )

    def prepare_decode_inputs(
        self,
        req_states: "RequestState",
        idx_mapping: torch.Tensor,
        cu_num_logits: torch.Tensor,
        query_start_loc: torch.Tensor,
        total_num_logits: int,
        num_new_sampled_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        buffers = self.buffers
        return prepare_tree_decode_inputs(
            idx_mapping,
            cu_num_logits,
            query_start_loc,
            req_states.num_computed_tokens.gpu,
            req_states.prefill_len.gpu,
            req_states.last_sampled_tokens,
            self.tree_layout.tokens,
            self.tree_layout.depths,
            buffers.positions,
            buffers.kv_cache_positions,
            buffers.seq_lens,
            buffers.input_ids,
            total_num_logits,
            num_new_sampled_tokens,
            block_t=self.block_t,
        )

    def prepare_positions(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        is_prefilling_np: np.ndarray,
    ) -> None:
        buffers = self.buffers
        is_prefilling = async_copy_to_gpu(torch.from_numpy(is_prefilling_np), device=buffers.positions.device)
        prepare_tree_spec_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            is_prefilling,
            num_computed_tokens,
            self.tree_layout.depths,
            buffers.positions,
            buffers.kv_cache_positions,
            buffers.seq_lens,
        )

    def populate_batch(self, input_batch: AscendInputBatch, batch_desc: "BatchExecutionDescriptor") -> None:
        input_batch.tree_target_graph_desc = batch_desc
        input_batch.tree_layout = self.tree_layout[input_batch.idx_mapping]
        assert self.buffers.kv_cache_positions is not None
        input_batch.kv_cache_positions = self.buffers.kv_cache_positions[: input_batch.num_tokens_after_padding]
