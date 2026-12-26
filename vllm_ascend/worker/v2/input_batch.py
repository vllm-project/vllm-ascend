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
from typing import TypedDict

import numpy as np
import torch
from vllm.model_executor.layers.mamba.checkpoint import align_mamba_prefill_checkpoints
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import prepare_tree_spec_pos_seq_lens
from vllm_ascend.utils import vllm_version_is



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


@dataclass
class AscendInputBatch(InputBatch):
    """Input batch for Ascend NPUs."""

    # Create seq_lens_np.
    # npu's attention backend still needs seq_lens on CPU side.
    # InputBatch gained max_query_len default field,
    # requiring the child's first field to also have a default.
    seq_lens_np: np.ndarray = None  # type: ignore[assignment, no-redef]
    spec_tree_parents: torch.Tensor | None = None
    spec_tree_num_nodes: torch.Tensor | None = None
    spec_tree_depths: torch.Tensor | None = None
    spec_tree_path: torch.Tensor | None = None
    spec_tree_hidden_states: tuple[torch.Tensor, ...] = ()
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


class AscendSpecTreeInputs:
    """Gather request parents and adjust RoPE after vLLM assigns linear KV slots.

    Parent columns exclude the root, but parent IDs include it as node zero.
    Only the speculator's parent IDs and valid counts survive across steps.
    """

    def __init__(self, parents_by_req: torch.Tensor, num_nodes_by_req: torch.Tensor):
        self.parents_by_req = parents_by_req
        self.num_nodes_by_req = num_nodes_by_req
        self.parents = torch.empty_like(parents_by_req)
        self.depths = torch.empty_like(parents_by_req)
        self.num_nodes = torch.empty_like(num_nodes_by_req)
        self.chain = torch.arange(parents_by_req.shape[1], dtype=torch.int32, device=parents_by_req.device)
        self.chain_depths = self.chain + 1
        self.no_nodes = torch.zeros_like(num_nodes_by_req)

    def register_warmup(self) -> None:
        prepare_tree_spec_pos_seq_lens.register_warmup(budget=self.parents.shape[1])

    def apply(self, input_batch: AscendInputBatch, dummy_run: bool) -> None:
        """Map scheduled drafts to the current batch without touching token IDs or KV slots."""
        if dummy_run:
            # Dummy inputs have no request slots and already use linear RoPE.
            return
        rows = input_batch.num_reqs
        if input_batch.num_draft_tokens == 0:
            # Root-only decodes still need the previous step's accepted GDN page.
            input_batch.spec_tree_parents = self.chain.expand(rows, -1)
            input_batch.spec_tree_num_nodes = self.no_nodes[:rows]
            input_batch.spec_tree_depths = self.chain_depths.expand(rows, -1)
        else:
            prepare_tree_spec_pos_seq_lens(
                self.parents_by_req,
                self.num_nodes_by_req,
                input_batch.idx_mapping[:rows],
                input_batch.query_start_loc,
                input_batch.cu_num_logits,
                input_batch.positions,
                self.parents,
                self.num_nodes,
                self.depths,
            )
            input_batch.spec_tree_parents = self.parents[:rows]
            input_batch.spec_tree_num_nodes = self.num_nodes[:rows]
            input_batch.spec_tree_depths = self.depths[:rows]
        update_cos_sin(input_batch.positions)
