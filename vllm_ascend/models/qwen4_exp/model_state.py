# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend V2 model-runner state for Qwen4Exp."""

from __future__ import annotations

from typing import Any

import torch

from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState

from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)


class AscendQwen4ExpModelState(Qwen4ExpModelState, AscendMambaHybridModelState):
    """Qwen4Exp state with Ascend attention metadata construction.

    Method resolution order keeps the upstream PLE n-gram buffers and input
    preparation from :class:`Qwen4ExpModelState`, while ``prepare_attn``
    resolves to :class:`AscendMambaHybridModelState`, which builds Ascend
    attention metadata and stores it on the state for FULL aclgraph replay
    (``update_full_graph_params`` reads ``model_state.attn_metadata``).
    """

    _skip_spec_cpu_length_sync: bool

    def initialize_spec_cpu_length_sync(self, runner: Any) -> None:
        """Bind length consumers once, after target and draft KV initialization."""
        from vllm_ascend.models.qwen4_exp.cpu_length_sync import can_skip_qwen_cpu_length_sync

        self._skip_spec_cpu_length_sync = False
        if not can_skip_qwen_cpu_length_sync(runner):
            return
        stream = getattr(runner, "num_computed_tokens_stream", None)
        if stream is None or not callable(getattr(stream, "synchronize", None)):
            return
        # Retire any profiling/previous-initialization copy before dropping
        # both its producer and consumer. This runs once, never per token.
        stream.synchronize()
        self._skip_spec_cpu_length_sync = True

    def can_skip_spec_cpu_length_sync(self) -> bool:
        """Keep the D2H producer and consumer on the same stable decision."""
        return getattr(self, "_skip_spec_cpu_length_sync", False) is True

    def _prepare_ngram_context(
        self,
        input_batch: Any,
        req_states: Any,
    ) -> "torch.Tensor":
        """Ascend variant of the upstream PLE n-gram context gather.

        Upstream indexes the [max_num_reqs, max_model_len] int32 history
        table with two broadcast index tensors ([num_reqs, 1] rows and
        [num_reqs, ngram_len] columns). That shape combination makes the
        aclnn Index kernel fall back to its AICPU implementation, which
        costs ~180-380us of device time per decode step. Building one flat
        row-major index (col + row * row_stride) keeps the gather on the
        AICore Index kernel, and the EOS sentinel becomes a persistent
        0-dim buffer instead of a per-step new_full temporary. Semantics
        are bitwise identical: the flat index equals ``row * stride + col``
        on the contiguous table, and the out-of-place mul below must not
        mutate input_batch.idx_mapping (already int64 in production, so
        .long() is an aliasing no-op).
        """
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid_tokens = token_indices >= 0
        token_indices.clamp_min_(0)
        table = req_states.all_token_ids.gpu
        if table.is_contiguous():
            row_stride = table.stride(0)
            flat_indices = token_indices + request_indices.mul(row_stride).unsqueeze(1)
            context_tokens = table.view(-1)[flat_indices]
        else:
            context_tokens = table[request_indices.unsqueeze(1), token_indices]
        eos_scalar = getattr(self, "_ngram_eos_scalar", None)
        if eos_scalar is None:
            eos_scalar = torch.full(
                (), self.ngram_eos_token_id, dtype=table.dtype, device=table.device
            )
            self._ngram_eos_scalar = eos_scalar
        context[:num_reqs].copy_(torch.where(valid_tokens, context_tokens, eos_scalar))
        return context


__all__ = ["AscendQwen4ExpModelState"]
