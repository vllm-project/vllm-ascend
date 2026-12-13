# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/states.py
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

import numpy as np
import torch
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.states import RequestState

# Triton-Ascend flattens both launch dimensions into coreDim.
_MAX_GRID_SIZE = 65535


class AscendRequestState(RequestState):
    """Request state for Ascend NPUs."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        num_speculative_steps: int,
        vocab_size: int,
        device: torch.device,
        use_dense_all_token_ids: bool = False,
    ):
        super().__init__(
            max_num_reqs,
            max_model_len,
            max_num_batched_tokens,
            num_speculative_steps,
            vocab_size,
            device,
            use_dense_all_token_ids=use_dense_all_token_ids,
        )
        # Ascend attention needs a torch CPU view of the upstream NumPy state.
        # Sharing storage keeps both APIs coherent without duplicate writes.
        self.num_computed_tokens_cpu: torch.Tensor = torch.from_numpy(self.num_computed_tokens_np)


class AscendFusedRequestState(AscendRequestState):
    """Upload request lengths, token history and write descriptors together.

    Like upstream FusedStagedWriter, consume the staged chunks unchanged, but
    pack its five transfers into one on platforms without UVA. The original
    tables retain their device storage, dense-history choice and slot semantics.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fused_tables = (self.total_len, self.all_token_ids, self.num_computed_tokens)
        # Logits processors see the original UvaBackedTensor objects, including
        # their CPU views. Packed writes update the initial device slots in place.
        self._lengths = (self.prompt_len, self.prefill_len)
        self._dirty_length_slots: set[int] = set()
        buffers = tuple(table.gpu for table in self._fused_tables) + tuple(length.gpu for length in self._lengths)
        # The length views are written as one row per table. Other tables retain
        # the upstream row stride and device storage.
        self._request_table_ptrs = torch.tensor(
            [buffer.data_ptr() for buffer in buffers], dtype=torch.uint64, device=self.device
        )
        self._request_table_strides = torch.tensor(
            [buffer.stride(0) for buffer in buffers], dtype=torch.int64, device=self.device
        )

    def add_request(
        self, req_id: str, prompt_len: int, all_token_ids: list[int], num_computed_tokens: int, max_tokens: int
    ) -> None:
        super().add_request(req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens)
        self._dirty_length_slots.add(self.req_id_to_index[req_id])

    def apply_staged_writes(self) -> None:
        groups, indices, starts, chunks = [], [], [], []
        ends: list[int] = []
        content_size = 0
        max_len = 1
        for group, table in enumerate(self._fused_tables):
            groups.extend([group] * len(table._staged_write_indices))
            indices.extend(table._staged_write_indices)
            starts.extend(table._staged_write_starts)
            ends.extend(content_size + end for end in table._staged_write_cu_lens)
            chunks.extend(table._staged_chunks())
            content_size += table._staged_write_len
            max_len = max(max_len, table._staged_write_max_len)

        slots = sorted(self._dirty_length_slots)
        for group, length in enumerate(self._lengths, len(self._fused_tables)):
            groups.extend([group] * len(slots))
            indices.extend([0] * len(slots))
            starts.extend(slots)
            chunks.append(length.np[slots])
            ends.extend(range(content_size + 1, content_size + len(slots) + 1))
            content_size += len(slots)
        if not groups:
            return

        self._upload_writes((groups, indices, starts, ends), chunks, max_len)
        for table in self._fused_tables:
            table.clear_staged_writes()
        self._dirty_length_slots.clear()

    def _upload_writes(self, columns: tuple[list[int], ...], chunks: list, max_len: int) -> None:
        """Pack the four descriptor columns and payload for each bounded kernel launch."""
        from vllm.v1.worker.gpu.buffer_utils import _WRITE_BLOCK_SIZE, _apply_write_kernel, _num_write_chunks

        ends = columns[-1]
        # Admission can stage the entire prompt even with chunked prefill.
        # Limit the flattened grid, rebasing cumulative lengths per launch.
        blocks = _num_write_chunks(max_len)
        rows_per_launch = _MAX_GRID_SIZE // blocks
        if not rows_per_launch:
            raise ValueError(f"A single staged write requires {blocks} Triton blocks")
        flat = None
        if len(ends) > rows_per_launch:
            flat = np.concatenate(chunks, dtype=np.int32, casting="unsafe")
        offset = 0
        for first in range(0, len(ends), rows_per_launch):
            stop = min(first + rows_per_launch, len(ends))
            count = stop - first
            # Keep all four descriptor views and the payload 16-byte aligned.
            stride = ((count + 3) // 4) * 4
            payload_start = 4 * stride
            end = ends[stop - 1]
            host = np.zeros(payload_start + end - offset, dtype=np.int32)
            descriptors = host[:payload_start].reshape(4, stride)
            descriptors[:, :count] = columns if flat is None else [col[first:stop] for col in columns]
            if flat is None:
                np.concatenate(chunks, out=host[payload_start:], casting="unsafe")
            else:
                descriptors[3, :count] -= offset
                host[payload_start:] = flat[offset:end]
            offset = end
            device = async_tensor_h2d(host, device=self.device, dtype=torch.int32)
            d_groups, d_indices, d_starts, d_ends = device[:payload_start].view(4, stride).unbind(0)
            _apply_write_kernel[(count, blocks)](
                self._request_table_ptrs,
                self._request_table_strides,
                d_indices,
                d_starts,
                device[payload_start:],
                d_ends,
                d_groups,
                BLOCK_SIZE=_WRITE_BLOCK_SIZE,
                MULTI_GROUP=True,
            )
