# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Request-slot state and graph-external MTP producer input correction."""

import torch
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

from vllm_ascend.distributed.kv_transfer.mtp_held_token import read_mtp_held_token


class MTPHeldTokenState:
    def __init__(self, max_num_reqs, vocab_size, device):
        self.values = StagedWriteTensor((max_num_reqs, 2), dtype=torch.int64, device=device)
        self.vocab_size = vocab_size
        self.requests: dict[str, int] = {}
        self.owners: dict[int, str] = {}
        self.pending: dict[int, tuple[int, int]] = {}

    def add_request(self, index, data):
        value = read_mtp_held_token(data, self.vocab_size)
        old = self.owners.pop(index, None)
        if old is not None:
            self.requests.pop(old, None)
        previous = self.requests.pop(data.req_id, None)
        if previous is not None:
            self.owners.pop(previous, None)
            self.pending[previous] = (0, 0)
        # Always clear reused slots, including ordinary requests after a PD one.
        self.pending[index] = value
        if value[1]:
            self.requests[data.req_id] = index
            self.owners[index] = data.req_id

    def finish(self, req_ids):
        for req_id in req_ids:
            index = self.requests.pop(req_id, None)
            if index is not None:
                self.owners.pop(index, None)
                self.pending[index] = (0, 0)

    def reset(self):
        self.finish(tuple(self.requests))

    def apply(self, input_ids, positions, last_indices, batch):
        # Coalesce writes: StagedWriteTensor kernels must not race on a slot
        # freed and reassigned within the same scheduler update.
        for index, value in self.pending.items():
            self.values.stage_write(index, 0, value)
        self.pending.clear()
        self.values.apply_write()
        if not self.requests or batch.num_reqs == 0:
            return
        n = batch.num_reqs
        row_limit = min(input_ids.shape[0], positions.shape[0], batch.is_padding.shape[0])
        if row_limit == 0:
            return
        state = self.values.gpu.index_select(0, batch.idx_mapping[:n].long())
        original_rows = last_indices[:n].long()
        valid_rows = (original_rows >= 0) & (original_rows < row_limit)
        rows = original_rows.clamp(0, row_limit - 1)
        old = input_ids.index_select(0, rows)
        end_positions = positions.index_select(0, rows)
        nonempty = batch.query_start_loc[1 : n + 1] > batch.query_start_loc[:n]
        active = (state[:, 1] > 0) & (end_positions == state[:, 1] - 1) & nonempty & valid_rows
        # Graph padding is excluded even if it points at a formerly active slot.
        active &= ~batch.is_padding.index_select(0, rows)
        # Empty/padded requests may alias another tail row. Add zero for them
        # instead of scattering the old value over a real request's update.
        delta = torch.where(active, state[:, 0].to(old.dtype) - old, torch.zeros_like(old))
        input_ids.index_add_(0, rows, delta)
