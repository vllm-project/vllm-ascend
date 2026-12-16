# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from copy import copy
from dataclasses import dataclass

import numpy as np
import torch

from vllm_ascend.worker.v2.input_batch import AscendInputBatch


@dataclass
class Ascend310PInputBatch(AscendInputBatch):
    """310P host metadata retained between preparation and sampling."""

    block_tables_np: tuple[np.ndarray, ...] | None = None
    input_ids_cpu: torch.Tensor | None = None
    logits_indices_np: np.ndarray | None = None
    # Only live, unpadded FULL batches with one decode token per request.
    is_exact_full_decode: bool = False
    can_defer_ple_history: bool = False


@dataclass
class DecodeInputCache:
    """One runner's last exact decode layout, valid only for the next step."""

    template: Ascend310PInputBatch
    slots: np.ndarray
    next_positions: np.ndarray

    @classmethod
    def from_batch(cls, batch: Ascend310PInputBatch) -> "DecodeInputCache":
        # Freeze the layout before attention attaches step-specific metadata.
        template = copy(batch)
        template.req_ids = list(batch.req_ids)
        return cls(template, batch.idx_mapping_np.copy(), batch.num_computed_tokens_np + 1)

    def advance(self, req_ids, states) -> Ascend310PInputBatch | None:
        batch = self.template
        if req_ids != batch.req_ids:
            return None
        slots = self.slots
        if not np.array_equal(slots, batch.idx_mapping_np) or any(
            states.req_id_to_index[req] != slot for req, slot in zip(req_ids, slots, strict=True)
        ):
            return None
        positions = states.num_computed_tokens_np[slots]
        prefill = states.num_computed_prefill_tokens[slots]
        if (
            not np.array_equal(positions, self.next_positions)
            or not np.array_equal(states.prefill_len.np[slots], batch.prefill_len_np)
            or np.any(prefill < batch.prefill_len_np)
        ):
            return None

        current = copy(batch)
        current.req_ids = req_ids
        current.num_computed_tokens_np = positions
        current.num_computed_prefill_tokens_np = prefill
        self.next_positions = positions + 1
        current.seq_lens_cpu_upper_bound = torch.from_numpy(self.next_positions.copy())
        return current
