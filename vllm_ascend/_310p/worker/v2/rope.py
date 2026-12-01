# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from typing import cast

import numpy as np
import torch
import torch.nn as nn
from vllm.config import ModelConfig
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

from vllm_ascend._310p.worker.v2.states import Ascend310PStagedWriteTensor


class Ascend310PRopeState:
    """Triton-free MRoPE state for 310P (Qwen3-VL / Qwen3.5)."""

    def __init__(
        self,
        num_dims: int,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        device: torch.device,
    ) -> None:
        self.num_dims = num_dims
        self.max_model_len = max_model_len
        self.device = device
        self.prefill_positions = Ascend310PStagedWriteTensor(
            (max_num_reqs * num_dims, max_model_len),
            dtype=torch.int32,
            device=device,
            uva_instead_of_gpu=True,
        )
        self.prefill_delta = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        # Persistent pinned host storage makes the
        # H2D copy genuinely asynchronous instead of pageable-memory staging.
        self.positions_cpu = torch.zeros(
            (num_dims, max_num_tokens + 1),
            dtype=torch.int64,
            device="cpu",
            pin_memory=is_pin_memory_available(),
        )
        self.positions_np = self.positions_cpu.numpy()
        self._positions_copy_done: torch.npu.Event | None = None
        self.positions = torch.zeros((num_dims, max_num_tokens + 1), dtype=torch.int64, device=device)

    def init_prefill_positions(
        self,
        req_idx: int,
        model: nn.Module,
        prefill_token_ids: list[int],
        mm_features: list,
        position_delta: int | None = None,
    ) -> None:
        mrope_model = cast(SupportsMRoPE, model)
        # Qwen3-VL / Qwen3.5 return ``(Tensor[num_dims, seq], delta)``.
        prefill_positions, delta = mrope_model.get_mrope_input_positions(prefill_token_ids, mm_features)
        if position_delta is not None and not mm_features:
            # The P/D consumer only has text positions and the producer's delta.
            prefill_positions = (prefill_positions + position_delta).clamp_(min=0)
            delta = position_delta
        self.prefill_delta.np[req_idx] = delta

        for dim in range(self.num_dims):
            self.prefill_positions.stage_write(
                self.num_dims * req_idx + dim,
                0,
                prefill_positions[dim].tolist(),
            )

    def apply_staged_writes(self) -> None:
        self.prefill_positions.apply_write()
        self.prefill_delta.copy_to_uva()

    def get_prefill_delta(self, req_idx: int) -> int:
        return int(self.prefill_delta.np[req_idx])

    def prepare_positions_cpu(
        self,
        idx_mapping_np: np.ndarray,
        query_start_loc_np: np.ndarray,
        prefill_lens_np: np.ndarray,
        num_computed_tokens_np: np.ndarray,
        num_tokens_after_padding: int,
    ) -> None:
        if self._positions_copy_done is not None:
            self._positions_copy_done.synchronize()
        self.positions_cpu[:, :num_tokens_after_padding].zero_()
        for batch_idx, req_idx in enumerate(idx_mapping_np):
            query_start = int(query_start_loc_np[batch_idx])
            query_end = int(query_start_loc_np[batch_idx + 1])
            num_computed = int(num_computed_tokens_np[req_idx])
            query_len = query_end - query_start
            if num_computed < int(prefill_lens_np[req_idx]):
                row_start = self.num_dims * int(req_idx)
                positions = self.prefill_positions.cpu[
                    row_start : row_start + self.num_dims,
                    num_computed : num_computed + query_len,
                ]
                self.positions_cpu[:, query_start:query_end].copy_(positions)
            else:
                delta = self.get_prefill_delta(req_idx)
                # Write directly into persistent host storage.
                # Writes directly into persistent output; no per-request
                # torch.arange allocation or intermediate CPU copy.
                # Native #63373 removed the NumPy output-buffer helper.
                # Keep its row broadcast and persistent host destination.
                self.positions_np[:, query_start:query_end] = np.arange(
                    delta + num_computed, delta + num_computed + query_len, dtype=self.positions_np.dtype
                )

        # Copy only the active columns: the staging buffer is sized for the full
        # max_num_tokens, but a decode step stages a handful of tokens. Per-dim
        # row slices are contiguous. Fence their shared host buffer at reuse.
        active = num_tokens_after_padding
        for dim in range(self.num_dims):
            self.positions[dim, :active].copy_(self.positions_cpu[dim, :active], non_blocking=True)
        if active and self.positions.device.type == "npu":
            if self._positions_copy_done is None:
                self._positions_copy_done = torch.npu.Event()
            self._positions_copy_done.record()

    def get_positions(self, num_tokens: int) -> torch.Tensor:
        return self.positions[:, :num_tokens]


def get_310p_rope_state(
    model_config: ModelConfig,
    model: nn.Module,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    device: torch.device,
) -> Ascend310PRopeState | None:
    if model_config.uses_mrope:
        assert isinstance(model, SupportsMRoPE)
        num_dims = model_config.mrope_num_dims
        return Ascend310PRopeState(num_dims, max_num_reqs, max_num_tokens, max_model_len, device)
    return None
