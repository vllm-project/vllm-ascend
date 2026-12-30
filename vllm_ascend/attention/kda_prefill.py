# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch

from vllm_ascend.attention.gdn_attn_builder import GDNPrefillMetadata
from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.kda.prefill_policy import KdaPrefillOffsets, prepare_kda_prefill_offsets


@dataclass
class KdaPrefillMetadata(GDNPrefillMetadata):
    query_start_loc: torch.Tensor
    state_indices: torch.Tensor
    has_initial_state: torch.Tensor
    active_rows: torch.Tensor | None = None
    offsets: KdaPrefillOffsets | None = None

    @property
    def cu_seqlens_host(self) -> tuple[int, ...]:
        compact = self.chunk.cu_seqlens_kern
        return self.chunk.cu_seqlens_host if compact is None else compact


class KdaPrefillBuffers:
    """Store each batch's live KDA metadata at builder-owned addresses."""

    def __init__(self, max_num_seqs: int, device: torch.device, *, stage_dense: bool = True):
        self._stage_dense = stage_dense
        self._packed = torch.empty(2 * max_num_seqs + 1, dtype=torch.int32, device=device)
        self.offsets = self._packed[: max_num_seqs + 1]
        self.state_indices = torch.empty(max_num_seqs, dtype=torch.int32, device=device)
        self.has_initial_state = torch.empty(max_num_seqs, dtype=torch.bool, device=device)

    @classmethod
    def from_config(cls, vllm_config, device: torch.device):
        stage_dense = (
            device.type == "npu"
            and vllm_config.kernel_config.enable_jit_warmup
            and vllm_config.model_config.dtype == torch.bfloat16
            and is_ascend_tilelang_available()
        )
        return cls(vllm_config.scheduler_config.max_num_seqs, device, stage_dense=stage_dense)

    @staticmethod
    def _copy_prefix(buffer: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        view = buffer.narrow(0, 0, source.numel())
        view.copy_(source, non_blocking=True)
        return view

    def prepare(self, metadata):
        prefill = metadata.non_spec_prefill_metadata
        if prefill is None:
            return metadata

        chunk = prefill.chunk
        compact_offsets = chunk.cu_seqlens_kern
        active_offsets = compact_offsets if compact_offsets is not None else chunk.cu_seqlens_host
        rows = None
        offsets = metadata.prefill_query_start_loc
        flags = metadata.prefill_has_initial_state
        if compact_offsets is not None:
            active_rows = chunk.active_rows_host
            assert active_rows is not None
            offset_count = len(compact_offsets)
            packed = torch.tensor(
                (*compact_offsets, *active_rows),
                dtype=torch.int32,
                device="cpu",
                pin_memory=self.offsets.device.type != "cpu",
            )
            staged = self._copy_prefix(self._packed, packed)
            offsets, rows = staged[:offset_count], staged[offset_count:]
            staged_flags = self.has_initial_state[: rows.numel()]
            torch.index_select(flags, 0, rows, out=staged_flags)
            flags = staged_flags
        elif self._stage_dense:
            offsets = self._copy_prefix(self.offsets, offsets)
            flags = self._copy_prefix(self.has_initial_state, flags)
        metadata.non_spec_prefill_metadata = KdaPrefillMetadata(
            causal_conv1d=prefill.causal_conv1d,
            chunk=chunk,
            query_start_loc=offsets,
            state_indices=self.state_slots(metadata.prefill_state_indices, rows),
            has_initial_state=flags,
            active_rows=rows,
            offsets=prepare_kda_prefill_offsets(active_offsets) if self._stage_dense else None,
        )
        return metadata

    def state_slots(self, indices: torch.Tensor, rows: torch.Tensor | None) -> torch.Tensor:
        if rows is None:
            return self._copy_prefix(self.state_indices, indices) if self._stage_dense else indices
        staged = self.state_indices[: rows.numel()]
        torch.index_select(indices, 0, rows, out=staged)
        return staged
