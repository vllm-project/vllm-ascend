# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import lru_cache
from itertools import pairwise

import torch
from vllm.utils.math_utils import cdiv

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.kda import Glm5NextPCPMetadataMixin, prepare_glm_pcp_config
from vllm_ascend.models.glm5next.ops.kda import KDA_FUSED_CHUNK_SIZE
from vllm_ascend.ops.kda import KDA_CHUNK_SIZE

_CHUNK32_MIN_TOKENS = 16 * 1024
_CHUNK32_MAX_SEQS = 16
_CHUNK32_MAX_SEQ_FRACTION = 0.75


@lru_cache(maxsize=16)
def kda_host_chunk_indices(offsets: tuple[int, ...], chunk_size: int) -> tuple[int, ...]:
    """Build flat (sequence, chunk) pairs from compact offsets for CANN."""
    indices = []
    for sequence, (start, end) in enumerate(pairwise(offsets)):
        count = cdiv(end - start, chunk_size)
        pairs = [sequence] * (2 * count)
        pairs[1::2] = range(count)
        indices.extend(pairs)
    return tuple(indices)


def _strided_prefill_chunk_size(metadata, offsets: tuple[int, ...]) -> int | None:
    if (
        not offsets
        or getattr(metadata, "pcp_context", None) is not None
        or metadata.num_decodes
        or metadata.num_spec_decodes
    ):
        return None
    # Staging VK pages only pays off with enough parallel work across sequences.
    if (
        offsets[-1] >= _CHUNK32_MIN_TOKENS
        and 2 <= len(offsets) - 1 <= _CHUNK32_MAX_SEQS
        and max(end - start for start, end in pairwise(offsets)) <= offsets[-1] * _CHUNK32_MAX_SEQ_FRACTION
    ):
        return KDA_FUSED_CHUNK_SIZE
    return KDA_CHUNK_SIZE


class Glm5NextKDAPrefillBuffers:
    """Store each batch's live KDA metadata at builder-owned addresses."""

    def __init__(self, max_num_seqs: int, device: torch.device):
        self.offsets = torch.empty(max_num_seqs + 1, dtype=torch.int32, device=device)
        self.active_rows = torch.empty(max_num_seqs, dtype=torch.int32, device=device)
        self.state_indices = torch.empty(max_num_seqs, dtype=torch.int32, device=device)
        self.has_initial_state = torch.empty(max_num_seqs, dtype=torch.bool, device=device)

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
        chunk_size = _strided_prefill_chunk_size(metadata, active_offsets)
        metadata.kda_strided_prefill_chunk_size = chunk_size
        if chunk_size == KDA_FUSED_CHUNK_SIZE and chunk.chunk_indices_chunk32_host is None:
            chunk.chunk_indices_chunk32_host = kda_host_chunk_indices(active_offsets, chunk_size)
        rows = None
        if compact_offsets is None:
            offsets = self._copy_prefix(self.offsets, metadata.prefill_query_start_loc)
        else:
            active_rows = tuple(row for row, (start, end) in enumerate(pairwise(chunk.cu_seqlens_host)) if end > start)
            offset_count = len(compact_offsets)
            packed = torch.tensor(
                (*compact_offsets, *active_rows),
                dtype=torch.int32,
                device="cpu",
                pin_memory=self.offsets.device.type != "cpu",
            )
            offsets = self._copy_prefix(self.offsets, packed[:offset_count])
            rows = self._copy_prefix(self.active_rows, packed[offset_count:])
        metadata.kda_prefill_query_start_loc = offsets
        metadata.kda_prefill_rows = rows
        indices = metadata.prefill_state_indices
        has_initial_state = metadata.prefill_has_initial_state
        count = indices.numel() if rows is None else rows.numel()
        staged_indices = self.state_indices.narrow(0, 0, count)
        staged_flags = self.has_initial_state.narrow(0, 0, count)
        if rows is None:
            staged_indices.copy_(indices, non_blocking=True)
            staged_flags.copy_(has_initial_state, non_blocking=True)
        else:
            torch.index_select(indices, 0, rows, out=staged_indices)
            torch.index_select(has_initial_state, 0, rows, out=staged_flags)
        metadata.kda_prefill_state_indices = staged_indices
        metadata.kda_prefill_has_initial_state = staged_flags
        return metadata


class Glm5NextGDNHostMetadataBuilder(Glm5NextPCPMetadataMixin, AscendGDNHostMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_glm_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_pcp_permutation(vllm_config, device, self.decode_cudagraph_max_bs)
        self._kda_prefill_buffers = Glm5NextKDAPrefillBuffers(vllm_config.scheduler_config.max_num_seqs, device)

    def build(self, *args, **kwargs):
        metadata = self._attach_pcp_permutation(super().build(*args, **kwargs))
        return self._kda_prefill_buffers.prepare(metadata)


class Glm5NextGDNHostMetadataBackend(AscendGDNHostMetadataBackend):
    @staticmethod
    def get_builder_cls():
        builder_cls = AscendGDNHostMetadataBackend.get_builder_cls()
        if builder_cls is AscendGDNHostMetadataBuilder:
            return Glm5NextGDNHostMetadataBuilder
        return builder_cls

    @classmethod
    def supports_pcp(cls) -> bool:
        # The GLM KDA layer gathers PCP tokens before its head-sharded
        # recurrent update and restores the PCP-local output afterward.
        return True
