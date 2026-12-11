# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.kda import Glm5NextPCPMetadataMixin, prepare_glm_pcp_config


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
        rows = None
        if compact_offsets is None:
            offsets = self._copy_prefix(self.offsets, metadata.prefill_query_start_loc)
        else:
            active_rows = tuple(
                row
                for row, (start, end) in enumerate(zip(chunk.cu_seqlens_host, chunk.cu_seqlens_host[1:]))
                if end > start
            )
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
        return self._bind_state(metadata)

    def rebind(self, metadata):
        if metadata.non_spec_prefill_metadata is None:
            return metadata

        # A group can build its own metadata at capture and reuse another group's
        # build at replay. Both paths must publish this group's device addresses.
        metadata.kda_prefill_query_start_loc = self._copy_prefix(self.offsets, metadata.kda_prefill_query_start_loc)
        if metadata.kda_prefill_rows is not None:
            metadata.kda_prefill_rows = self._copy_prefix(self.active_rows, metadata.kda_prefill_rows)
        return self._bind_state(metadata)

    def _bind_state(self, metadata):
        indices = metadata.prefill_state_indices
        has_initial_state = metadata.prefill_has_initial_state
        rows = metadata.kda_prefill_rows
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

    def update_block_table(self, metadata, blk_table, slot_mapping=None, graph_state_updates=None):
        metadata = super().update_block_table(metadata, blk_table, slot_mapping, graph_state_updates)
        return self._kda_prefill_buffers.rebind(metadata)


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
