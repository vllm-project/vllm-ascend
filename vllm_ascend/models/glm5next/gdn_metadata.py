# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.kda import Glm5NextPCPMetadataMixin, prepare_glm_pcp_config


def _bind_kda_prefill_state(metadata):
    if metadata.non_spec_prefill_metadata is None:
        return metadata

    indices = metadata.prefill_state_indices
    has_initial_state = metadata.prefill_has_initial_state
    rows = metadata.kda_prefill_rows
    if rows is not None:
        indices = indices.index_select(0, rows)
        has_initial_state = has_initial_state.index_select(0, rows)
    metadata.kda_prefill_state_indices = indices
    metadata.kda_prefill_has_initial_state = has_initial_state
    return metadata


def prepare_glm_kda_prefill_metadata(metadata):
    prefill = metadata.non_spec_prefill_metadata
    if prefill is None:
        return metadata

    offsets = metadata.prefill_query_start_loc
    chunk = prefill.chunk
    compact_offsets = chunk.cu_seqlens_kern
    rows = None
    if compact_offsets is not None:
        active_rows = tuple(
            row for row, (start, end) in enumerate(zip(chunk.cu_seqlens_host, chunk.cu_seqlens_host[1:])) if end > start
        )
        device = offsets.device
        packed = torch.tensor(
            (*compact_offsets, *active_rows), dtype=torch.int32, device="cpu", pin_memory=device.type != "cpu"
        ).to(device, non_blocking=True)
        offsets = packed[: len(compact_offsets)]
        rows = packed[len(compact_offsets) :]
    metadata.kda_prefill_query_start_loc = offsets
    metadata.kda_prefill_rows = rows
    return _bind_kda_prefill_state(metadata)


class Glm5NextGDNHostMetadataBuilder(Glm5NextPCPMetadataMixin, AscendGDNHostMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_glm_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_pcp_permutation(vllm_config, device, self.decode_cudagraph_max_bs)

    def build(self, *args, **kwargs):
        metadata = self._attach_pcp_permutation(super().build(*args, **kwargs))
        return prepare_glm_kda_prefill_metadata(metadata)

    def update_block_table(self, metadata, blk_table, slot_mapping=None, graph_state_updates=None):
        metadata = super().update_block_table(metadata, blk_table, slot_mapping, graph_state_updates)
        return _bind_kda_prefill_state(metadata)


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
