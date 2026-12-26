# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    GDNChunkedPrefillMetadata,
    GDNPrefillMetadata,
    _build_non_spec_chunked_prefill_metadata,
)


@dataclass
class NanoGDPPrefillMetadata(GDNPrefillMetadata):
    """Convolution uses the original token offsets. GDP runs multiple steps per token."""

    step_offsets: torch.Tensor
    step_chunks: GDNChunkedPrefillMetadata
    step_checkpoint_offsets: torch.Tensor | None = None


class NanoGDPMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    # Only the expanded recurrence needs device chunk tables.
    build_device_chunk_metadata = False

    def _attach_non_spec_prefill_metadata(self, attn_metadata, chunk_metadata, non_spec_cache_indices):
        super()._attach_non_spec_prefill_metadata(attn_metadata, chunk_metadata, non_spec_cache_indices)
        prefill = attn_metadata.non_spec_prefill_metadata
        if prefill is None:
            return attn_metadata

        steps = self.vllm_config.model_config.hf_text_config.linear_num_householder
        offsets = torch.tensor(prefill.chunk.cu_seqlens_host, device="cpu", dtype=torch.int32) * steps
        step_offsets = attn_metadata.prefill_query_start_loc * steps
        # The checkpoint planner counts tokens; the recurrence counts steps.
        checkpoint = attn_metadata.checkpoint
        attn_metadata.non_spec_prefill_metadata = NanoGDPPrefillMetadata(
            causal_conv1d=prefill.causal_conv1d,
            chunk=prefill.chunk,
            step_offsets=step_offsets,
            step_chunks=_build_non_spec_chunked_prefill_metadata(self, offsets, step_offsets.device),
            step_checkpoint_offsets=None if checkpoint is None else checkpoint.checkpoint_offsets * steps,
        )
        return attn_metadata


class NanoGDPBackend(AscendGDNAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return NanoGDPMetadataBuilder
