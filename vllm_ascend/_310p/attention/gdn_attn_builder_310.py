# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""310P RC GDN metadata builder.

Share request grouping and graph materialization, without building outputs
that are only consumed by the common GDN/KDA kernels.
"""

from __future__ import annotations

import torch
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend._310p.attention.gdn_checkpoint import BlockBoundaryCheckpoint310, GDNCheckpoint310
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    GDNChunkedPrefillMetadata,
)
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is


class GDNAttentionMetadataBuilder310(AscendGDNAttentionMetadataBuilder):
    """310P overrides on top of :class:`AscendGDNAttentionMetadataBuilder`.

    310P consumes top-level non-spec fields and derives recurrent lengths in
    its kernel wrapper; it still uses the shared speculative conv metadata.
    """

    # The 310P conv kernel expects PAD_SLOT_ID, not a valid state block.
    _SPEC_GRAPH_PAD_SLOT_ID = PAD_SLOT_ID
    _USE_COMMON_KERNEL_METADATA = False

    def _attach_non_spec_prefill_metadata(
        self,
        attn_metadata: GDNAttentionMetadata,
        chunk_metadata: GDNChunkedPrefillMetadata | None,
        non_spec_cache_indices: torch.Tensor | None,
    ) -> GDNAttentionMetadata:
        super()._attach_non_spec_prefill_metadata(attn_metadata, chunk_metadata, non_spec_cache_indices)
        if attn_metadata.checkpoint is not None:
            attn_metadata.checkpoint_310 = GDNCheckpoint310.build(attn_metadata)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
    ) -> GDNAttentionMetadata:
        attn_metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
        )
        if (
            attn_metadata.num_prefills <= 0
            or not self._ascend_gdn_checkpoints
            or not vllm_version_is("0.35.0")
            or getattr(attn_metadata, "spec_sequence_masks", None) is not None
        ):
            return attn_metadata
        m = common_attn_metadata
        mamba_cache_mode = get_mamba_cache_mode(self.vllm_config.cache_config)
        mamba_block_table = m.block_table_tensor
        if mamba_cache_mode != "none" and mamba_block_table.shape[0] != m.seq_lens.shape[0]:
            mamba_block_table = mamba_block_table[: m.seq_lens.shape[0]]
        num_decodes = attn_metadata.num_decodes
        if num_decodes > 0:
            prefill_query_start_loc_cpu = m.query_start_loc_cpu[num_decodes:] - attn_metadata.num_decode_tokens
        else:
            prefill_query_start_loc_cpu = m.query_start_loc_cpu
        prefill_rows = list(range(num_decodes, m.num_reqs))
        live_rows = prefill_query_start_loc_cpu.diff() > 0
        if not live_rows.all():
            active_rows = live_rows.nonzero(as_tuple=True)[0]
            prefill_rows = [prefill_rows[row] for row in active_rows.tolist()]
            prefill_query_start_loc_cpu = torch.cat(
                (prefill_query_start_loc_cpu[:1], prefill_query_start_loc_cpu[1:][live_rows])
            )
        block_boundary = self._build_block_boundary_checkpoint(
            m,
            mamba_block_table,
            prefill_rows,
            prefill_query_start_loc_cpu,
            attn_metadata.checkpoint,
        )
        if block_boundary is not None or attn_metadata.checkpoint is not None:
            attn_metadata.checkpoint_310 = GDNCheckpoint310.build(attn_metadata, block_boundary)
        return attn_metadata

    def _build_block_boundary_checkpoint(
        self,
        m,
        mamba_block_table: torch.Tensor,
        prefill_rows: list[int],
        prefill_query_start_loc_cpu: torch.Tensor,
        checkpoint,
    ) -> BlockBoundaryCheckpoint310 | None:
        if not self._ascend_gdn_checkpoints or not vllm_version_is("0.35.0"):
            return None
        cache_config = self.vllm_config.cache_config
        block_size = self.kv_cache_spec.block_size
        if (
            not cache_config.enable_prefix_caching
            or getattr(cache_config, "cache_hit_alignment_tokens", None) != block_size
        ):
            return None
        seq_lens_cpu = m.seq_lens_cpu_upper_bound
        if seq_lens_cpu is None or mamba_block_table.shape[0] <= max(prefill_rows, default=-1):
            return None
        seq_lens = seq_lens_cpu.tolist()
        query_lens = prefill_query_start_loc_cpu.diff().tolist()
        existing_offsets = getattr(checkpoint, "offsets", None) if checkpoint is not None else None
        if existing_offsets is not None and len(existing_offsets) != len(query_lens):
            existing_offsets = None
        prefill_indices: list[int] = []
        offsets: list[int] = []
        rows: list[int] = []
        cols: list[int] = []
        for compact_idx, (row, query_len) in enumerate(zip(prefill_rows, query_lens)):
            if query_len <= 0:
                continue
            seq_len = seq_lens[row]
            query_start = seq_len - query_len
            if query_start % block_size != 0:
                continue
            reserved = existing_offsets[compact_idx] if existing_offsets is not None else 0
            boundary = ((query_start // block_size) + 1) * block_size
            while boundary < seq_len:
                offset = boundary - query_start
                if offset != reserved:
                    prefill_indices.append(compact_idx)
                    offsets.append(offset)
                    rows.append(row)
                    cols.append(boundary // block_size - 1)
                boundary += block_size
        if not offsets:
            return None
        device = mamba_block_table.device
        row_tensor = torch.tensor(rows, dtype=torch.long, device=device)
        col_tensor = torch.tensor(cols, dtype=torch.long, device=device)
        pages = mamba_block_table[row_tensor, col_tensor].long()
        return BlockBoundaryCheckpoint310(
            prefill_indices=torch.tensor(prefill_indices, dtype=torch.long, device=device),
            offsets=torch.tensor(offsets, dtype=torch.long, device=device),
            pages=pages,
        )

    @classmethod
    def get_varlen_cudagraph_max_query_len(cls, vllm_config, kv_cache_spec) -> int | None:
        # 310P's native recurrent path still bounds accepted_prev by the
        # current query length and does not use the upstream strided kernel.
        return None

    def _can_pad_spec_decode(self, graph_request_count: int, num_spec_decode_tokens: int) -> bool:
        # MTP token buffers can hold (1 + K) tokens per request. Do not apply
        # the common single-token limit to 310P concurrent spec replay.
        return (
            graph_request_count <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.spec_token_indx.numel()
        )


# Keep the name introduced by the 310P ACL graph padding patch so existing
# imports and tests from that patch continue to work after rebasing onto
# upstream/main, whose class name is GDNAttentionMetadataBuilder310.
AscendGDNAttentionMetadataBuilder310 = GDNAttentionMetadataBuilder310


class AscendGDNAttentionBackend310(AscendGDNAttentionBackend):
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False

    @staticmethod
    def get_builder_cls() -> type[AscendGDNAttentionMetadataBuilder310]:
        return AscendGDNAttentionMetadataBuilder310
