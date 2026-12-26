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

from dataclasses import dataclass

import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    _treat_single_token_prefills_with_state_as_decodes,
)


@dataclass(frozen=True)
class _MixedGDNDecodeMetadata:
    num_decodes: int
    num_prefills: int
    state_rows: torch.Tensor
    token_indices: torch.Tensor
    query_start_loc: torch.Tensor


def _mixed_decode_layout(query_start_loc, is_prefilling, spec_mask, device):
    starts = query_start_loc.tolist()
    non_spec_rows = [row for row, is_spec in enumerate(spec_mask) if not is_spec]
    decode_rows = []
    prefill_rows = []
    for state_row, row in enumerate(non_spec_rows):
        width = starts[row + 1] - starts[row]
        if width == 0:
            continue
        rows = decode_rows if width == 1 and not is_prefilling[row] else prefill_rows
        rows.append((state_row, row))
    if not decode_rows:
        return None

    state_rows = []
    token_indices = []
    query_offsets = [0]
    for state_row, row in decode_rows + prefill_rows:
        state_rows.append(state_row)
        token_indices.extend(range(starts[row], starts[row + 1]))
        query_offsets.append(len(token_indices))
    return _MixedGDNDecodeMetadata(
        num_decodes=len(decode_rows),
        num_prefills=len(prefill_rows),
        state_rows=torch.tensor(state_rows, dtype=torch.int32).to(device, non_blocking=True),
        token_indices=torch.tensor(token_indices, dtype=torch.int32).to(device, non_blocking=True),
        query_start_loc=torch.tensor(query_offsets, dtype=torch.int32).to(device, non_blocking=True),
    )


class GDNAttentionMetadataBuilder310(AscendGDNAttentionMetadataBuilder):
    """310P overrides on top of :class:`AscendGDNAttentionMetadataBuilder`.

    310P consumes top-level non-spec fields and derives recurrent lengths in
    its kernel wrapper; it still uses the shared speculative conv metadata.
    """

    # The 310P conv kernel expects PAD_SLOT_ID, not a valid state block.
    _SPEC_GRAPH_PAD_SLOT_ID = PAD_SLOT_ID
    _USE_COMMON_KERNEL_METADATA = False

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=None,
        num_decode_draft_tokens_cpu=None,
        fast_build=False,
        num_actual_reqs=None,
    ):
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
        )
        if metadata.num_spec_decodes and metadata.num_prefills:
            # Keep the shared builder layout for block-table updates. Only
            # the 310P forward consumes the extra mixed-batch permutation.
            common = _treat_single_token_prefills_with_state_as_decodes(common_attn_metadata)
            rows = metadata.gdn_num_reqs
            if common.is_prefilling is not None and common.is_prefilling.device.type == "cpu":
                metadata.mixed_decode_metadata_310 = _mixed_decode_layout(
                    common.query_start_loc_cpu[: rows + 1],
                    common.is_prefilling[:rows].tolist(),
                    self.spec_sequence_masks_cpu[:rows].tolist(),
                    common.query_start_loc.device,
                )
        return metadata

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
