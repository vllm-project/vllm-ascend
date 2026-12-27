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

from vllm_ascend._310p.attention.gdn_checkpoint import GDNCheckpoint310
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    GDNChunkedPrefillMetadata,
)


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
