# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.kda import Glm5NextPCPMetadataMixin, prepare_glm_pcp_config


def attach_glm_kda_prefill_offsets(metadata):
    prefill = metadata.non_spec_prefill_metadata
    if prefill is None:
        return metadata

    offsets = metadata.prefill_query_start_loc
    compact_offsets = prefill.chunk.cu_seqlens_kern
    if compact_offsets is not None:
        device = offsets.device
        offsets = torch.tensor(compact_offsets, dtype=torch.int32, device="cpu", pin_memory=device.type != "cpu").to(
            device, non_blocking=True
        )
    metadata.kda_prefill_query_start_loc = offsets
    return metadata


class Glm5NextGDNHostMetadataBuilder(Glm5NextPCPMetadataMixin, AscendGDNHostMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_glm_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_pcp_permutation(vllm_config, device, self.decode_cudagraph_max_bs)

    def build(self, *args, **kwargs):
        metadata = self._attach_pcp_permutation(super().build(*args, **kwargs))
        return attach_glm_kda_prefill_offsets(metadata)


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
