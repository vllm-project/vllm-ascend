# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.models.glm5next.kda import Glm5NextPCPMetadataMixin, prepare_glm_pcp_config


class Glm5NextGDNHostMetadataBuilder(Glm5NextPCPMetadataMixin, AscendGDNHostMetadataBuilder):
    @staticmethod
    def finalize_followers(followers: list) -> None:
        """Bind GLM convolution views once state and MTP index writes have landed."""
        outputs = []
        for builder, metadata in followers:
            output = builder._conv_output_buffer
            spec = metadata.spec_decode_metadata
            decode = metadata.non_spec_decode_metadata
            if output is not None:
                outputs.append(output)
                if spec is not None:
                    spec.spec_causal_conv1d.output_buffer = output
                if decode is not None:
                    decode.causal_conv1d.output_buffer = output
            if builder._spec_conv_indices is None:
                continue
            # Graph decode already has contiguous indices. Prefill and eager
            # paths may still need to materialize the first column.
            if metadata.num_prefills:
                builder._prepare_conv_metadata_indices(metadata)
            elif spec is not None or decode is not None:
                conv = spec.spec_causal_conv1d if spec is not None else decode.causal_conv1d
                if conv.cache_indices.ndim != 1 or not conv.cache_indices.is_contiguous():
                    builder._prepare_conv_metadata_indices(metadata)

        if len(outputs) == 1:
            outputs[0].zero_()
        elif outputs:
            torch._foreach_zero_(outputs)

    def _supports_block_table_update(self) -> bool:
        return type(self) is Glm5NextGDNHostMetadataBuilder and is_hisparse_enabled(self.vllm_config)

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        vllm_config = prepare_glm_pcp_config(vllm_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Follower reuse already requires this exact GLM builder, HiSparse and no PCP.
        self.batch_follower_finalize = self.supports_update_block_table
        self._init_pcp_permutation(vllm_config, device, self.decode_cudagraph_max_bs)

    def build(self, *args, **kwargs):
        return self._attach_pcp_permutation(super().build(*args, **kwargs))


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
