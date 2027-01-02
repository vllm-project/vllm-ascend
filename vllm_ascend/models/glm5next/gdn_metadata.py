# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin


class Glm5NextGDNHostMetadataBuilder(PCPRecurrentMetadataBuilderMixin, AscendGDNHostMetadataBuilder):
    @staticmethod
    def finalize_followers(followers: list) -> None:
        """Finalize follower metadata and batch output-buffer zeroing."""
        outputs = []
        for builder, metadata in followers:
            if builder._conv_output_buffer is not None:
                outputs.append(builder._conv_output_buffer)
            builder._finalize_metadata(metadata, zero_output_buffer=False)

        if len(outputs) == 1:
            outputs[0].zero_()
        elif outputs:
            torch._foreach_zero_(outputs)

    def _supports_block_table_update(self) -> bool:
        return type(self) is Glm5NextGDNHostMetadataBuilder and is_hisparse_enabled(self.vllm_config)

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Follower reuse already requires this exact GLM builder, HiSparse and no PCP.
        self.batch_follower_finalize = self.supports_update_block_table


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
