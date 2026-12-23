# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.ops.recurrent_pcp import PCPGLMMetadataBuilderMixin


class Glm5NextGDNHostMetadataBuilder(PCPGLMMetadataBuilderMixin, AscendGDNHostMetadataBuilder):
    pass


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
