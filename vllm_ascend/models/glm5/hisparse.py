# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 FlashInfer Prolog on the native HiSparse SFA lifecycle."""

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl, AscendHiSparseMetadataBuilder
from vllm_ascend.models.glm5.sfa import Glm53MLAPrologMixin, Glm53SFABackend


class Glm53HiSparseImpl(Glm53MLAPrologMixin, AscendHiSparseImpl):
    """HiSparse owns resident writes, logical TopK resolution, refill and physical attention."""


class Glm53HiSparseSFABackend(Glm53SFABackend):
    @staticmethod
    def get_builder_cls():
        return AscendHiSparseMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return Glm53HiSparseImpl
