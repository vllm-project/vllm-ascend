# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bind Kimi's request-indexed RecoverSSM records to Ascend commit kernels."""

from vllm_ascend.models.glm5next.recoverssm_metadata import AscendKDARecoverSSMMetadataBuilder
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin


class AscendKimiKDARecoverSSMMetadataBuilder(PCPRecurrentMetadataBuilderMixin, AscendKDARecoverSSMMetadataBuilder):
    """Apply Kimi PCP permutations to the shared Ascend KDA metadata."""
