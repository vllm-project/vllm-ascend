# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.model_executor.layers.fused_moe.expert_substitution import SubstitutedRoutedExperts
from vllm.model_executor.models.gpt_oss import GptOssRoutedExperts
from vllm.model_executor.models.transformers.moe import TransformersMoERunner, TransformersRoutedExperts

from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts


class AscendGptOssRoutedExperts(GptOssRoutedExperts, AscendRoutedExperts):
    """Preserve GPT-OSS checkpoint loading and Ascend expert execution."""


class AscendSubstitutedRoutedExperts(SubstitutedRoutedExperts, AscendRoutedExperts):
    """Preserve expert-substitution weight loading and Ascend expert execution."""


class AscendTransformersRoutedExperts(TransformersRoutedExperts, AscendRoutedExperts):
    """Preserve Transformers loading and its externally supplied routing."""


class AscendTransformersMoERunner(TransformersMoERunner, AscendMoERunner):
    """Preserve Transformers' forward signature and Ascend's execution path."""
