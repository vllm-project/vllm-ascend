# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareRMSNorm

from vllm_ascend.ops.layernorm import AscendRMSNorm


class AscendTPAwareRMSNorm(TPAwareRMSNorm, AscendRMSNorm):
    """Keep upstream TP handling around Ascend RMSNorm initialization and dispatch."""
