# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareRMSNorm

from vllm_ascend._310p.ops.layernorm import AscendRMSNorm310


class AscendTPAwareRMSNorm310(TPAwareRMSNorm, AscendRMSNorm310):
    """Keep upstream TP handling around the 310P RMSNorm implementation."""
