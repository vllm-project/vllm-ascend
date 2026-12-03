# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm_ascend._310p.ops.layernorm import AscendRMSNorm310
from vllm_ascend.ops.transformers_rms_norm import AscendTPAwareRMSNorm


class AscendTPAwareRMSNorm310(AscendTPAwareRMSNorm, AscendRMSNorm310):
    """Keep upstream TP handling around the 310P RMSNorm implementation."""
