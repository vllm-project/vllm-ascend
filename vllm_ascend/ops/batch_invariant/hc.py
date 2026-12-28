# SPDX-License-Identifier: Apache-2.0
"""Restore the logit producer and the FP32 combine in the same publication group."""

from vllm_ascend.batch_invariant import BatchInvariantReplacement
from vllm_ascend.models.qwen4_exp.hc_fused import GatedResidual
from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine

_HC = "vllm.models.qwen4_exp.amd.hyperconnection"

# Reuse existing objects without decorating them or modifying their metadata.
# TextGR emits final weights. The reference combine expects logits.
residual = BatchInvariantReplacement(
    ("vllm.models.qwen4_exp.amd.model", _HC),
    "GatedResidual",
    GatedResidual,
    expected="vllm_ascend.models.qwen4_exp.hc_fused:AscendTextGatedResidual",
    contract=GatedResidual,
)
combine = BatchInvariantReplacement(
    _HC,
    "hc_combine",
    _fallback_hc_combine,
    expected="vllm_ascend.models.qwen4_exp.model:hc_combine",
)
