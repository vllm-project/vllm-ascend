# SPDX-License-Identifier: Apache-2.0
"""Use explicit FP32 injection and residual addition at standalone HC boundaries."""

from vllm_ascend.ops.triton.qwen4_exp.hc import _fallback_hc_combine


def register(use_batch_invariant_impl):
    # At a PLE boundary the standalone fused kernel can round a residual
    # differently when the number of rows changes. Reuse the reference
    # implementation with the same injection logits and BF16 output contract.
    use_batch_invariant_impl("combine")(_fallback_hc_combine)
