# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the QSA RMSNorm/MRoPE operator.

The implementation is model-scoped under ``qwen4_exp``.  Keep this module so
existing callers on main do not need the QSA runtime integration PR in order
to import or register the operator.
"""

from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import (
    triton_qsa_rmsnorm_mrope,
    triton_qsa_rmsnorm_mrope_fake,
)

__all__ = ["triton_qsa_rmsnorm_mrope", "triton_qsa_rmsnorm_mrope_fake"]
