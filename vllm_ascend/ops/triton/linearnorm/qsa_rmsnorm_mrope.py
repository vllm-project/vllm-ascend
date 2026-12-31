# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for the QSA RMSNorm/MRoPE operator.

The implementation is model-scoped under ``qwen4_exp``.  Keep this module so
existing callers on main do not need the QSA runtime integration PR in order
to import the operator. The operator is called directly and is no longer
registered as a custom op.
"""

from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope

__all__ = ["triton_qsa_rmsnorm_mrope"]
