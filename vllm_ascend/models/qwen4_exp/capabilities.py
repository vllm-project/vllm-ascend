# SPDX-License-Identifier: Apache-2.0
"""Feature gates shared by Qwen4Exp model components."""

import os


def _env_enabled(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "no", "off")


def use_fused_shared_gate_quant() -> bool:
    """Item 1: Fuse/pre-enqueue MoE shared-expert gate projection before Down."""
    return _env_enabled("VLLM_ASCEND_FUSED_SHARED_GATE_QUANT", "1")


def use_fast_mtp_hidden_buffer() -> bool:
    """Item 4: Record MTP target hidden states via custom op without full-buffer slice_scatter."""
    return _env_enabled("VLLM_ASCEND_QWEN4EXP_FAST_MTP_BUFFER", "1")


def use_mtp_local_argmax() -> bool:
    """Item 5a: Use vocab-parallel local argmax reduction for greedy MTP draft steps."""
    return _env_enabled("VLLM_ASCEND_MTP_LOCAL_ARGMAX", "1")


def use_qwen4exp_lmhead_nz() -> bool:
    """Item 5b: Convert untied unquantized BF16/FP16 lm_head weights in-place to FRACTAL_NZ."""
    return _env_enabled("VLLM_ASCEND_QWEN4EXP_LMHEAD_NZ", "1")


def use_fused_step_metadata() -> bool:
    """Item 6a: Use Ascend Triton kernels for QSA indexer, GBSA, and PLE step metadata."""
    return _env_enabled("VLLM_ASCEND_QWEN4EXP_FUSED_STEP_META", "1")


def use_fused_mtp_entry() -> bool:
    """Item 6b: Merge MTP fc_embedding and fc_hidden TP AllGather into one collective."""
    return _env_enabled("VLLM_ASCEND_QWEN4EXP_FUSED_MTP_ENTRY", "1")
