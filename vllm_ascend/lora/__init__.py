# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import envs


def use_batch_invariant_lora() -> bool:
    """Use the same per-token Triton projections for prefill and decode."""
    return envs.VLLM_BATCH_INVARIANT
