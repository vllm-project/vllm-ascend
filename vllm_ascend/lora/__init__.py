# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import envs


def use_batch_invariant_lora(rank: int) -> bool:
    """Use the same per-token Triton projections for rank-8 prefill and decode."""
    return rank == 8 and envs.VLLM_BATCH_INVARIANT
