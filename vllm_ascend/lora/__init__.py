# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import envs


def use_batch_invariant_lora() -> bool:
    """Return whether to enable batch-invariant LoRA execution."""
    return envs.VLLM_BATCH_INVARIANT
