# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Configuration policy for the upstream Inkling 2 Mini adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

DSPARK_DRAFT_TOKENS = 7


def is_inkling2_mini(vllm_config: VllmConfig) -> bool:
    hf_config = getattr(vllm_config.model_config, "hf_config", None)
    return getattr(hf_config, "model_type", None) == "inkling2_loop"


def configure_inkling2_mini(vllm_config: VllmConfig) -> None:
    if not is_inkling2_mini(vllm_config):
        return

    from vllm_ascend.device.device_config import is_950

    if not is_950():
        raise ValueError("Inkling 2 Mini requires Ascend A5.")

    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON:
        raise ValueError("Inkling 2 Mini requires Triton for KV cache writes.")

    spec = vllm_config.speculative_config
    if spec is None:
        return
    if spec.method != "dspark" or spec.num_speculative_tokens != DSPARK_DRAFT_TOKENS:
        raise ValueError("Inkling 2 Mini uses the bundled seven-token DSpark draft.")
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        raise ValueError("Inkling 2 Mini DSpark on Ascend requires tensor parallel size 1.")
    spec.enforce_eager = True
