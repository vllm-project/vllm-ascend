# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant attention adapters selected during model construction."""

import torch


def validate_attention_config(config, backend: str) -> None:
    """Check shared requirements without looking at model names or layer counts."""
    parallel = config.parallel_config
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        raise ValueError(f"{backend} batch invariance does not support context parallelism")
    if config.speculative_config is not None:
        raise ValueError(f"{backend} batch invariance does not support speculative decoding")
    if config.model_config.dtype != torch.bfloat16 or config.model_config.quantization is not None:
        raise ValueError(f"{backend} batch invariance requires unquantized BF16 weights")
