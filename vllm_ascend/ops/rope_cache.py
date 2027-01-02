# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Position-table headroom for speculative verification."""

from __future__ import annotations

# Bump whenever the mapping from model/verification state to RoPE table rows
# changes in a way that can alter tensor shapes captured by a compiled graph.
ROPE_CACHE_COMPILE_VERSION = 2


def rope_cache_extra_rows(vllm_config=None) -> int:
    """Return the extra RoPE rows needed for fixed-width verification.

    A fixed speculative decode step can look up up to
    ``2 * num_speculative_tokens`` positions beyond the model's declared
    position range.  The growth is applied only when the engine has actually
    reserved its internal verification capacity; an ordinary speculative
    deployment, including single-node MTP, must keep its original cache shape
    so precompiled graphs and their AOT cache remain valid.
    """
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except Exception:
            return 0
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    verification_capacity = getattr(scheduler_config, "decode_verification_capacity", None)
    if not isinstance(verification_capacity, int) or verification_capacity <= 0:
        return 0
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return 0
    num_speculative_tokens = getattr(speculative_config, "num_speculative_tokens", 0)
    # MagicMock-based tests expose a MagicMock here rather than an int.
    if not isinstance(num_speculative_tokens, int) or num_speculative_tokens <= 0:
        return 0
    return 2 * num_speculative_tokens


def rope_cache_compile_factors(vllm_config=None) -> dict[str, object]:
    """Return compile-cache factors for the RoPE table shape.

    vLLM's AOT and torch.compile cache hashes (and therefore ``npugraph_ex``
    cache paths) include ``VllmConfig.compile_factors()``.  The derived RoPE
    table size is not otherwise represented there, so a cache built for one
    shape could be loaded for another and fail its static shape guard.

    The cache version is always present.  A version bump therefore invalidates
    every cached graph whose RoPE shape was derived by an older implementation,
    including graphs produced by intermediate builds that changed the shape
    without changing a vLLM config field.  The row count is added only when
    verification capacity is active, since inactive configurations use the
    model's declared table length.
    """
    factors: dict[str, object] = {
        "vllm_ascend_rope_cache_version": ROPE_CACHE_COMPILE_VERSION,
    }
    extra_rows = rope_cache_extra_rows(vllm_config)
    if extra_rows > 0:
        factors["vllm_ascend_verification_rope_rows"] = extra_rows
    return factors
