# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Position-table headroom for speculative verification."""

from __future__ import annotations


def rope_cache_extra_rows(vllm_config=None) -> int:
    """Return the extra RoPE rows needed for fixed-width verification.

    A fixed speculative decode step can look up up to
    ``2 * num_speculative_tokens`` positions beyond the model's declared
    position range.  The cache growth is deliberately independent of the
    engine's aligned internal allocation; only positions that can actually be
    issued need table rows.
    """
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except Exception:
            return 0
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return 0
    num_speculative_tokens = getattr(speculative_config, "num_speculative_tokens", 0)
    # MagicMock-based tests expose a MagicMock here rather than an int.
    if not isinstance(num_speculative_tokens, int) or num_speculative_tokens <= 0:
        return 0
    return 2 * num_speculative_tokens
