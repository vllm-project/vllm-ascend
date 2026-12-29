# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Include the verification RoPE headroom in vLLM compile cache keys.

The headroom changes the row count of the RoPE tables.  Those tables are
captured as static shapes in the compiled graphs, while vLLM's AOT cache hash
only includes configuration and environment factors.  Add the headroom to
that hash when the private verification capacity is active, so a graph from a
different headroom value cannot be loaded and fail its shape guard.
"""

from __future__ import annotations

from vllm.config import VllmConfig
from vllm.config.utils import CompileFactors

from vllm_ascend.ops.rope_cache import verification_rope_cache_compile_factors

_FACTOR_MARKER = "_vllm_ascend_verification_rope_cache_factor"


def _install_verification_rope_compile_factors() -> None:
    original = VllmConfig.compile_factors
    if getattr(original, _FACTOR_MARKER, False):
        return

    def _compile_factors(self: VllmConfig, include_version: bool = True) -> CompileFactors:
        factors = original(self, include_version)
        factors.update(verification_rope_cache_compile_factors(self))
        return factors

    setattr(_compile_factors, _FACTOR_MARKER, True)
    setattr(VllmConfig, "compile_factors", _compile_factors)  # noqa: B010


_install_verification_rope_compile_factors()
