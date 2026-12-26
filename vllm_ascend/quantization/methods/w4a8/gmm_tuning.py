# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiling hints for the W4A8 MoE grouped matmul call sites.

Both CANN grouped matmul entry points used by the W4A8 MoE path take an
optional ``tuning_config`` attribute that tells the operator how many routed
tokens each local expert is expected to process, so its tiling can target the
current phase instead of a generic default:

* ``aclnnGroupedMatmulSwigluQuantWeightNzV2`` (GMM1: gate/up projection fused
  with SwiGLU and requantization) reads ``[expected_tokens, expert_count]``.
* ``aclnnGroupedMatmulV5`` (GMM2: down projection) reads the expected tokens
  per expert from the first entry of the list.

Decode batches route a few tokens across many local experts while prefill
batches route thousands, so the estimate is derived from the live batch. It is
rounded up to a power of two to keep the set of values, and therefore the
operator's tiling choices, small and stable across steps of the same phase.

GMM2 keeps the default heuristic for very small local expert counts. With
fewer than 16 local experts the default tiling already tracks the routed batch
closely and the hint was measured to regress a 2048-token batch by about 3%,
while for 16+ local experts it reduces GMM2 time by 5-24% once the per-expert
token count crosses the 128-token tile boundary.
"""

# Below this local expert count the default GMM2 tiling is already optimal
# and passing a hint can slightly regress small prefill batches.
_GMM2_MIN_EXPERTS = 16


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def expected_tokens_per_expert(num_tokens: int, num_experts: int) -> int:
    """Return a power-of-two estimate of routed tokens per local expert."""
    experts = max(1, num_experts)
    tokens = max(1, num_tokens)
    return _next_power_of_two((tokens + experts - 1) // experts)


def gmm1_tuning_config(num_tokens: int, num_experts: int) -> list[int]:
    """Tuning config for ``grouped_matmul_swiglu_quant_v2``."""
    return [expected_tokens_per_expert(num_tokens, num_experts), max(1, num_experts)]


def gmm2_tuning_config(num_tokens: int, num_experts: int) -> list[int] | None:
    """Tuning config for ``npu_grouped_matmul``, or ``None`` for small EP."""
    if num_experts < _GMM2_MIN_EXPERTS:
        return None
    return [expected_tokens_per_expert(num_tokens, num_experts)]
