# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional causal FlashKDA provider for single-sequence Ling A3 prefill."""

import logging
from functools import lru_cache
from importlib import import_module
from inspect import signature

HEAD_DIM = 128
CHUNK_SIZE = 64


@lru_cache(maxsize=1)
def _load_provider():
    for provider_name in ("vllm_ascend.third_party.flash_kda_npu", "flash_kda_npu"):
        try:
            provider = import_module(provider_name)
        except ModuleNotFoundError as exc:
            if exc.name != provider_name:
                raise
            continue

        if not getattr(provider, "LING_A3_K2_STREAM_FIX", False):
            continue
        ascendc = import_module(f"{provider_name}.ascendc")
        forward = ascendc.kda_fwd_ascendc
        if ascendc.CHUNK == CHUNK_SIZE and "beta_is_preprocessed" in signature(forward).parameters:
            logging.getLogger(__name__).info("Using causal AscendC FlashKDA for Ling A3 prefill")
            return forward
    return None


def run_flash_kda_prefill(q, k, v, raw_gate, beta, initial_state, a_log, dt_bias, lower_bound):
    """Run FlashKDA when a compatible provider is installed."""
    forward = _load_provider()
    if forward is None:
        return None
    heads = q.shape[-2]
    return forward(
        q,
        k,
        v,
        raw_gate,
        beta,
        scale=HEAD_DIM**-0.5,
        initial_state=initial_state,
        output_final_state=True,
        A_log=a_log.reshape(heads),
        bias=dt_bias.reshape(heads, HEAD_DIM),
        lower_bound=lower_bound,
        beta_is_preprocessed=True,
    )
