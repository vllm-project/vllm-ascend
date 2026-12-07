# SPDX-License-Identifier: Apache-2.0
"""Conservative, host-only eligibility for the QSA full-selection prefill."""

from typing import Any

import numpy as np
import torch


def qsa_full_visible_limit(token_topk: int, compress_ratio: int) -> int:
    """Derive the full-selection bound from the indexer's model configuration."""
    if token_topk <= 0 or compress_ratio <= 0 or token_topk % compress_ratio:
        return 0
    return token_topk + compress_ratio - 1


def qsa_full_visible_prefill_eligible(
    batch: Any, config: Any, *, eager: bool, for_capture: bool, max_visible_length: int
) -> bool:
    """Use the runner's current CPU upper bound, never its historical lengths.

    MRV2 constructs seq_lens_cpu_upper_bound from num_computed_tokens plus
    num_scheduled_tokens. It includes cached prefixes and chunk history; async
    optimism can only overestimate it. Missing/unknown layouts fail closed.
    This function is called once per step, outside every QSA layer forward.
    """
    if batch is None or config is None or not eager or for_capture or max_visible_length <= 0:
        return False
    if getattr(batch, "is_dummy", True) or getattr(batch, "is_cpp_profile", False):
        return False
    if getattr(config, "speculative_config", None) is not None:
        return False
    parallel = config.parallel_config
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        return False
    if getattr(batch, "pcp", None) is not None or getattr(batch, "num_draft_tokens", 0):
        return False
    n = batch.num_reqs
    rows = batch.num_tokens
    if n <= 0 or rows <= 0:
        return False
    phases = getattr(batch, "is_prefilling_np", None)
    as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
    starts = getattr(batch, "query_start_loc_np", None)
    lengths = getattr(batch, "seq_lens_cpu_upper_bound", None)
    if not isinstance(phases, np.ndarray) or phases.ndim != 1 or len(phases) < n or not all(phases[:n]):
        return False
    if as_decode is not None and (len(as_decode) < n or any(as_decode[:n])):
        return False
    if not isinstance(starts, np.ndarray) or starts.ndim != 1 or len(starts) < n + 1:
        return False
    if starts[0] != 0 or starts[n] != rows:
        return False
    if not isinstance(lengths, torch.Tensor) or lengths.device.type != "cpu" or lengths.ndim != 1:
        return False
    if lengths.numel() < n:
        return False
    bounds = lengths[:n].tolist()
    return all(
        0 < end - start <= bound <= max_visible_length
        for start, end, bound in zip(starts[:n], starts[1 : n + 1], bounds)
    )
