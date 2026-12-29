# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Decide whether a shared EPLB planning cycle can be skipped."""

import math
from collections.abc import Mapping


def can_skip_rearrangement(
    window_stats: Mapping[str, tuple[float, int] | None],
    *,
    num_moe_layers: Mapping[str, int],
    window_size: int,
    threshold: float,
) -> bool:
    """Require a complete, balanced load window for every registered model.

    Pass the EP-reduced (sum of peak-to-mean ratios, valid count) from
    _compute_model_window_ratio_stats for each model. Finish all reductions
    before testing the result so a short circuit cannot skip a collective.
    """
    if not num_moe_layers or window_size <= 0 or not math.isfinite(threshold):
        return False

    for model_key, layers in num_moe_layers.items():
        stats = window_stats.get(model_key)
        if stats is None or layers <= 0:
            return False
        ratio_sum, count = stats
        # Zero-load layer/step pairs are excluded from the statistics. A partial
        # window (including warmup after a mapping change) cannot prove balance.
        if count != layers * window_size:
            return False
        # Pooling across models could hide a skewed draft behind a larger target.
        if not 1.0 <= ratio_sum / count < threshold:
            return False
    return True
