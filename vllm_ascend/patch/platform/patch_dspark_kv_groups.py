# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Reduce DSpark hybrid KV groups within a bounded padding budget on 310P.

Adapted from singzhou/vllm-ascend commit 4be5b9453d67b2332cb6dc374fc3183d33067b7a.
Keep the installed grouping implementation as the baseline, including any
model-specific grouping and full-allocation fallback it already provides.
"""

from collections import defaultdict
from contextvars import ContextVar

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.logger import logger
from vllm.v1.kv_cache_interface import MambaSpec

DSPARK_KV_GROUP_MAX_PADDING_RATIO = 0.20
_DSPARK_GROUPING: ContextVar[bool] = ContextVar("ascend_310p_dspark_grouping", default=False)
_original_get_groups = kv_cache_utils.get_kv_cache_groups
_original_uniform_groups = kv_cache_utils._get_kv_cache_groups_uniform_page_size


def _group_cost(layer_counts, width):
    groups = sum((count + width - 1) // width for count in layer_counts)
    return groups, groups * width - sum(layer_counts)


def _select_group_width(layer_counts, baseline_width, baseline_groups, max_padding_ratio):
    """Preserve the original grouping unless an eligible choice improves it."""
    layers = sum(layer_counts)
    baseline_padding = baseline_width * baseline_groups - layers
    selected = baseline_width
    score = (baseline_groups, baseline_padding, -baseline_width)
    for width in range(1, max(layer_counts) + 1):
        groups, padding = _group_cost(layer_counts, width)
        if max_padding_ratio is None:
            eligible = padding <= baseline_padding
        else:
            eligible = padding <= max_padding_ratio * layers
        candidate = (groups, padding, -width)
        if eligible and candidate < score:
            selected, score = width, candidate
    return selected


def _dspark_uniform_groups(kv_cache_spec):
    baseline = _original_uniform_groups(kv_cache_spec)
    if not _DSPARK_GROUPING.get() or not any(isinstance(spec, MambaSpec) for spec in kv_cache_spec.values()):
        return baseline
    buckets = defaultdict(list)
    for name, spec in kv_cache_spec.items():
        buckets[spec].append(name)
    counts = [len(names) for names in buckets.values()]
    baseline_width = max(len(group.layer_names) for group in baseline)
    width = _select_group_width(counts, baseline_width, len(baseline), DSPARK_KV_GROUP_MAX_PADDING_RATIO)
    if width == baseline_width:
        return baseline
    grouped_layers = []
    for names in buckets.values():
        groups = (len(names) + width - 1) // width
        # Preserve upstream's interleaving for pipeline-parallel balance.
        grouped_layers.extend(names[index::groups] for index in range(groups))
    result = kv_cache_utils.create_kv_cache_group_specs(kv_cache_spec, grouped_layers)
    _, padding = _group_cost(counts, width)
    logger.info_once(
        "310P DSpark KV grouping: layer buckets=%s, width=%d->%d, groups=%d->%d, padding=%d/%d",
        tuple(counts),
        baseline_width,
        width,
        len(baseline),
        len(result),
        padding,
        sum(counts),
    )
    return result


def _dspark_get_groups(vllm_config, kv_cache_spec):
    speculative_config = vllm_config.speculative_config
    token = _DSPARK_GROUPING.set(speculative_config is not None and speculative_config.method == "dspark")
    try:
        return _original_get_groups(vllm_config, kv_cache_spec)
    finally:
        _DSPARK_GROUPING.reset(token)


kv_cache_utils.get_kv_cache_groups = _dspark_get_groups
kv_cache_utils._get_kv_cache_groups_uniform_page_size = _dspark_uniform_groups
