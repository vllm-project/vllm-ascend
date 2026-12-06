# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve a common prefix and the state groups an external load must restore."""

from collections.abc import Mapping, Sequence


def uses_decode_bench_history(transfer) -> bool:
    """Select synthetic restoration without changing real connector lookups."""
    if transfer is None:
        return False
    if transfer.kv_connector == "DecodeBenchConnector":
        return True
    if transfer.kv_connector != "MultiConnector":
        return False
    return any(
        child.get("kv_connector") == "DecodeBenchConnector"
        for child in transfer.kv_connector_extra_config.get("connectors", [])
    )


def resolve_hybrid_cache_prefix(
    required_hits: Sequence[int],
    restorable_hits: Mapping[int, int],
    *,
    alignment: int,
    max_cache_hit_length: int,
    external_window: int = 0,
) -> tuple[int, tuple[int, ...]]:
    """Keep exact recurrent boundaries and leave an entire missing SWA suffix."""
    if alignment <= 0 or external_window < 0 or max_cache_hit_length < 0:
        raise ValueError("Cache recovery requires positive alignment and nonnegative lengths")
    if not required_hits:
        raise ValueError("Hybrid recovery requires a non-restorable attention prefix")
    if any(hit < 0 for hit in (*required_hits, *restorable_hits.values())):
        raise ValueError("Cache-hit lengths must be nonnegative")
    local = min(max_cache_hit_length, *required_hits)
    if external_window:
        local = min(local, max(0, max_cache_hit_length - external_window))
    local -= local % alignment
    stale = tuple(group for group, hit in restorable_hits.items() if hit != local)
    return local, stale
