# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Model-agnostic hooks for ``decode_backend="latency_specialized"`` (vLLM RFC #60904)."""

from __future__ import annotations

from typing import Any


def create_decode_runtime(runner: Any) -> Any | None:
    from vllm_ascend.models.deepseek_v41.low_latency import is_specialized_decode_enabled

    if not is_specialized_decode_enabled():
        return None
    from vllm_ascend.models.deepseek_v41.low_latency.runtime import LowLatencyDecodeRuntime

    return LowLatencyDecodeRuntime.maybe_create(runner)


def create_graph_policy(manager: Any) -> Any:
    from vllm_ascend.models.deepseek_v41.low_latency.runtime import LowLatencyGraphPolicy

    return LowLatencyGraphPolicy(manager)


def should_skip_compiled_graph(*, has_target_policy: bool, is_draft_model: bool, is_draft_prefill: bool, num_tokens: int) -> bool:
    from vllm_ascend.models.deepseek_v41.low_latency.runtime import LowLatencyGraphPolicy

    return LowLatencyGraphPolicy.should_skip_compiled(
        has_target_policy=has_target_policy, is_draft_model=is_draft_model, is_draft_prefill=is_draft_prefill, num_tokens=num_tokens
    )


def create_speculator_hook(speculator: Any) -> Any:
    from vllm_ascend.models.deepseek_v41.low_latency.spec_decode import LowLatencyDSparkController

    return LowLatencyDSparkController(speculator)


def create_metadata_replay_cache() -> Any:
    from vllm_ascend.models.deepseek_v41.low_latency.runtime import MetadataReplayCache

    return MetadataReplayCache()


def resolve_short_graph_bound(batch: Any, metadata: Any, mode: Any) -> int | None:
    from vllm_ascend.models.deepseek_v41.low_latency import is_specialized_decode_enabled

    if not is_specialized_decode_enabled():
        return None
    from vllm_ascend.models.deepseek_v41.low_latency.attention import short_graph_bound

    return short_graph_bound(batch, metadata, mode)
