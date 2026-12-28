# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Adapt the upstream target verification manager to Ascend graph modes."""

from contextlib import contextmanager
from dataclasses import dataclass, fields
from types import MethodType
from typing import Any

import numpy as np
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.outputs import ModelRunnerOutput

from vllm_ascend.worker.v2.spec_decode.physical_k_profile import configure_physical_k_profiling


@dataclass(slots=True, kw_only=True)
class PhysicalKModelRunnerOutput(ModelRunnerOutput):
    physical_k_recommendation: tuple[int, int]
    physical_k_cost_saving: int | None


def attach_physical_k_recommendation(output, recommendation, cost_saving_k):
    """Carry worker feedback through the same sync or async output as the sampled tokens."""
    original = getattr(output, "model_runner_output", output)
    enriched = PhysicalKModelRunnerOutput(
        **{field.name: getattr(original, field.name) for field in fields(ModelRunnerOutput)},
        physical_k_recommendation=recommendation,
        physical_k_cost_saving=cost_saving_k,
    )
    if original is output:
        return enriched
    output.model_runner_output = enriched
    return output


def configure_piecewise_manager(manager):
    """Make one upstream manager consume Ascend PIECEWISE timings.

    Upstream seeds its step-cost tables from FULL-decode-graph dummy runs
    (``full_cudagraph=True`` samples) and profile sizes derived from the
    captured full-graph token counts. Under Plan A the target decode runs
    through PIECEWISE graphs, so there are no full graphs to price: profile
    a representative grid of piecewise batch sizes instead and price the
    drafter curve from every sample (not only ``full_cudagraph`` ones).

    Keep the object returned by the upstream factory. It owns the
    confidence buffers, copy stream, events, and validation state used by
    the rest of #47808; constructing and discarding it would allocate all
    of those resources twice during startup.
    """

    def batches_to_profile(self, capture_sizes):
        del capture_sizes
        # No FULL graphs: leave ``_cudagraph_limit`` at 0 so the cost
        # tables stay smooth (nothing pads to a captured size).
        self._cudagraph_limit = 0
        max_num_tokens = self.req_states.max_num_batched_tokens
        base_size = max(1, self.num_speculative_steps + 1)
        grid = [base_size]
        while grid[-1] < max_num_tokens:
            grid.append(min(grid[-1] * 2, max_num_tokens))
        from vllm import envs

        context_len = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
        for num_tokens in grid:
            for _ in range(3):
                yield {
                    "num_tokens": num_tokens,
                    "context_len": context_len,
                }

    def set_initial_cost_curves(self, samples):
        from collections import defaultdict

        def median_curve(points):
            grouped: dict[int, list[float]] = defaultdict(list)
            for key, value in points:
                grouped[key].append(value)
            return [(k, float(np.median(v))) for k, v in sorted(grouped.items())]

        draft_curve = median_curve((s.num_reqs, s.drafter_ms) for s in samples)
        verify_curve = median_curve((s.num_target_tokens, s.forward_ms) for s in samples)
        self.set_cost_curves(draft_curve, verify_curve)
        logger.debug("ASCEND_AV_COST_CURVES draft=%s verify=%s", draft_curve, verify_curve)

    manager.batches_to_profile = MethodType(  # type: ignore[method-assign]
        batches_to_profile, manager
    )
    manager.set_initial_cost_curves = MethodType(  # type: ignore[method-assign]
        set_initial_cost_curves, manager
    )
    return manager


@contextmanager
def adaptive_verification_gate_wrapper(
    runner_module,
    cudagraph_mode: CUDAGraphMode,
    vllm_config: Any,
):
    """Add physical-K profiling and adapt the PIECEWISE AV gate.

    PR #15098 owns the native FULL path, including graph validation, varlen
    capture and startup cost profiling.  Do not replace any of that behavior.
    PIECEWISE has no target FULL graphs to profile, so only that mode relaxes
    the upstream ``AttentionCGSupport.ALWAYS`` gate and installs the Ascend
    PIECEWISE cost-curve sampler.
    """
    original_factory = getattr(runner_module, "maybe_create_adaptive_verification_manager", None)
    if original_factory is None:
        yield
        return

    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    def relaxed_factory(**kwargs):
        if not kwargs["enable_adaptive_verification"]:
            return original_factory(**kwargs)
        if cudagraph_mode != CUDAGraphMode.PIECEWISE:
            manager = original_factory(**kwargs)
            return configure_physical_k_profiling(manager, vllm_config) if manager is not None else None
        try:
            manager = original_factory(**kwargs)
        except ValueError as exc:
            # Only the ALWAYS requirement is relaxed on Ascend; any other
            # validation failure must keep failing loudly.
            message = str(exc)
            if "AttentionCGSupport.ALWAYS" not in message and not message.startswith(
                "Adaptive verification replays decode cudagraphs whose per-request query lengths vary"
            ):
                raise
            logger.warning(
                "Relaxing the adaptive-verification AttentionCGSupport.ALWAYS "
                "gate for Ascend; decode runs through PIECEWISE graphs: %s",
                exc,
            )
            manager = None

        # Preserve the upstream manager whenever validation succeeds. If only
        # the ALWAYS gate rejected Ascend, instantiate the same upstream class
        # once, then configure either instance for PIECEWISE profiling.
        if manager is None:
            host_copy_options = {}
            if "copy_admitted_drafts_to_host" in kwargs:
                host_copy_options = {
                    "copy_admitted_drafts_to_host": kwargs["copy_admitted_drafts_to_host"],
                    "max_concurrent_batches": vllm_config.max_concurrent_batches,
                }
            manager = AdaptiveVerificationManager(
                kwargs["req_states"],
                kwargs["query_start_loc"],
                kwargs["num_bonus_tokens"],
                max_total_logits=kwargs["max_total_logits"],
                **host_copy_options,
            )
        logger.info("Using the upstream adaptive-verification manager with Ascend PIECEWISE cost profiling.")
        return configure_physical_k_profiling(
            configure_piecewise_manager(manager),
            vllm_config,
        )

    try:
        runner_module.maybe_create_adaptive_verification_manager = relaxed_factory
        yield
    finally:
        runner_module.maybe_create_adaptive_verification_manager = original_factory
