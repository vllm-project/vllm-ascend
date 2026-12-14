# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Install a config-gated constructor hook in each EngineCore process."""

from vllm.v1.core.sched import scheduler as scheduler_module

from vllm_ascend.core.scheduler_admission_diagnostics import install_scheduler_admission_diagnostics

# The public name may already be BalanceScheduler. Find the original ancestor
# shared by ordinary, async, balance and recompute scheduler implementations.
_BASE_SCHEDULER = next(
    (
        cls
        for cls in scheduler_module.Scheduler.__mro__
        if cls.__module__ == "vllm.v1.core.sched.scheduler" and cls.__name__ == "Scheduler"
    ),
    None,
)
if _BASE_SCHEDULER is not None:
    install_scheduler_admission_diagnostics(_BASE_SCHEDULER)
