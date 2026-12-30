# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply Ascend's per-step pool budget before core selects encoder inputs."""

from functools import partial, wraps
from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler


def _plan_with_pool_budget(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
    connector = self.ec_connector
    scheduler = getattr(connector, "_scheduler", None)
    planner = getattr(scheduler, "plan_pool_inputs", None)
    if planner is not None:
        # Load EC-only interfaces lazily; ordinary/older core deployments do not need them.
        from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import AscendECMooncakeScheduler

        if isinstance(scheduler, AscendECMooncakeScheduler) and scheduler._is_producer:
            return planner(
                self.encoder_cache_manager, request, partial(_plan_encoder_inputs, self, request, *args, **kwargs)
            )
    return _plan_encoder_inputs(self, request, *args, **kwargs)


# Patch the defining base so existing async/balance subclasses inherit the hook.
# Older cores without demand-load planning retain their existing behavior.
_scheduler_base = next((base for base in Scheduler.__mro__ if "_plan_encoder_inputs" in vars(base)), None)
if _scheduler_base is not None:
    _plan_encoder_inputs = _scheduler_base._plan_encoder_inputs
    _scheduler_base._plan_encoder_inputs = wraps(_plan_encoder_inputs)(_plan_with_pool_budget)
