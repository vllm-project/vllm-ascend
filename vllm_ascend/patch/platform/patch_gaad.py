# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Scheduler hooks for Grammar-as-a-Drafter (``additional_config["gaad"]``).

Inactive unless the ``gaad`` entry is set: the hooks look the config up once
per scheduler and delegate directly to the original method when unset.
"""

from __future__ import annotations

import functools
from typing import Any

from vllm.logger import logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds

from vllm_ascend.gaad.gaad_config import GaadConfig
from vllm_ascend.gaad.planner import GrammarDrafter

_PATCHED_ATTR = "_vllm_ascend_gaad_patched"
_DRAFTER_ATTR = "_vllm_ascend_gaad_drafter"
_UNSET = object()


def _get_drafter(scheduler: Any) -> GrammarDrafter | None:
    drafter = scheduler.__dict__.get(_DRAFTER_ATTR, _UNSET)
    if drafter is _UNSET:
        drafter = None
        config = GaadConfig.from_vllm_config(getattr(scheduler, "vllm_config", None))
        if config is not None and scheduler.num_spec_tokens > 0:
            # check_and_update_config turns async scheduling off for GaaD; the
            # planner needs the grammar state committed by the previous step.
            assert not scheduler.scheduler_config.async_scheduling, "GaaD needs async_scheduling=False"
            drafter = GrammarDrafter(scheduler.num_spec_tokens, config.fast, scheduler.structured_output_manager)
            logger.info(
                "GaaD on: mode=%s, row width %d, model drafter fills %d slots.",
                config.mode,
                scheduler.num_spec_tokens,
                config.num_draft_tokens(scheduler.num_spec_tokens),
            )
        setattr(scheduler, _DRAFTER_ATTR, drafter)
    return drafter


def _patch_scheduler_for_gaad() -> None:
    if getattr(Scheduler, _PATCHED_ATTR, False):
        return
    original_update_draft_token_ids = Scheduler.update_draft_token_ids
    original_get_grammar_bitmask = Scheduler.get_grammar_bitmask

    @functools.wraps(original_update_draft_token_ids)
    def update_draft_token_ids(self: Scheduler, draft_token_ids: DraftTokenIds) -> None:
        drafter = _get_drafter(self)
        if drafter is None:
            original_update_draft_token_ids(self, draft_token_ids)
            return
        drafter.begin_round()
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                continue
            if request.is_prefill_chunk:
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue
            if request.use_structured_output:
                request.spec_token_ids = spec_token_ids
                if not drafter.plan(request):
                    request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(request, spec_token_ids)
            else:
                request.spec_token_ids = spec_token_ids

    @functools.wraps(original_get_grammar_bitmask)
    def get_grammar_bitmask(self: Scheduler, scheduler_output: SchedulerOutput) -> Any:
        grammar_output = original_get_grammar_bitmask(self, scheduler_output)
        drafter = _get_drafter(self)
        if grammar_output is not None and drafter is not None and drafter.fast:
            drafter.force_grammar_slots(
                grammar_output.grammar_bitmask,
                grammar_output.structured_output_request_ids,
                scheduler_output.scheduled_spec_decode_tokens,
            )
        return grammar_output

    Scheduler.update_draft_token_ids = update_draft_token_ids
    Scheduler.get_grammar_bitmask = get_grammar_bitmask
    setattr(Scheduler, _PATCHED_ATTR, True)


_patch_scheduler_for_gaad()
