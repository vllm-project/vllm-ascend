# SPDX-License-Identifier: Apache-2.0
"""Version-specific encoder cache calls shared by Ascend schedulers."""

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

from vllm_ascend.utils import vllm_version_is


def plan_encoder_inputs(
    scheduler: Scheduler,
    request: Request,
    num_computed_tokens: int,
    num_new_tokens: int,
    encoder_compute_budget: int,
    shift_computed_tokens: int,
    publication_inputs: list[int] | None = None,
) -> tuple[list[int], int, int, list[int], list[int], list[tuple[str, int]]]:
    if vllm_version_is("0.34.0"):
        result = scheduler._try_schedule_encoder_inputs(
            request,
            num_computed_tokens,
            num_new_tokens,
            encoder_compute_budget,
            shift_computed_tokens=shift_computed_tokens,
        )
        return (*result, [])
    return scheduler._plan_encoder_inputs(
        request,
        num_computed_tokens,
        num_new_tokens,
        encoder_compute_budget,
        shift_computed_tokens=shift_computed_tokens,
        publication_inputs=publication_inputs,
    )


def release_skipped_encoder_cache_hits(scheduler: Scheduler, request: Request) -> None:
    # Mismatch cleanup owns the references until the error is reported.
    if (
        request.has_encoder_inputs
        and not scheduler.is_encoder_decoder
        and request.request_id not in scheduler.encoder_cache_mismatch_reqs
    ):
        scheduler.encoder_cache_manager.free(request)


def allocate_encoder_inputs(
    scheduler: Scheduler,
    request: Request,
    local_input_ids: list[int],
    external_load_ids: list[int],
    duplicate_input_ids: list[int],
    pending_evictions: list[tuple[str, int]],
) -> None:
    if not vllm_version_is("0.34.0"):
        scheduler._allocate_encoder_inputs(
            request, local_input_ids, external_load_ids, duplicate_input_ids, pending_evictions
        )
        return

    scheduler._allocate_encoder_inputs(request, local_input_ids + external_load_ids, duplicate_input_ids)


def build_encoder_connector_meta(scheduler: Scheduler, scheduler_output: SchedulerOutput) -> None:
    connector = scheduler.ec_connector
    if connector is None:
        return

    if not vllm_version_is("0.34.0"):
        # Reserve saves only after same-step preemption has finalized the batch.
        for request_id, input_ids in scheduler_output.scheduled_encoder_inputs.items():
            request = scheduler.requests[request_id]
            for input_id in input_ids:
                connector.commit_local_encode(request, input_id)
    scheduler_output.ec_connector_metadata = connector.build_connector_meta(scheduler_output)
