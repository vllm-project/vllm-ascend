# SPDX-License-Identifier: Apache-2.0
"""Bridge AscendStore failure metadata to vLLM synchronous load recovery.

Remove once https://github.com/vllm-project/vllm/issues/76149 lands.
"""

from functools import wraps

from vllm.v1.core.sched.scheduler import Scheduler


def _record_failed_loads(scheduler: Scheduler, scheduled: dict[str, int], output, meta) -> None:
    # MultiConnector wraps each child connector's aggregated worker metadata.
    children = getattr(meta, "metadata", None)
    if isinstance(children, tuple):
        for child in children:
            _record_failed_loads(scheduler, scheduled, output, child)

    invalid = getattr(meta, "invalid_block_ids_by_group", ())
    if not isinstance(invalid, tuple) or not invalid:
        return

    # A running request can restore offloaded layers without a new external
    # hit. Supply the missing snapshot, starting at the first failed block.
    # The upstream handler expands to shared owners, evicts across groups,
    # discards outputs and applies kv_load_failure_policy. update_from_output
    # retires the snapshots for this step, including these added entries.
    for req_id in scheduled:
        request = scheduler.requests.get(req_id)
        if request is None or request.is_finished() or request.num_stale_output_tokens:
            continue
        blocks = scheduler.kv_cache_manager.get_block_ids_from_first_of(req_id, invalid)
        if blocks is None:
            continue
        if req_id in output.failed_sync_recving:
            # A sibling connector may also have failed its original load.
            previous = scheduler._sync_kv_load_blocks.get(req_id)
            if previous is not None:
                blocks = tuple(a + b for a, b in zip(previous, blocks, strict=True))
        scheduler._sync_kv_load_blocks[req_id] = blocks
        output.failed_sync_recving.add(req_id)


_original_update = Scheduler.update_from_output


@wraps(_original_update)
def _update_from_output(self: Scheduler, scheduler_output, model_runner_output):
    output = model_runner_output.kv_connector_output
    if output is not None and output.kv_connector_worker_meta is not None:
        _record_failed_loads(self, scheduler_output.num_scheduled_tokens, output, output.kv_connector_worker_meta)
    return _original_update(self, scheduler_output, model_runner_output)


Scheduler.update_from_output = _update_from_output
