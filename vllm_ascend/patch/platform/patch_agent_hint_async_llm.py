# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: F821
"""vLLM v0.35.0 AsyncLLM output handler with Agent Hint filtering."""

from __future__ import annotations

from vllm.v1.engine import async_llm as _upstream_async_llm_module

globals().update(
    {
        name: value
        for name, value in vars(_upstream_async_llm_module).items()
        if name not in {"AsyncLLM", "_run_output_handler"}
    }
)


def ascend_agent_hint_run_output_handler(self):
    """Background loop: pulls from EngineCore and pushes to AsyncStreams."""
    if self.output_handler is not None:
        return

    # Ensure that the task doesn't have a circular ref back to the AsyncLLM
    # object, or else it won't be garbage collected and cleaned up properly.
    engine_core = self.engine_core
    output_processor = self.output_processor
    collect_stats = self.collect_stats
    # We use a mutable list for logger_manager so that it can be updated
    # during elastic EP scaling (see scale_elastic_ep) without creating
    # a circular reference via self.
    self._logger_ref = [self.logger_manager]
    logger_ref = self._logger_ref
    renderer = self.renderer
    # P0 multi-modal sender ("shadow") cache; None for text-only models.
    mm_processor_cache = renderer.mm_processor_cache
    chunk_size = envs.VLLM_V1_OUTPUT_PROC_CHUNK_SIZE

    async def output_handler():
        try:
            while True:
                # 1) Pull EngineCoreOutputs from the EngineCore.
                outputs = await engine_core.get_output_async()
                num_outputs = len(outputs.outputs)

                iteration_stats = (
                    IterationStats() if (collect_stats and num_outputs) else None
                )

                # Split outputs into chunks of at most
                # VLLM_V1_OUTPUT_PROC_CHUNK_SIZE, so that we don't block the
                # event loop for too long.
                engine_core_outputs = outputs.outputs
                for start in range(0, num_outputs, chunk_size):
                    end = start + chunk_size
                    outputs_slice = engine_core_outputs[start:end]
                    if mm_processor_cache is not None:
                        missing_hashes = [
                            mm_hash
                            for eco in outputs_slice
                            for mm_hash in eco.mm_cache_miss_hashes or ()
                        ]
                        # Mark before publishing errors so even queued
                        # renders invalidate before their next cache lookup.
                        renderer.queue_mm_cache_invalidations(missing_hashes)

                    # 2) Process EngineCoreOutputs.
                    processed_outputs = output_processor.process_outputs(
                        outputs_slice,
                        outputs.timestamp,
                        iteration_stats,
                        weight_version=outputs.weight_version,
                    )
                    # NOTE: RequestOutputs are pushed to their queues.
                    assert not processed_outputs.request_outputs

                    # Allow other asyncio tasks to run between chunks
                    if end < num_outputs:
                        await asyncio.sleep(0)

                    # 3) Abort any reqs that finished due to stop strings.
                    if processed_outputs.reqs_to_abort:
                        await engine_core.abort_requests_async(
                            processed_outputs.reqs_to_abort
                        )

                output_processor.update_scheduler_stats(outputs.scheduler_stats)

                # Agent Hint management responses do not represent model steps.
                if num_outputs > 0 and outputs.have_agent_hint_outputs():
                    continue

                # 4) Logging.
                # TODO(rob): make into a coroutine and launch it in
                # background thread once Prometheus overhead is non-trivial.
                if logger_ref[0]:
                    logger_ref[0].record(
                        engine_idx=outputs.engine_index,
                        scheduler_stats=outputs.scheduler_stats,
                        iteration_stats=iteration_stats,
                        mm_cache_stats=renderer.stat_mm_cache(),
                    )
        except Exception as e:
            if not isinstance(e, EngineDeadError):
                logger.exception("AsyncLLM output_handler failed.")
            elif get_elastic_ep_rank_retired():
                logger.info(
                    "[Elastic EP] Retired rank stopped receiving EngineCore outputs"
                )
            elif engine_core.resources.stop_requested:
                logger.info(
                    "Engine core gone during shutdown; output handler exiting"
                )
            else:
                logger.exception("AsyncLLM output_handler failed.")
            output_processor.propagate_error(e)

    self.output_handler = asyncio.create_task(output_handler())
