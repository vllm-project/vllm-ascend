# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in decoder-local prefix-cache admission.

Select DecoderAppendPrefillScheduler or AsyncDecoderAppendPrefillScheduler
via scheduler_cls. Only requests with sampling_params.extra_args containing
require_decoder_cache_hit=1 are subject to admission. A usable local prefix is
required before scheduling prefill; other requests retain upstream behavior.

The ordinary schedulers use the upstream waiting loop. Local admission runs
before connector matching and KV allocation; a rejection is delivered when
its scheduler output completes.

DyntraLB is currently unsupported: it requires Decoder instances to execute
decode-only work, while this scheduler also executes append-prefill on Decoders.
Recompute variants share admission here and reuse RecomputeScheduler.schedule().
A preempted request with live offload state can restore its own KV without a
new local cache hit. Failed recovery preserves the no-replay-after-output
contract. Other Ascend scheduler policies are not composed here. This module does not
install global patches or change the API server's terminal-event handling.
"""

from collections import defaultdict
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler as _SchedulerBase
else:
    _SchedulerBase = object


# The standalone proxy consumes these stop reasons. Valid stop token IDs are nonnegative.
DECODER_CACHE_MISS = -1
DECODER_CACHE_LOST_AFTER_OUTPUT = -2


class DecoderCacheAdmissionMixin(_SchedulerBase):
    """Shared local admission and batch-scoped terminal output handling."""

    def __init__(self, *args, **kwargs) -> None:
        # Scheduler policy compatibility is validated in platform._check_ascend_config.
        super().__init__(*args, **kwargs)
        # Requests awaiting a terminal cache-rejection output when their batch
        # completes. Keep them out of later scheduling passes in the meantime.
        # Store the Request identity so a reused request ID is not rejected.
        self._pending_decoder_cache_rejections: dict[str, Request] = {}
        # EngineCore retains each SchedulerOutput until update_from_output, so
        # its identity can key this local request list without storing it again.
        self._decoder_cache_rejection_batches: dict[int, list[Request]] = {}

    @staticmethod
    def _requires_decoder_cache_hit(request: Request) -> bool:
        params = request.sampling_params
        return params is not None and (params.extra_args or {}).get("require_decoder_cache_hit") == 1

    def _get_local_prefix_cache_hit(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        if not self._requires_decoder_cache_hit(request):
            return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        # Callers (RecomputeScheduler.schedule and DecoderAppendPrefillScheduler)
        # must pass max_cache_hit_length already bounded by aux_output_connector
        # and prefill_chunk_alignment.
        # Divergent hybrid hits are only valid with connector assistance. Use
        # the common resumable boundary for a strictly local request instead.
        blocks, num_local, shared_boundary = self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
        return blocks, num_local, shared_boundary, False

    def _should_reject_decoder_cache_miss(self, request: Request, local_hits: int) -> bool:
        # A local hit must save work after rebuilding the SWA replay window.
        return self._requires_decoder_cache_hit(request) and local_hits <= getattr(self, "prefix_replay_tokens", 0)

    def _is_pending_decoder_cache_rejection(self, request: Request) -> bool:
        return self._pending_decoder_cache_rejections.get(request.request_id) is request

    def _record_decoder_cache_rejections(self, output: SchedulerOutput, requests: list[Request]) -> None:
        if requests:
            # Each schedule call creates a new list; retain this batch's list until completion.
            self._decoder_cache_rejection_batches[id(output)] = requests

    def _finish_decoder_cache_rejections(self, output: SchedulerOutput) -> dict[int, list[EngineCoreOutput]]:
        requests = self._decoder_cache_rejection_batches.pop(id(output), None)
        results: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        if requests is None:
            return results
        request_ids = []
        for request in requests:
            request_id = request.request_id
            if self._is_pending_decoder_cache_rejection(request):
                del self._pending_decoder_cache_rejections[request_id]
            if self.requests.get(request_id) is request:
                request_ids.append(request_id)
        for request in self.finish_requests(request_ids, RequestStatus.FINISHED_STOPPED):
            results[request.client_index].append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[],
                    finish_reason=request.get_finished_reason(),
                    stop_reason=(DECODER_CACHE_LOST_AFTER_OUTPUT if request.num_output_tokens else DECODER_CACHE_MISS),
                    events=request.take_events(),
                    trace_headers=request.trace_headers,
                )
            )
        return results

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        # Finish before upstream collects finished IDs and scheduler stats, but
        # only when this batch completes; earlier in-flight batches keep their
        # normal output and deferred-free ordering.
        rejections = self._finish_decoder_cache_rejections(scheduler_output)
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        for client_index, rejected_outputs in rejections.items():
            outputs.setdefault(client_index, EngineCoreOutputs()).outputs.extend(rejected_outputs)
        return outputs


class DecoderAppendPrefillScheduler(DecoderCacheAdmissionMixin, Scheduler):
    """Reject decoder-local cache misses without scheduling their prefill."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._step_rejections: list[Request] = []
        self._admitted_prefix: tuple[Request, tuple[KVCacheBlocks, int, int, bool]] | None = None
        self._running_lora_ids: set[int] = set()
        self._lora_scan_step = -1
        self._lora_scan_offset = 0

    def _running_loras_for_admission(self) -> set[int]:
        if self._lora_scan_step != self.current_step:
            self._running_lora_ids.clear()
            self._lora_scan_offset = 0
            self._lora_scan_step = self.current_step

        # During the upstream waiting loop, running only grows by appending
        # admitted requests, including ones that bypass local cache admission.
        count = len(self.running)
        for index in range(self._lora_scan_offset, count):
            lora = self.running[index].lora_request
            if lora is not None and lora.lora_int_id > 0:
                self._running_lora_ids.add(lora.lora_int_id)
        self._lora_scan_offset = count
        return self._running_lora_ids

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        self._admitted_prefix = None
        if self._is_pending_decoder_cache_rejection(request) or not super()._handle_blocked_waiting_request(request):
            return False
        if request.num_computed_tokens or not self._requires_decoder_cache_hit(request):
            return True
        # The upstream loop checks these before its prefix lookup. A request
        # deferred for stale output or LoRA capacity must not be rejected yet.
        if request.num_stale_output_tokens and not request.drop_stale_output:
            return False
        if self.lora_config and request.lora_request:
            running_loras = self._running_loras_for_admission()
            if (
                len(running_loras) == self.lora_config.max_loras
                and request.lora_request.lora_int_id not in running_loras
            ):
                return False

        if request.resumable and self.num_hash_lookahead_tokens:
            request.block_hashes.clear()
            request.update_block_hashes()
        # Match the upstream waiting loop before admitting a cached prefix.
        max_cache_hit_length = (
            self.aux_output_connector.max_cache_hit(request) if self.aux_output_connector is not None else None
        )
        if getattr(self, "prefill_chunk_alignment", 1) > 1:
            max_cache_hit_length = max(0, request.get_max_cache_hit_length(max_cache_hit_length) - 1)
        prefix = super()._get_local_prefix_cache_hit(request, max_cache_hit_length)
        if self._should_reject_decoder_cache_miss(request, prefix[1]):
            self._pending_decoder_cache_rejections[request.request_id] = request
            self._step_rejections.append(request)
            return False
        # Hand the checked blocks to the same visit's upstream lookup. An
        # allocation retry must consult the cache again after possible eviction.
        self._admitted_prefix = (request, prefix)
        return True

    def _get_local_prefix_cache_hit(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        admitted = self._admitted_prefix
        self._admitted_prefix = None
        if admitted is not None and admitted[0] is request:
            return admitted[1]
        return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        self._admitted_prefix = None
        self._record_decoder_cache_rejections(scheduler_output, self._step_rejections)
        self._step_rejections = []


class AsyncDecoderAppendPrefillScheduler(AsyncScheduler, DecoderAppendPrefillScheduler):
    """Admission with upstream async placeholders and stale-output handling."""


class DecoderAppendPrefillRecomputeScheduler(DecoderCacheAdmissionMixin, RecomputeScheduler):
    """Apply admission to new requests and preserve same-request KV restore."""

    def _is_restoring_decoder_request(self, request: Request) -> bool:
        if not request.num_preemptions:
            return False
        has_state = getattr(self.connector, "has_preempted_request", None)
        if has_state is not None:
            return bool(has_state(request.request_id))
        # MultiConnector exposes its children without requiring a recovery hook
        # on the wrapper. Only live state for this same request permits restore.
        return any(
            hook(request.request_id)
            for connector in getattr(self.connector, "sub_connectors", ())
            if (hook := getattr(connector, "has_preempted_request", None)) is not None
        )

    def _can_admit_local_prefix(self, request: Request, local_hits: int) -> bool:
        if self._is_restoring_decoder_request(request):
            return True
        if self._should_reject_decoder_cache_miss(request, local_hits):
            self._pending_decoder_cache_rejections[request.request_id] = request
            self.rejected_requests.append(request)
            return False
        return True

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        failed = request.request_id in self.failed_recving_kv_req_ids
        super()._update_waiting_for_remote_kv(request)
        if failed and self._requires_decoder_cache_hit(request):
            # Never turn a failed restore into an implicit local full prefill.
            self._pending_decoder_cache_rejections[request.request_id] = request
            self.rejected_requests.append(request)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.rejected_requests: list[Request] = []
        output = super().schedule(throttle_prefills)
        self._record_decoder_cache_rejections(output, self.rejected_requests)
        return output


class AsyncDecoderAppendPrefillRecomputeScheduler(AsyncScheduler, DecoderAppendPrefillRecomputeScheduler):
    pass
