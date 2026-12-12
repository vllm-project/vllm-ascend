# SPDX-License-Identifier: Apache-2.0
"""Confirmed remote prompt-tail admission for Qwen MXFP4 decode."""

from dataclasses import dataclass, field
from typing import Any
from weakref import WeakSet

from vllm.v1.request import Request, RequestStatus

from vllm_ascend.core import recompute_scheduler as base


@dataclass
class QsaSchedulerOutput(base.RecomputeSchedulerOutput):
    pd_remote_prompt_tail_req_ids: set[str] = field(default_factory=set)


class _QsaRemotePromptTails:
    output_cls = QsaSchedulerOutput

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Keep promoted requests through admission deferrals without retaining canceled requests.
        self._pd_remote_prompt_tails: WeakSet[Request] = WeakSet()

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        # Observe the receive before the upstream handler removes its result.
        # Requiring N-1 on both sides excludes stateless full-prompt loads.
        req_id = request.request_id
        params = request.sampling_params
        tail_position = request.num_prompt_tokens - 1
        candidate = (
            self.has_mamba_layers
            and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and req_id in self.finished_recving_kv_req_ids
            and req_id not in self.failed_recving_kv_req_ids
            and tail_position > 0
            and request.num_computed_tokens == tail_position
            and request.num_preemptions == 0
            and request.num_output_tokens == 0
            and request.prompt_token_ids is not None
            and request.prompt_embeds is None
            and not request.resumable
            and params is not None
            and params.prompt_logprobs is None
            and getattr(params, "prompt_logprob_token_ids", None) is None
        )
        super()._update_waiting_for_remote_kv(request)
        if candidate and request.num_computed_tokens == tail_position:
            self._pd_remote_prompt_tails.add(request)

    def _update_after_schedule(self, output: QsaSchedulerOutput) -> None:
        # The base scheduler advances request positions here. Check the
        # pre-update position against the confirmed receive at admission.
        if self._pd_remote_prompt_tails:
            for new in output.scheduled_new_reqs:
                req_id = new.req_id
                request = self.requests[req_id]
                if request not in self._pd_remote_prompt_tails:
                    continue
                self._pd_remote_prompt_tails.discard(request)
                real_tokens = output.num_scheduled_tokens[req_id] - len(
                    output.scheduled_spec_decode_tokens.get(req_id, ())
                )
                if (
                    request.num_preemptions == 0
                    and request.num_output_tokens == 0
                    and request.num_computed_tokens == request.num_prompt_tokens - 1
                    and real_tokens == 1
                ):
                    output.pd_remote_prompt_tail_req_ids.add(req_id)
        super()._update_after_schedule(output)


class RecomputeScheduler(_QsaRemotePromptTails, base.RecomputeScheduler):
    pass


class AsyncRecomputeScheduler(_QsaRemotePromptTails, base.AsyncRecomputeScheduler):
    pass


class DyntraLBRecomputeScheduler(_QsaRemotePromptTails, base.DyntraLBRecomputeScheduler):
    pass


class AsyncDyntraLBRecomputeScheduler(_QsaRemotePromptTails, base.AsyncDyntraLBRecomputeScheduler):
    pass
