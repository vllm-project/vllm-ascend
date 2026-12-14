# SPDX-License-Identifier: Apache-2.0
"""Schedule Mooncake V1 layerwise registrations and producer transfers."""

import logging
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import logger
from vllm.utils.math_utils import round_down
from vllm.utils.network_utils import get_ip
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_ascend.core.kv_cache_compat import get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base.scheduler import (
    MooncakeConnectorSchedulerBase,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.block_selection import (
    group_unique_specs,
    has_attn_mamba_hybrid_cache,
    hybrid_prefill_token_count,
    trim_hybrid_remote_block_ids,
    truncate_request_for_hybrid_prefill,
    truncate_request_for_prefill,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.endpoints import layerwise_scheduler_base_port
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import get_external_request_id
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import (
    METASERVER_CONNECT_ATTEMPTS,
    METASERVER_READ_TIMEOUT_SECONDS,
    MetaserverClient,
    MetaserverError,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    ReqMeta,
    SendReqInfo,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


class MooncakeLayerwiseConnectorScheduler(MooncakeConnectorSchedulerBase):
    """Implementation of Scheduler side methods"""

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, engine_id: str):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.block_size = [get_group_layout(group).block_size for group in kv_cache_config.kv_cache_groups]
        self.engine_id = engine_id
        logger.info("Initializing Mooncake Scheduler %s", engine_id)

        self.side_channel_host = get_ip()

        # disable prefill context parallel on decoder nodes
        if vllm_config.kv_transfer_config.is_kv_consumer:
            assert vllm_config.parallel_config.prefill_context_parallel_size == 1, (
                "Prefill context parallel is not support on decoder nodes"
            )

        # Handshake base port
        self.side_channel_port = layerwise_scheduler_base_port(
            kv_port=vllm_config.kv_transfer_config.kv_port,
            dp_rank=vllm_config.parallel_config.data_parallel_rank,
            tp_size=vllm_config.parallel_config.tensor_parallel_size,
        )

        # Requests that need to start recv.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[str, tuple[Request, list[int], list[list[int]]]] = {}
        self._reqs_need_send_layerwise: dict[str, SendReqInfo] = {}
        self._cancelled_sends: dict[str, ReqMeta] = {}
        self.need_truncate = has_attn_mamba_hybrid_cache(kv_cache_config)
        self._state_groups = frozenset(
            idx
            for idx, group in enumerate(kv_cache_config.kv_cache_groups)
            if any(isinstance(spec, MambaSpec) for spec in group_unique_specs(group))
        )
        self.executor = ThreadPoolExecutor(32)
        self.metaserver_client = MetaserverClient(vllm_config)
        self._metaserver_futures: dict[str, Future[None]] = {}
        self._prefill_claims: dict[str, tuple[str, dict, Future]] = {}
        self._abandon_futures: set[Future] = set()
        self._shutdown_complete = False

    def shutdown(self) -> None:
        """Idempotent best-effort shutdown: close the metaserver client, then stop the executor."""
        if getattr(self, "_shutdown_complete", False):
            return
        self._shutdown_complete = True
        # During an immediate shutdown finish_requests can enqueue the last
        # abandon behind an in-flight claim. Drain only these acknowledgements
        # before closing the client and cancelling remaining registrations.
        for req_id in list(getattr(self, "_prefill_claims", {})):
            self._abandon_prefill(req_id)
        pending: set[Future] = getattr(self, "_abandon_futures", set()).copy()
        # A healthy backlog can take several rounds of the executor pool.
        # Bound the time without progress, independently of the queue depth.
        while pending:
            done, pending = wait(pending, timeout=METASERVER_READ_TIMEOUT_SECONDS, return_when=FIRST_COMPLETED)
            if not done:
                logger.warning("Timed out relinquishing %d pending prefill claims", len(pending))
                break
        try:
            self.metaserver_client.close()
        except Exception as error:
            logger.warning("Failed to close layerwise metaserver client. error=%s. ", error)
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        except Exception as error:
            logger.warning("Failed to shutdown layerwise scheduler executor. error=%s. ", error)
        getattr(self, "_metaserver_futures", {}).clear()
        getattr(self, "_prefill_claims", {}).clear()
        logger.info("MooncakeLayerwiseConnectorScheduler shutdown complete. engine_id=%s", self.engine_id)

    @staticmethod
    def _request_params(request: "Request") -> dict[str, Any] | None:
        """Resolve a proxy batch before reading or mutating any child state."""
        params = request.kv_transfer_params
        if params is None or "batch_kv_transfer_params" not in params:
            return params
        # vLLM gives every prompt the same top-level parameters. The top-level
        # destination belongs to the first child and is never a safe fallback.
        batch = params["batch_kv_transfer_params"]
        child_id = get_external_request_id(request.request_id)
        child = batch.get(child_id) if isinstance(batch, dict) else None
        if not isinstance(child, dict) or not child.get("do_remote_decode"):
            raise ValueError(f"Missing layerwise transfer parameters for child {child_id!r}")
        request.kv_transfer_params = child.copy()
        return request.kv_transfer_params

    def on_new_request(self, request: "Request") -> None:
        # The cache lookup must reserve a forward token *after* truncation.
        # Otherwise a warm N - 1 prefix can cover the entire producer prompt.
        params = self._request_params(request)
        if not params:
            return
        if (params.get("do_remote_decode") or params.get("prefill_claim")) and self.need_truncate:
            request.kv_transfer_params = params.copy()
            truncate_request_for_prefill(
                request,
                hash_block_size=self.kv_cache_config.hash_block_size,
                num_hash_lookahead_tokens=self.vllm_config.num_hash_lookahead_tokens,
            )
        # Run the lookup while P waits for a scheduler slot. An engine
        # that rejects a request still enqueues it before aborting it.
        if (
            params.get("prefill_claim")
            and not getattr(request, "abort_immediately", False)
            and request.request_id not in self._prefill_claims
        ):
            url = params["metaserver"]
            message = {"prefill_claim": params["prefill_claim"], "claim_id": uuid4().hex}
            self._prefill_claims[request.request_id] = url, message, self._submit_metaserver(url, message)

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).
        """

        params = self._request_params(request)
        if params and params.get("prefill_claim"):
            if getattr(request, "abort_immediately", False):
                return 0, False
            if request.request_id not in self._prefill_claims:
                self.on_new_request(request)
                params = request.kv_transfer_params
                assert params is not None
            _, _, future = self._prefill_claims[request.request_id]
            if not future.done():
                return None, False
            try:
                destination = future.result()
            except Exception as error:
                logger.warning("Prefill claim failed for %s: %s", request.request_id, error)
                destination = {}
            if not destination:
                self._prefill_claims.pop(request.request_id)
            request.kv_transfer_params = params = {**destination, "_p_side_truncated": params.get("_p_side_truncated")}
        logger.debug(
            "MooncakeLayerwiseConnector get_num_new_matched_tokens: num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if params is not None and params.get("do_remote_prefill"):
            # Recompute schedulers can consult us for scored prompts even
            # though vLLM forbids using external KV for these rows.
            if getattr(request, "skip_reading_external_kv", False):
                return 0, False
            # The immediate allocation hook sees zero computed tokens, while
            # deferred loads see local + external. Retain the scheduler's
            # aligned local hit per child, including across allocation retries.
            assert num_computed_tokens % min(self.block_size) == 0
            request.kv_transfer_params = dict(params, _local_prefix_tokens=num_computed_tokens)
            prompt_tokens = hybrid_prefill_token_count(self._prompt_length(request), need_truncate=self.need_truncate)
            count = max(prompt_tokens - num_computed_tokens, 0)
            return count, count > 0

        if params is not None and params.get("do_remote_decode"):
            # Compatibility for callers without the on_new_request hook.
            truncate_request_for_hybrid_prefill(request, need_truncate=self.need_truncate)

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        params = self._request_params(request)
        logger.debug(
            "MooncakeLayerwiseConnector update_state_after_alloc: num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if params is not None and params.get("do_remote_prefill") and num_external_tokens == 0:
            # A local hit never enters the receive lifecycle.
            params.pop("_local_prefix_tokens", None)
            params["do_remote_prefill"] = False
            if (
                params.get("notify_local_prefill")
                and not params.get("do_virtual")
                and not params.get("use_prefill_claim")
            ):
                # This notification belongs to the batch, not the receive
                # lifetime. Finishing the local request must not cancel it.
                self._submit_metaserver(
                    url=params.get("metaserver"),
                    message={
                        "request_id": get_external_request_id(request.request_id),
                        "remote_request_id": request.request_id,
                        "skip_prefill": True,
                    },
                )

        if params is not None and params.get("do_remote_prefill"):
            do_virtual = params.get("do_virtual", False)
            local_block_ids = blocks.get_block_ids()
            remote_block_ids = trim_hybrid_remote_block_ids(
                local_block_ids,
                self._prompt_length(request),
                need_truncate=self.need_truncate,
                block_sizes=self.block_size,
                state_groups=getattr(self, "_state_groups", frozenset()),
            )
            remote_cached_tokens = params.pop("_local_prefix_tokens", 0)
            # Get unhashed blocks to pull from remote.
            logger.debug(
                "MooncakeLayerwiseConnector update_state_after_alloc: add %s to need recv queue", request.request_id
            )
            self._reqs_need_recv[request.request_id] = (
                request,
                [],  # request._all_token_ids,
                local_block_ids,
            )

            params["do_remote_prefill"] = False

            logger.info("Send request: %s to proxy metaserver: %s", request.request_id, params.get("metaserver", None))
            external_req_id = get_external_request_id(request.request_id)
            # With vLLM ID randomization disabled, the same ID can be reused
            # while P is still retrying a previous completion. Give P and all
            # D workers the same generation for this receive.
            generation = uuid4().hex if external_req_id == request.request_id else request.request_id
            params["remote_request_id"] = generation
            kv_transfer_params = dict(
                token_ids=[],
                request_id=external_req_id,
                remote_request_id=generation,
                do_remote_prefill=False,
                do_remote_decode=True,
                remote_block_ids=remote_block_ids,
                remote_block_size=self.block_size,
                remote_engine_id=self.engine_id,
                remote_host=self.side_channel_host,
                remote_port=self.side_channel_port,
                remote_tp_size=self.vllm_config.parallel_config.tensor_parallel_size,
                remote_pcp_size=self.vllm_config.parallel_config.prefill_context_parallel_size,
                remote_dcp_size=self.vllm_config.parallel_config.decode_context_parallel_size,
                remote_cached_tokens=remote_cached_tokens,
            )
            if not do_virtual:
                if params.get("use_prefill_claim"):
                    kv_transfer_params["use_prefill_claim"] = True
                elif params.get("notify_local_prefill"):
                    kv_transfer_params["notify_local_prefill"] = True
                self._submit_metaserver(
                    url=params.get("metaserver"), message=kv_transfer_params, request_id=request.request_id
                )

        # Layerwise prefiller add request need send
        if params is not None and params.get("do_remote_decode"):
            local_block_ids = list(blocks.get_block_ids())
            logger.debug(
                "MooncakeLayerwiseConnector update_state_after_alloc: add %s to need send queue", request.request_id
            )
            # After preemption a sibling connector may start an async load.
            # Until the next forward we still owe D the prior chunk's outcome.
            prior = self._reqs_need_send_layerwise.get(request.request_id)
            self._reqs_need_send_layerwise[request.request_id] = SendReqInfo(
                local_block_ids=local_block_ids,
                local_transferred_tokens=params["remote_cached_tokens"],
                local_computed_tokens=0,
                request=request,
                last_chunk=prior.last_chunk if prior else None,
            )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeLayerwiseConnectorMetadata()

        if self.vllm_config.kv_transfer_config.is_kv_consumer:
            # Loop through scheduled reqs and convert to ReqMeta.
            for req_id, (req, token_ids, block_ids) in self._reqs_need_recv.items():
                assert req.kv_transfer_params is not None
                # For the case where there are no remote blocks to pull
                # (block_ids is empty), we don't need to schedule
                # an async read on the worker side.
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    kv_transfer_params=req.kv_transfer_params,
                    token_ids=token_ids,
                )

            # Clear the list once workers start the transfers
            self._reqs_need_recv.clear()
            self._collect_metaserver_errors(meta)
        else:
            meta.cancelled_sends = getattr(self, "_cancelled_sends", {})
            self._cancelled_sends = {}
            cached = scheduler_output.scheduled_cached_reqs
            pending = self._reqs_need_send_layerwise
            for req_id, new_blocks in zip(cached.req_ids, cached.new_block_ids):
                if req_id in pending and new_blocks is not None:
                    pending[req_id].extend_local_block_ids(new_blocks)

            computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
            computed.update((req.req_id, req.num_computed_tokens) for req in scheduler_output.scheduled_new_reqs)
            for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
                if req_id not in pending:
                    continue
                info = pending[req_id]
                # Transfer complete blocks from the previous step and exclude speculative tokens.
                info.update_transferred_tokens(round_down(info.local_computed_tokens, min(self.block_size)))
                draft = scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())
                info.update_computed_tokens(computed.get(req_id, 0) + scheduled - len(draft))
                blocks, transferred, total, request = info.unpack()
                params = request.kv_transfer_params
                getattr(self, "_prefill_claims", {}).pop(req_id, None)
                prompt_len = len(request.all_token_ids)
                chunk_finish = total >= prompt_len
                meta.add_new_req(
                    request_id=req_id,
                    local_block_ids=blocks,
                    kv_transfer_params=params,
                    token_ids=[],
                    chunk_finish=chunk_finish,
                    remote_cache_tokens=params.get("remote_cached_tokens"),
                    prompt_len=prompt_len,
                    local_computed_tokens=total,
                    local_transed_tokens=transferred,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "MooncakeLayerwiseConnector build_connector_meta: req_id=%r prompt_len=%s "
                        "local_computed_tokens=%r local_transed_tokens=%r remote_cache_tokens=%s "
                        "chunk_finish=%r local_block_ids=%r remote_block_ids=%s",
                        req_id,
                        prompt_len,
                        total,
                        transferred,
                        params.get("remote_cached_tokens"),
                        chunk_finish,
                        blocks,
                        params.get("remote_block_ids"),
                    )
                if chunk_finish:
                    pending.pop(req_id)
                    # A preempted final forward can be scheduled again after
                    # D has already consumed its completion and reused the KV.
                    request.kv_transfer_params = dict(params, do_remote_decode=False)
                else:
                    info.last_chunk = meta.requests[req_id]
        return meta

    def _submit_metaserver(self, url: Any, message: dict[str, Any], request_id: str | None = None) -> Future[Any]:
        # ThreadPoolExecutor queues work before starting a new thread. Even
        # if submit raises, another worker can pick up that registration.
        gate = threading.RLock()
        accepted = False
        deferred = False

        def send(url, message):
            nonlocal deferred
            with gate:
                if not accepted:
                    deferred = True
                    return
            if request_id is not None and message.get("use_prefill_claim"):
                return self.metaserver_client.access(
                    url, message, received=lambda: self._metaserver_futures.get(request_id) is not future
                )
            return self._access_metaserver(url, message)

        with gate:
            try:
                future = self.executor.submit(send, url=url, message=message)
            except RuntimeError as error:
                future = Future()
                future.set_exception(MetaserverError(str(error), definitely_not_dispatched=True))
            else:
                accepted = True
                if deferred:
                    future = Future()
            if request_id is not None:
                self._metaserver_futures[request_id] = future

        # Only a synchronous executor can reenter the gate before submit
        # returns. Run its deferred POST now and preserve any HTTP error.
        if accepted and deferred:
            try:
                future.set_result(send(url, message))
            except Exception as error:
                future.set_exception(error)
        return future

    def _access_metaserver(self, url, message):
        if "prefill_claim" in message:
            return self.metaserver_client.claim(url, message)
        self.metaserver_client.access(url, message)

    def _collect_metaserver_errors(self, metadata: MooncakeLayerwiseConnectorMetadata) -> None:
        """Read completed futures on the scheduler thread, without blocking it."""
        futures = getattr(self, "_metaserver_futures", {})
        for req_id, future in list(futures.items()):
            if not future.done():
                continue
            del futures[req_id]
            if future.cancelled():
                metadata.metaserver_errors[req_id] = True
                continue
            error = future.exception()
            if error is not None:
                safe_to_release = isinstance(error, MetaserverError) and error.definitely_not_dispatched
                metadata.metaserver_errors[req_id] = safe_to_release
                logger.error(
                    "Metaserver registration failed for request %s; definitely_not_dispatched=%s, error=%s",
                    req_id,
                    safe_to_release,
                    error,
                )

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        # The scheduler invokes this before consuming finished_recving. A late
        # HTTP response must not reopen a completed transfer (or a cancelled
        # request whose pending load has now drained).
        futures = getattr(self, "_metaserver_futures", {})
        for req_id in connector_output.finished_recving or ():
            future = futures.pop(req_id, None)
            if future is not None:
                future.cancel()

    def _abandon_prefill(self, request_id: str) -> None:
        # Only claims not yet handed to a worker can be relinquished here.
        claim = getattr(self, "_prefill_claims", {}).pop(request_id, None)
        if claim is None:
            return
        url, message, pending = claim
        if pending.cancel():
            return
        # A rejected pool expansion can leave a gated task in the queue.
        # Retry the same abandonment. The rejected task cannot send.
        abandon = dict(message, abandon=True)
        for _ in range(METASERVER_CONNECT_ATTEMPTS):
            future = self._submit_metaserver(url, abandon)
            if not future.done() or not isinstance(future.exception(), MetaserverError):
                self._abandon_futures.add(future)
                future.add_done_callback(self._abandon_futures.discard)
                return
        logger.warning("Could not submit prefill cancellation for %s", request_id)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        info = self._reqs_need_send_layerwise.pop(request.request_id, None)
        if info is not None and info.last_chunk is not None:
            # The worker must drain the partial writes before D can release
            # this destination. Only the routing information survives abort.
            last = info.last_chunk
            self._cancelled_sends[request.request_id] = replace(
                last,
                chunk_finish=True,
                local_block_ids=[[] for _ in last.local_block_ids],
                remote_block_ids=[[] for _ in last.remote_block_ids],
            )
        self._abandon_prefill(request.request_id)
        future = getattr(self, "_metaserver_futures", {}).get(request.request_id)
        if future is not None:
            # Cancellation succeeds only before the executor starts this POST.
            # Keep the future so build_connector_meta still emits a safe
            # terminal receive result for the scheduler's aborted async load.
            future.cancel()
        # Layerwise sends drain before model output; release scheduler references
        # even when a partial prefill is cancelled before its final chunk.
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        return self.request_finished(request, [])
