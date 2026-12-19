# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPD handoff composed with ordinary full-block pool scheduling."""

import uuid

from vllm.logger import logger
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import truncate_request_for_prefill
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import get_shared_groups
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp import draft_key_suffixes
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import (
    PAGE_PROTOCOL_SUFFIX,
    POOL_PD_MTP_PROTOCOL,
    POOL_PD_PROTOCOL,
    PoolPDMetadata,
    PoolPDRequest,
    producer_manifest,
    prompt_digest,
    read_producer_manifest,
)


class PoolPDScheduler:
    def __init__(
        self,
        pool,
        *,
        need_truncate=False,
        mtp_tokens=0,
        transfer_mtp=False,
        handoff_ttl_s=0,
        local_tp=1,
        store_tp=None,
        handoff_schema=None,
        page_sizes=None,
        dcp_layouts=None,
        require_schema=False,
        request_hash_block_size=None,
        hash_lookahead=0,
    ):
        if type(mtp_tokens) is not int or mtp_tokens < 0:
            raise ValueError("Pool PD requires a nonnegative speculative token count")
        self.handoff_ttl_s = handoff_ttl_s
        self.handoff_schema = handoff_schema
        self.page_sizes = page_sizes
        self.dcp_layouts = dcp_layouts or {}
        self.manifests = {}
        self.require_schema = require_schema
        self.local_tp = local_tp
        self.store_tp = local_tp if store_tp is None else store_tp
        self._handoff_schemas = {self.store_tp: handoff_schema}
        self.handoff_ids = {}
        self.pool = pool
        self.mtp_tokens = mtp_tokens
        self.handoff_protocol = POOL_PD_MTP_PROTOCOL if transfer_mtp else POOL_PD_PROTOCOL
        self.transfer_mtp = transfer_mtp
        self.need_truncate = need_truncate
        self.request_hash_block_size = request_hash_block_size
        self.hash_lookahead = hash_lookahead
        self.original_prompts = {}
        self.requests = {}
        self.receives = {}
        self.releases = {}
        self.matches = {}
        self.published_prompt_ends: dict[str, int] = {}
        self.tail_scheduled = set()
        self.pd_load_requests = set()

    def on_new_request(self, request):
        params = request.kv_transfer_params or {}
        if self.need_truncate and params.get("do_remote_decode"):
            if request.request_id not in self.original_prompts:
                self.original_prompts[request.request_id] = (len(request.prompt_token_ids), prompt_digest(request))
            truncate_request_for_prefill(
                request, hash_block_size=self.request_hash_block_size, lookahead=self.hash_lookahead
            )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.requests[request.request_id] = request
        self.pd_load_requests.discard(request.request_id)
        params = request.kv_transfer_params or {}
        if not params.get("do_remote_prefill"):
            return self.pool.get_num_new_matched_tokens(request, num_computed_tokens)
        protocol = params.get("pool_pd_protocol")
        if protocol == self.handoff_protocol + PAGE_PROTOCOL_SUFFIX:
            if self.page_sizes is None or not params.get("pool_pd_manifest") or not params.get("pool_pd_schema"):
                raise ValueError("Missing pool PD producer manifest or schema")
        elif protocol != self.handoff_protocol:
            raise ValueError("Pool PD receive requires a compatible completed producer handoff")
        remote_mtp = params.get("pool_pd_mtp_tokens", 0)
        if type(remote_mtp) is not int or remote_mtp != self.mtp_tokens:
            raise ValueError("Pool PD requires matching P/D speculative token counts")
        length = len(request.prompt_token_ids or ())
        if params.get("remote_num_prompt_tokens") != length:
            raise ValueError("Pool PD handoff prompt length differs from the decode request")
        # Keep the CPD last-token recomputation on D.
        count = max(0, length - 1 - num_computed_tokens)
        if count:
            self.pd_load_requests.add(request.request_id)
        self.matches[request.request_id] = num_computed_tokens
        return count, count > 0

    def _validate_handoff(self, receive, *, local_hit):
        remote_tp = receive.store_tp
        if type(remote_tp) is not int or remote_tp < self.local_tp or remote_tp % self.local_tp:
            return f"Incompatible pool PD Store TP: producer {remote_tp!r}, consumer TP {self.local_tp}"
        if self.require_schema and not receive.handoff_schema:
            return "Missing pool PD cache schema for context-parallel handoff"
        if receive.producer_pages is not None:
            # Only the registered worker can project its component schemas onto
            # the producer pages. It checks both restores and release-only hits.
            if not self.pool.can_put:
                return None
            if (
                receive.producer_pages != self.page_sizes
                or receive.producer_hash_size != self.pool.hash_block_size
                or (receive.producer_dcp is not None and receive.producer_dcp != self.dcp_layouts)
            ):
                return "Different producer page, hash or DCP layouts require read-only Decode"
        if self.handoff_schema is None:
            return None
        if receive.handoff_schema is None:
            # Legacy handoffs without a schema are only safe at the same TP.
            return None if remote_tp == self.local_tp else "Missing pool PD cache schema for cross-TP handoff"
        if remote_tp not in self._handoff_schemas:
            if not local_hit:
                # The normal restore reports schema mismatches via failed_recving.
                return None
            # A release-only request never reports receive completion. Validate
            # before seeding the save tracker, using the registered worker view.
            try:
                groups = get_shared_groups(self.pool.vllm_config, self.pool.kv_cache_config, store_tp=remote_tp)
                self._handoff_schemas[remote_tp] = groups["handoff_schema"]
            except Exception:
                logger.exception("Could not verify local-hit pool PD schema for Store TP %d", remote_tp)
                return "Unavailable pool PD cache schema for producer Store TP"
        if receive.handoff_schema != self._handoff_schemas[remote_tp]:
            return (
                "Incompatible pool PD cache schema: check block size, hash granularity, model epoch and layer layouts"
            )
        return None

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.requests[request.request_id] = request
        if request.request_id not in self.matches:
            self.pool.update_state_after_alloc(request, blocks, num_external_tokens)
            return
        local = self.matches.pop(request.request_id)
        receive = self._request(request, blocks.get_block_ids(), local)
        receive.load_error = receive.load_error or self._validate_handoff(receive, local_hit=not num_external_tokens)
        if num_external_tokens:
            receive.unhashed_block_ids = blocks.get_unhashed_block_ids_all_groups()
            self.receives[request.request_id] = receive
        else:
            self.releases[request.request_id] = receive
        # Read-only consumers need the topology only for receive and release.
        if self.pool.can_put and not receive.load_error:
            self.published_prompt_ends[request.request_id] = self._cache_tokens(len(request.prompt_token_ids))
        self.pool.update_state_after_alloc(request, blocks, 0)
        request.kv_transfer_params["do_remote_prefill"] = False

    def _cache_tokens(self, prompt_tokens):
        return prompt_tokens - 1 if self.need_truncate and prompt_tokens > 1 else prompt_tokens

    def update_connector_output(self, output):
        for req_id in output.failed_recving or ():
            self.published_prompt_ends.pop(req_id, None)
        self.pool.update_connector_output(output)

    def _request(self, request, blocks, local=0):
        identity = self.original_prompts.get(request.request_id)
        if identity is None:
            identity = (len(request.prompt_token_ids), prompt_digest(request))
        length, digest = identity
        cache_end = self._cache_tokens(length)
        params = request.kv_transfer_params or {}
        pages = hash_size = dcp_layouts = error = None
        hashes = list(request.block_hashes)
        if params.get("do_remote_decode") and self.page_sizes is not None:
            # A final sampled token must never turn a private page into a
            # different ordinary prefix key between publication and handoff.
            limit = max(0, cache_end - self.hash_lookahead) // self.pool.hash_block_size
            del hashes[limit:]
        elif params.get("pool_pd_protocol") == self.handoff_protocol + PAGE_PROTOCOL_SUFFIX:
            try:
                pages, hash_size, hashes, dcp_layouts = read_producer_manifest(
                    params.get("pool_pd_manifest"), digest, cache_end, self.page_sizes, self.hash_lookahead
                )
            except ValueError as exc:
                error = str(exc)
        return PoolPDRequest(
            request.request_id,
            length,
            digest,
            [list(group) for group in blocks],
            hashes,
            local,
            cache_end,
            self.handoff_ttl_s if params.get("do_remote_decode") else 0,
            producer_pages=pages,
            producer_hash_size=hash_size,
            producer_dcp=dcp_layouts,
            load_error=error,
            draft_key_suffixes=(
                draft_key_suffixes(
                    request, hash_size or self.pool.hash_block_size, self.pool.shared_mtp_lookahead, cache_end
                )
                if self.transfer_mtp
                else []
            ),
            handoff_id=(
                self.handoff_ids.setdefault(request.request_id, uuid.uuid4().hex)
                if params.get("do_remote_decode")
                else params.get("pool_pd_handoff_id")
            ),
            store_tp=self.store_tp if params.get("do_remote_decode") else params.get("pool_pd_store_tp", self.local_tp),
            handoff_schema=params.get("pool_pd_schema"),
        )

    def build_connector_meta(self, output):
        released = set(output.finished_req_ids or ()) | set(output.preempted_req_ids or ())
        self.tail_scheduled.difference_update(released)
        for rid in released:
            self.handoff_ids.pop(rid, None)
            self.manifests.pop(rid, None)
        for rid in output.finished_req_ids:
            self.pd_load_requests.discard(rid)
            self.original_prompts.pop(rid, None)
            self.matches.pop(rid, None)
            self.published_prompt_ends.pop(rid, None)
            self.receives.pop(rid, None)
        for rid in output.preempted_req_ids or ():
            self.receives.pop(rid, None)
        pool_meta = self.pool.build_connector_meta(output, writeback_starts=self.published_prompt_ends)
        for req in pool_meta.requests:
            req.published_prompt_end = self.published_prompt_ends.get(req.req_id, 0)
            req.store_tp = None
            if req.published_prompt_end:
                params = self.requests[req.req_id].kv_transfer_params or {}
                req.store_tp = params.get("pool_pd_store_tp", self.local_tp)
            if self.transfer_mtp:
                req.draft_key_suffixes = draft_key_suffixes(
                    self.requests[req.req_id], self.pool.hash_block_size, self.pool.shared_mtp_lookahead
                )
        for rid in output.finished_req_ids:
            self.requests.pop(rid, None)
        metadata = PoolPDMetadata(pool_meta, list(self.receives.values()), releases=list(self.releases.values()))
        self.releases.clear()
        self.receives.clear()
        for rid, scheduled in output.num_scheduled_tokens.items():
            request = self.requests.get(rid)
            if request is None or rid in self.tail_scheduled:
                continue
            params = request.kv_transfer_params or {}
            if not params.get("do_remote_decode"):
                continue
            prompt_len = len(request.prompt_token_ids)
            if request.num_computed_tokens + scheduled < prompt_len:
                continue
            state = output.kv_connector_block_state
            blocks = state.get_block_ids(rid) if state is not None else None
            if blocks is None:
                raise RuntimeError("Pool PD producer has no current Core block table")
            tail = self._request(request, blocks)
            metadata.tails.append(tail)
            if self.page_sizes is not None:
                self.manifests[rid] = producer_manifest(
                    tail, self.page_sizes, self.pool.hash_block_size, self.hash_lookahead, self.dcp_layouts
                )
            self.tail_scheduled.add(rid)
        return metadata

    def request_finished(self, request, block_ids):
        params = request.kv_transfer_params or {}
        if params.get("do_remote_decode") and request.status == RequestStatus.FINISHED_LENGTH_CAPPED:
            if request.request_id not in self.tail_scheduled:
                raise RuntimeError("Cannot hand off a prompt without its pool publication step")
            # wait_for_save completed before this model result was delivered.
            # Workers soft-pinned each object; the SDK protects D's keyed read.
            # No HBM hold or remote delete ACK is needed within this window.
            handoff = {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "pool_pd_protocol": self.handoff_protocol,
                "pool_pd_store_tp": self.store_tp,
                "remote_num_prompt_tokens": self.original_prompts.get(
                    request.request_id, (len(request.prompt_token_ids), None)
                )[0],
            }
            if request.request_id in self.handoff_ids:
                handoff["pool_pd_handoff_id"] = self.handoff_ids[request.request_id]
            if self.page_sizes is not None:
                handoff["pool_pd_protocol"] = self.handoff_protocol + PAGE_PROTOCOL_SUFFIX
                handoff["pool_pd_manifest"] = self.manifests[request.request_id]
            if self.handoff_schema is not None:
                handoff["pool_pd_schema"] = self.handoff_schema
            if self.need_truncate or self.mtp_tokens:
                handoff["pool_pd_mtp_tokens"] = self.mtp_tokens
            logger.info(
                "Pool PD handoff req=%s prompt_tokens=%d cache_tokens=%d",
                request.request_id,
                handoff["remote_num_prompt_tokens"],
                len(request.prompt_token_ids),
            )
            return False, handoff
        return False, None
