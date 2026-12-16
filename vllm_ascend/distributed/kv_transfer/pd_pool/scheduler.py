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
    POOL_PD_MTP_PROTOCOL,
    POOL_PD_PROTOCOL,
    PoolPDMetadata,
    PoolPDRequest,
    prompt_digest,
)
from vllm_ascend.distributed.kv_transfer.pd_pool.parallel import PoolPDParallelConfig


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
        request_hash_block_size=None,
        hash_lookahead=0,
        parallel_config=None,
        pcp_replica_compatible=False,
        pcp_compatible=False,
        pcp_handoff_schema=None,
    ):
        if type(mtp_tokens) is not int or mtp_tokens < 0:
            raise ValueError("Pool PD requires a nonnegative speculative token count")
        self.handoff_ttl_s = handoff_ttl_s
        self.handoff_schema = handoff_schema
        self.local_tp = local_tp
        self.parallel_config = parallel_config or PoolPDParallelConfig(tp_size=local_tp)
        if self.parallel_config.tp_size != local_tp:
            raise ValueError("Pool PD local TP differs from parallel layout")
        self.pcp_replica_compatible = pcp_replica_compatible is True
        self.pcp_compatible = pcp_compatible is True
        self.pcp_handoff_schema = pcp_handoff_schema
        if self.pcp_compatible and not self.pcp_handoff_schema:
            raise ValueError("Pool PD PCP components require a registered logical schema")
        # Legacy replica-only workers publish the physical schema. Stateful
        # and draft caches require the topology-independent component schema.
        self.replica_only = (
            self.pcp_replica_compatible and bool(handoff_schema) and not (need_truncate or transfer_mtp or mtp_tokens)
        )
        if self.parallel_config.pcp_size > 1 and (
            self.parallel_config.dcp_size != 1 or not (self.pcp_compatible or self.replica_only)
        ):
            raise ValueError("Pool PD producer PCP requires a registered compatible component schema")
        self.producer_parallel: dict[str, PoolPDParallelConfig | None] = {}
        self.pending_pcp_handoffs: dict[str, PoolPDRequest] = {}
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

    def _uses_pcp(self, source):
        return source is not None and (source.pcp_size > 1 or self.parallel_config.pcp_size > 1)

    def _validate_source(self, params):
        source = self.parallel_config.validate_receive(
            params, allow_producer_pcp=self.pcp_replica_compatible or self.pcp_compatible
        )
        if not self._uses_pcp(source):
            return source

        # Even a full local hit needs the source layout to release its keys.
        if self.pcp_compatible:
            compatible = params.get("pool_pd_pcp_schema") == self.pcp_handoff_schema
        else:
            compatible = self.replica_only and params.get("pool_pd_schema") == self.handoff_schema
        if not compatible or params["pool_pd_store_tp"] != self.store_tp:
            raise ValueError("Pool PD producer PCP requires matching registered cache schemas and Store TP")
        return source

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        self.requests[request.request_id] = request
        self.pd_load_requests.discard(request.request_id)
        self.producer_parallel.pop(request.request_id, None)
        params = request.kv_transfer_params or {}
        if not params.get("do_remote_prefill"):
            return self.pool.get_num_new_matched_tokens(request, num_computed_tokens)
        if params.get("pool_pd_protocol") != self.handoff_protocol:
            raise ValueError("Pool PD receive requires a compatible completed producer handoff")
        remote_mtp = params.get("pool_pd_mtp_tokens", 0)
        if type(remote_mtp) is not int or remote_mtp != self.mtp_tokens:
            raise ValueError("Pool PD requires matching P/D speculative token counts")
        length = len(request.prompt_token_ids or ())
        if params.get("remote_num_prompt_tokens") != length:
            raise ValueError("Pool PD handoff prompt length differs from the decode request")
        source = self._validate_source(params)
        self.producer_parallel[request.request_id] = source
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
        # _validate_source already checked the topology-independent PCP
        # schema. Physical state objects can differ across PCP layouts.
        if self.pcp_compatible and self._uses_pcp(receive.producer_parallel):
            receive.handoff_schema = None
            return None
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
        receive.load_error = self._validate_handoff(receive, local_hit=not num_external_tokens)
        if num_external_tokens:
            receive.unhashed_block_ids = blocks.get_unhashed_block_ids_all_groups()
            self.receives[request.request_id] = receive
            if self.parallel_config.pcp_size > 1:
                self.pending_pcp_handoffs[request.request_id] = receive
        else:
            self.releases[request.request_id] = receive
        # The validated handoff covers P's computed prompt, including locally
        # matched blocks. A failed restore clears this hint before recompute.
        if not receive.load_error:
            self.published_prompt_ends[request.request_id] = self._cache_tokens(len(request.prompt_token_ids))
        self.pool.update_state_after_alloc(request, blocks, 0)
        request.kv_transfer_params["do_remote_prefill"] = False

    def _cache_tokens(self, prompt_tokens):
        return prompt_tokens - 1 if self.need_truncate and prompt_tokens > 1 else prompt_tokens

    def update_connector_output(self, output):
        for req_id in output.finished_recving or ():
            if request := self.pending_pcp_handoffs.pop(req_id, None):
                self.releases[req_id] = request
        for req_id in output.failed_recving or ():
            self.published_prompt_ends.pop(req_id, None)
        self.pool.update_connector_output(output)

    def _request(self, request, blocks, local=0):
        identity = self.original_prompts.get(request.request_id)
        if identity is None:
            identity = (len(request.prompt_token_ids), prompt_digest(request))
        length, digest = identity
        cache_end = self._cache_tokens(length)
        return PoolPDRequest(
            request.request_id,
            length,
            digest,
            [list(group) for group in blocks],
            list(request.block_hashes),
            local,
            cache_end,
            self.handoff_ttl_s if (request.kv_transfer_params or {}).get("do_remote_decode") else 0,
            draft_key_suffixes=(
                draft_key_suffixes(request, self.pool.hash_block_size, self.pool.shared_mtp_lookahead, cache_end)
                if self.transfer_mtp
                else []
            ),
            handoff_id=(
                self.handoff_ids.setdefault(request.request_id, uuid.uuid4().hex)
                if (request.kv_transfer_params or {}).get("do_remote_decode")
                else (request.kv_transfer_params or {}).get("pool_pd_handoff_id")
            ),
            store_tp=(
                self.store_tp
                if (request.kv_transfer_params or {}).get("do_remote_decode")
                else (request.kv_transfer_params or {}).get("pool_pd_store_tp", self.local_tp)
            ),
            handoff_schema=(request.kv_transfer_params or {}).get("pool_pd_schema"),
            producer_parallel=(
                self.parallel_config
                if (request.kv_transfer_params or {}).get("do_remote_decode")
                else self.producer_parallel.get(request.request_id)
            ),
        )

    def build_connector_meta(self, output):
        released = set(output.finished_req_ids or ()) | set(output.preempted_req_ids or ())
        self.tail_scheduled.difference_update(released)
        for rid in released:
            self.handoff_ids.pop(rid, None)
            self.producer_parallel.pop(rid, None)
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
            metadata.tails.append(self._request(request, blocks))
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
                "pool_pd_parallel": self.parallel_config.to_wire(),
                "remote_num_prompt_tokens": self.original_prompts.get(
                    request.request_id, (len(request.prompt_token_ids), None)
                )[0],
            }
            if request.request_id in self.handoff_ids:
                handoff["pool_pd_handoff_id"] = self.handoff_ids[request.request_id]
            if self.handoff_schema is not None:
                handoff["pool_pd_schema"] = self.handoff_schema
            if self.pcp_compatible:
                handoff["pool_pd_pcp_schema"] = self.pcp_handoff_schema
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
