#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
"""Scheduler-side composition of Ascend session-aware cache managers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_ascend.patch.platform.patch_agent_hint import (
    AgentHintManager,
    AgentHintManagerContext,
)

from vllm_ascend.ascend_config import AgentHintConfig
from vllm_ascend.core.agent_hint.params import get_agent_hint_params
from vllm_ascend.core.agent_hint.session_aware_manager import (
    SessionAwareManager,
)
from vllm_ascend.core.agent_hint.session_aware_pooling_manager import (
    SessionAwarePoolingManager,
    create_session_aware_pooling_manager,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request


class AscendAgentHintManager(AgentHintManager):
    """Owns the Ascend session, TTL, offload and prefetch policies."""

    def __init__(self, context: AgentHintManagerContext) -> None:
        self._session_manager = SessionAwareManager(
            context.kv_cache_manager,
            AgentHintConfig.from_vllm_config(context.vllm_config),
        )
        self._pooling_manager: SessionAwarePoolingManager | None = None

        if context.connector is not None:
            self._pooling_manager = create_session_aware_pooling_manager(context)
            self._session_manager.add_event_listener(self._pooling_manager)
            self._pooling_manager.start()

        context.kv_cache_manager.register_session_event_callbacks(
            on_blocks_allocated=(self._session_manager.on_blocks_allocated_for_request),
            on_block_cache_hit=(self._session_manager.on_block_cache_hit_for_request),
        )

    def is_kvc_management_request(self, request: Request) -> bool:
        hint = get_agent_hint_params(request)
        return bool(hint and hint.context_management and hint.context_management.manage_request)

    def register_kvc_management_request(self, request: Request) -> dict | None:
        hint = get_agent_hint_params(request)
        if hint is None or hint.context_management is None:
            return None
        edit_results = self._session_manager.register_agent_hint(
            request.request_id,
            hint.session_id,
            hint.context_management,
        )
        return {
            "session_id": hint.session_id,
            "edit_results": edit_results,
        }

    def on_request_added(self, request: Request) -> None:
        hint = get_agent_hint_params(request)
        self._session_manager.register_agent_hint(
            request.request_id,
            hint.session_id if hint else None,
            hint.context_management if hint else None,
        )
        request._agent_hint_last_hash_count = 0

    def on_request_scheduled(self, request: Request) -> None:
        hint = get_agent_hint_params(request)
        if hint is None or not hint.session_id:
            return
        current_count = len(request.block_hashes)
        last_count = getattr(request, "_agent_hint_last_hash_count", 0)
        if current_count == last_count:
            return
        request._agent_hint_last_hash_count = current_count
        self._session_manager.register_session_block_hash(hint.session_id, request.block_hashes)

    def on_step(self, num_unfinished_requests: int) -> None:
        self._session_manager.tick()
        self._session_manager.process_prefetch_req(num_unfinished_requests=num_unfinished_requests)

    def on_request_finished(self, request: Request) -> None:
        hint = get_agent_hint_params(request)
        session_id = hint.session_id if hint is not None else None
        self._session_manager.on_request_completed(request.request_id, session_id)

    def has_pending_work(self) -> bool:
        return bool(self._pooling_manager and self._pooling_manager.prefetch_waiting_queue)

    def shutdown(self) -> None:
        if self._pooling_manager is not None:
            self._pooling_manager.stop()
