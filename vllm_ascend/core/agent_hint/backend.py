# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified Ascend Agent Hint backend."""

from vllm.config import get_current_vllm_config_or_none
from vllm_ascend.patch.platform.patch_agent_hint import (
    AgentHintBackend,
    AgentHintManager,
    AgentHintManagerContext,
)
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

from vllm_ascend.ascend_config import AgentHintConfig
from vllm_ascend.core.agent_hint.free_kv_cache_block_queue import (
    AgentHintFreeKVCacheBlockQueue,
    AgentHintKVCacheBlock,
)
from vllm_ascend.core.agent_hint.manager import AscendAgentHintManager


class AscendAgentHintBackend(AgentHintBackend):
    """Provide the Ascend Manager and three-zone free-block queue."""

    def is_supported(self) -> bool:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or not AgentHintConfig.from_vllm_config(vllm_config).enabled:
            return False

        from vllm.platforms import current_platform

        return type(current_platform).__module__.startswith("vllm_ascend.")

    def create_agent_hint_manager(self, context: AgentHintManagerContext) -> AgentHintManager:
        if not AgentHintConfig.from_vllm_config(context.vllm_config).enabled:
            raise ValueError("Agent Hint requires additional_config.agent_hint_config.enabled=true.")
        if not context.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Agent Hint requires prefix caching; enable it with --enable-prefix-caching.")

        connector = context.connector
        if connector is not None:
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
                AscendStoreConnector,
            )

            if not isinstance(connector, AscendStoreConnector):
                raise ValueError(
                    "Agent Hint remote cache management requires AscendStoreConnector; "
                    f"got {type(connector).__module__}.{type(connector).__name__}."
                )
        return AscendAgentHintManager(context)

    def create_kv_cache_block(self, block_id: int) -> KVCacheBlock:
        return AgentHintKVCacheBlock(block_id)

    def create_free_kv_cache_block_queue(
        self,
        blocks: list[KVCacheBlock],
    ) -> FreeKVCacheBlockQueue:
        return AgentHintFreeKVCacheBlockQueue(blocks)


ASCEND_AGENT_HINT_BACKEND = AscendAgentHintBackend()
