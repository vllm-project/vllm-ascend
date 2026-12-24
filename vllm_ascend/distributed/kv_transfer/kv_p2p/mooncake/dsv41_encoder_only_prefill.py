# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""DeepSeek V4.1 Flash encoder-only P/D handoff over Mooncake Pull."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeBaseConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta


class DeepseekV41EncoderOnlyPrefillScheduler(MooncakePullConnectorScheduler):
    """Produce and consume the zero-output handoff while sharing Pull leases."""

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig) -> None:
        # Validate the layout before the Pull scheduler starts its background threads.
        self._transfer_group_ids = frozenset(kv_cache_config.transfer_group_ids)
        replay_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if getattr(group, "kv_cache_spec", group).prefix_replay_tokens > 0
        }
        if (
            not self._transfer_group_ids
            or not replay_group_ids
            or not self._transfer_group_ids.isdisjoint(replay_group_ids)
        ):
            raise ValueError("DeepSeek V4.1 cache-only handoff requires separate global and SWA replay KV groups.")
        self._handoff_block_size, _ = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        super().__init__(vllm_config, engine_id, kv_cache_config)

    def _needs_prefill_token_truncation(self) -> bool:
        # P receives the full original prompt and does not sample an output token.
        return False

    def on_new_request(self, request: Request) -> None:
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode"):
            params["cache_only"] = True
        super().on_new_request(request)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        params = request.kv_transfer_params
        if not (params and params.get("do_remote_prefill")):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        end = params.get("remote_num_cached_tokens")
        if type(end) is not int:
            raise ValueError(
                f"DeepSeek V4.1 cache-only handoff metadata incomplete (request_id={request.request_id!r}). "
                "Expected an integer for remote_num_cached_tokens."
            )
        # Core replays from a scheduler block boundary when the SWA groups
        # are missing. The consumer geometry can differ from the producer's.
        end -= end % self._handoff_block_size
        params["num_computed_tokens"] = num_computed_tokens
        count = max(end - num_computed_tokens, 0)
        return count, count > 0

    def _get_completed_prefill(
        self, request: Request, block_ids: BlockIds
    ) -> tuple[BlockIds, int, dict[str, Any]] | None:
        if (
            request.status != RequestStatus.FINISHED_STOPPED
            or request.num_computed_tokens < request.num_prompt_tokens
            or request.output_token_ids
        ):
            return None

        prompt_len = request.num_prompt_tokens
        cached_tokens = prompt_len - prompt_len % self._handoff_block_size
        # Use the full-prefix block selection. SWA groups are excluded below.
        prompt_blocks = MooncakeBaseConnectorScheduler._get_transfer_block_ids(self, block_ids, cached_tokens)
        transfer_blocks = tuple(
            blocks if group_id in self._transfer_group_ids else [] for group_id, blocks in enumerate(prompt_blocks)
        )
        return transfer_blocks, prompt_len, {"cache_only": True, "remote_num_cached_tokens": cached_tokens}


class DeepseekV41EncoderOnlyPrefillPullRecvingThread(MooncakePullRecvingThread):
    def _get_transfer_end_token(self, request_metadata: ReqMeta) -> int:
        return request_metadata.num_computed_tokens + request_metadata.num_external_tokens


class DeepseekV41EncoderOnlyPrefillPullWorker(MooncakePullConnectorWorker):
    """Publish the model's transferable KV groups in the Mooncake handshake."""

    receiving_thread_cls = DeepseekV41EncoderOnlyPrefillPullRecvingThread

    def _get_handshake_group_ids(self) -> frozenset[int]:
        return frozenset(self.kv_cache_config.transfer_group_ids)


class DeepseekV41EncoderOnlyPrefillPullConnector(MooncakePullConnector):
    """Select the encoder-only scheduling and registration policy by role."""

    def _create_scheduler(
        self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> DeepseekV41EncoderOnlyPrefillScheduler:
        return DeepseekV41EncoderOnlyPrefillScheduler(vllm_config, str(self.engine_id), kv_cache_config)

    def _create_worker(
        self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> DeepseekV41EncoderOnlyPrefillPullWorker:
        return DeepseekV41EncoderOnlyPrefillPullWorker(vllm_config, str(self.engine_id), kv_cache_config)
