# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side contract shared by the two mooncake V1 connectors.

The facade requires four operations. Each family owns its request lifecycle
and block selection. Only layerwise exposes request_finished_all_groups.
"""

from abc import ABC, abstractmethod

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.v1.core.sched.output import SchedulerOutput


class MooncakeConnectorSchedulerBase(ABC):
    """Request/scheduler contract used by the connector facade."""

    @staticmethod
    def _prompt_length(request) -> int:
        # Embedding-only requests expose the length without a token ID buffer.
        return request.num_prompt_tokens if request.prompt_token_ids is None else len(request.prompt_token_ids)

    @abstractmethod
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        """Return (num_external_tokens, is_async) for one request."""

    @abstractmethod
    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        """Remember the block allocation chosen for an external-prefix request."""

    @abstractmethod
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        """Translate the scheduler output into this step's connector metadata."""

    @abstractmethod
    def request_finished(self, request, block_ids):
        """Release per-request scheduler state and return (delay_free, params)."""


__all__ = ["MooncakeConnectorSchedulerBase"]
