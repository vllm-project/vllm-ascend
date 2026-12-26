# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Prefill-side scheduler: a pure KV producer for the heterogeneous connector."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.logger import logger
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.config import (
    extra_config_of,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.metadata import (
    MooncakeHeterogeneousConnectorMetadata,
    SendReq,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorHandshakeMetadata,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

# Key the decode node uses to hand Prefill its transfer identity.
TRANSFER_ID_PARAM = "transfer_id"


class MooncakeHeterogeneousConnectorScheduler(MooncakeBaseConnectorScheduler):
    """Pure KV producer: tracks computed requests until the worker pushes them.

    Timing: ``update_state_after_alloc`` arms a request carrying a Decode
    transfer id, ``request_finished`` records its blocks and asks vLLM to delay
    freeing them, the next ``build_connector_meta`` hands it to the worker, and
    the worker's completion releases the blocks.
    """

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig) -> None:
        self._extra_config = extra_config_of(vllm_config)
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._tracked: dict[str, SendReq] = {}
        self._pending_blocks: dict[str, list[int]] = {}

    def shutdown(self) -> None:
        """Nothing to stop: this side owns no socket or thread."""

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """The producer consumes no transfer output; completions arrive on the worker."""

    def set_xfer_handshake_metadata_from_workers(
        self, metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata]
    ) -> None:
        """Unused: Decode resolves addresses through the bootstrap server."""

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        """Prefill is the source of KV, so it never matches external tokens."""
        return 0, False

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        transfer_id = (request.kv_transfer_params or {}).get(TRANSFER_ID_PARAM)
        if not transfer_id:
            return
        if not isinstance(transfer_id, str):
            raise ValueError(
                f"kv_transfer_params.{TRANSFER_ID_PARAM} must be a string, got {type(transfer_id).__name__}."
            )
        self._tracked[request.request_id] = SendReq(transfer_id=transfer_id, local_block_ids=())

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> MooncakeHeterogeneousConnectorMetadata:
        metadata = MooncakeHeterogeneousConnectorMetadata()
        for request_id, tracked in list(self._tracked.items()):
            if not tracked.local_block_ids:
                continue
            metadata.add_send_request(request_id, tracked.transfer_id, list(tracked.local_block_ids))
            # Emitted exactly once: re-emitting would push the same KV twice.
            del self._tracked[request_id]
        return metadata

    def request_finished(self, request: Request, block_ids: BlockIds) -> tuple[bool, dict[str, Any] | None]:
        """Record the finished request's blocks and delay releasing them.

        ``True`` keeps the blocks alive until the worker reports the push.
        Returning it for an untracked or block-less request would leak them,
        because no completion is ever reported for such a request.
        """
        request_id = request.request_id
        tracked = self._tracked.get(request_id)
        if tracked is None:
            return False, None
        first_group = first_block_group(block_ids)
        if not first_group:
            del self._tracked[request_id]
            return False, None
        self._tracked[request_id] = SendReq(transfer_id=tracked.transfer_id, local_block_ids=tuple(first_group))
        return True, None


def first_block_group(block_ids: BlockIds) -> list[int]:
    """Flatten to the one group this connector transfers.

    The facade forwards a single group as ``(block_ids,)`` while the HMA entry
    point forwards every group; both shapes are accepted.
    """
    if not block_ids:
        return []
    first = block_ids[0]
    if isinstance(first, int):
        logger.warning_once("Heterogeneous connector received ungrouped block ids; treating them as one group.")
        return list(block_ids)  # type: ignore[arg-type]
    return list(first)
