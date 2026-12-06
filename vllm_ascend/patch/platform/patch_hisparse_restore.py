# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Skip GPU restores for cancelled HiSparse KV imports on v0.34.0.

vLLM PR #68729 makes HiSparse distinguish an active import from one whose
request was cancelled. A cancelled request has already been removed from
``HiSparseConnectorScheduler.requests``, but its asynchronous host receive can
still report completion. v0.34.0 then plans a GPU restore into landing blocks
that were never filled. The upstream fix still publishes the host prefix, but
advances ``copies_recorded_blocks`` instead of scheduling the restore, so later
copy indexing skips the non-existent GPU copies.

The vLLM main pin used by Ascend already contains the fix; the v0.34.0 release
tag does not. The v0.34.0 coordinator uses the older single-page
``_plan_page_transfer`` API, so only the upstream semantics are ported here.
"""

from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata,
)
from vllm.v1.hisparse.coordinator import HiSparseCoordinator
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.utils import vllm_version_is

_PATCH_MARKER = "_vllm_ascend_hisparse_cancel_restore"


def _finish_host_import(
    self: HiSparseCoordinator,
    request_id: str,
    *,
    failed: bool,
    restore: bool = True,
) -> None:
    num_tokens = self._pending_imports.pop(request_id, None)
    if num_tokens is not None and not failed:
        self.complete_host_import(request_id, num_tokens, restore=restore)


def _complete_host_import(
    self: HiSparseCoordinator,
    request_id: str,
    num_computed_tokens: int,
    *,
    restore: bool = True,
) -> None:
    """Publish externally populated host pages after connector completion."""
    if not self.resident_managers:
        return
    block_size = self.resident_managers[0].block_size
    num_pages = num_computed_tokens // block_size
    state = self._get_request_state(request_id)
    state.valid_pages = set(range(num_pages))
    state.ready_prefix_pages = num_pages
    if not restore:
        # Publish the host prefix after cancellation, but skip these pages
        # when indexing GPU copies: their landing blocks were never filled.
        state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_pages)
    elif num_computed_tokens:
        self._plan_page_transfer(
            request_id,
            (num_computed_tokens - 1) // block_size,
            restore=True,
        )
    self._publish_host_blocks_if_ready(request_id)


def _update_connector_output(
    self: HiSparseConnectorScheduler,
    connector_output: KVConnectorOutput,
) -> None:
    assert self.coordinator is not None
    for request_id in connector_output.finished_recving or ():
        self.coordinator.finish_host_import(
            request_id,
            failed=request_id in connector_output.failed_recving,
            restore=request_id in self.requests,
        )
    metadata = connector_output.kv_connector_worker_meta
    if metadata is None:
        return
    assert isinstance(metadata, HiSparseConnectorWorkerMetadata)
    self.coordinator.release_completed_host_copies(metadata.completed_host_copy_dst_ids)
    self.coordinator.update_spills(
        metadata.enqueued_transfer_counts,
        metadata.completed_transfer_counts,
    )


def _apply_patch() -> None:
    if getattr(HiSparseConnectorScheduler.update_connector_output, _PATCH_MARKER, False):
        return

    setattr(_update_connector_output, _PATCH_MARKER, True)
    setattr(_finish_host_import, _PATCH_MARKER, True)
    setattr(_complete_host_import, _PATCH_MARKER, True)

    HiSparseConnectorScheduler.update_connector_output = _update_connector_output
    HiSparseCoordinator.finish_host_import = _finish_host_import
    HiSparseCoordinator.complete_host_import = _complete_host_import


# The verified-main pin already contains PR #68729; only v0.34.0 needs it.
if vllm_version_is("0.34.0"):
    _apply_patch()
