# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend HiSparse connector and compatibility support for imported host pages."""

from types import MethodType

import vllm
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector
from vllm.v1.hisparse.coordinator import HiSparseCoordinator

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker


def _use_import_promotion() -> bool:
    # Remove this compatibility path once the release depends on vllm-project/vllm#65888.
    return (
        vllm.__version__.split("+", 1)[0] == "0.34.0"
        and not hasattr(HiSparseCoordinator, "_promote_imported_pages")
        and get_ascend_config().enable_hisparse_import_promotion
    )


class HiSparseConnector(CoreHiSparseConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        self._promote_imports = _use_import_promotion()
        if role != KVConnectorRole.WORKER:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        if kv_cache_config.hisparse_host_num_blocks is None:
            raise ValueError("HiSparseConnector requires a HiSparse host pool")
        self.connector_scheduler = None
        worker = AscendHiSparseConnectorWorker(vllm_config, kv_cache_config)
        worker._promote_imports = self._promote_imports
        self.connector_worker = worker

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        if self._promote_imports:
            assert self.connector_scheduler is not None
            coordinator = self.connector_scheduler.coordinator
            assert coordinator is not None
            # Only this scheduler instance owns the override. Other engines keep Core behavior.
            coordinator.complete_host_import = MethodType(_complete_host_import, coordinator)


# Adapted from vllm-project/vllm#65888 (Apache-2.0), vllm/v1/hisparse/coordinator.py.
def _complete_host_import(self, request_id: str, num_computed_tokens: int) -> None:
    """Publish externally populated host pages after connector completion."""
    if not self.resident_managers:
        return
    block_size = self.resident_managers[0].block_size
    num_pages = num_computed_tokens // block_size
    state = self._get_request_state(request_id)
    state.valid_pages = set(range(num_pages))
    state.ready_prefix_pages = num_pages
    if num_computed_tokens:
        # A local prefix hit's surviving GPU copies cost no copy, so adopt
        # them before promoting the rest.
        if state.pages_to_adopt:
            assert self.host_manager is not None
            host_blocks = self.host_manager.req_to_blocks.get(request_id, ())
            self._adopt_copies(request_id, state, host_blocks[: state.pages_to_adopt])
            state.pages_to_adopt = 0
        tail_page = (num_computed_tokens - 1) // block_size
        for page_idx in (
            tail_page,
            *_promote_imported_pages(self, request_id, tail_page),
        ):
            self._plan_page_transfer(request_id, page_idx, restore=True)
    self._publish_host_blocks_if_ready(request_id)


def _promote_imported_pages(self, request_id: str, num_pages: int) -> list[int]:
    """Restore missing prefix pages using only free blocks above the transition watermark."""
    assert self.gpu_pool is not None and self.host_manager is not None
    num_managers = len(self.resident_managers)
    spare = self.gpu_pool.get_num_free_blocks() - self.transition_watermark
    if spare < num_managers or not num_pages:
        return []
    host_blocks = self.host_manager.req_to_blocks[request_id]
    num_pages = min(
        num_pages,
        len(host_blocks),
        *(len(manager.req_to_blocks.get(request_id, ())) for manager in self.resident_managers),
    )
    state = self._get_request_state(request_id)
    pages = [
        page_idx
        for page_idx in range(num_pages)
        if not host_blocks[page_idx].is_null
        and page_idx not in state.pending_pages
        and all(manager.get_resident_page(request_id, page_idx) is None for manager in self.resident_managers)
    ][: spare // num_managers]
    if not pages:
        return []
    blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)
    for i, page_idx in enumerate(pages):
        for slot, manager in enumerate(self.resident_managers):
            adopted = manager.adopt_resident_page(request_id, page_idx, blocks[i * num_managers + slot])
            assert adopted, f"Cannot promote page {page_idx} of {request_id}"
        if page_idx < state.synced_pages:
            state.stale_pages.add(page_idx)
    return pages
