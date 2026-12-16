# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bridge qualified HiSparse terminal spills on the verified Core pin."""

from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector

from vllm_ascend.hisparse import supports_pooled_hisparse
from vllm_ascend.hisparse.flash_terminal_spill import install_flash_terminal_spill_compat

_ORIGINAL_BIND_KV_CACHE_MANAGER = HiSparseConnector.bind_kv_cache_manager


def _bind_kv_cache_manager(connector, kv_cache_manager):
    _ORIGINAL_BIND_KV_CACHE_MANAGER(connector, kv_cache_manager)
    if supports_pooled_hisparse(connector._vllm_config):
        scheduler = connector.connector_scheduler
        assert scheduler is not None and scheduler.coordinator is not None
        install_flash_terminal_spill_compat(scheduler.coordinator)


HiSparseConnector.bind_kv_cache_manager = _bind_kv_cache_manager
