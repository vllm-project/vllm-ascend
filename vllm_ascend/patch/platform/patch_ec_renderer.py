# SPDX-License-Identifier: Apache-2.0
"""Keep EC item identity independent of each renderer's local request order."""

from functools import wraps

from vllm.renderers.base import BaseRenderer

_original_process_mm_uuids = BaseRenderer._process_mm_uuids


@wraps(_original_process_mm_uuids)
def _process_mm_uuids(self, mm_data, mm_data_items, mm_uuid_items, mm_req_id):
    ec = self.config.ec_transfer_config
    if ec is not None and ec.is_ec_transfer_instance:
        mm_config = self.model_config.multimodal_config
        if mm_config and mm_config.mm_processor_cache_gb == 0 and not self.config.cache_config.enable_prefix_caching:
            # With both local caches off, upstream fills missing UUIDs from
            # a process-local counter. Leave them unset so ProcessorInputs
            # hashes content just as it does when either local cache is on.
            self._validate_mm_uuids(mm_data, mm_data_items, mm_uuid_items)
            return mm_uuid_items
    return _original_process_mm_uuids(self, mm_data, mm_data_items, mm_uuid_items, mm_req_id)


BaseRenderer._process_mm_uuids = _process_mm_uuids
