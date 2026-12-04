#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""HBM UCE exceptions and address-to-KV-cache classification."""

from __future__ import annotations

import torch_npu
from vllm.logger import logger

_UCE_NO_ADDRESS = 0
_UCE_NON_PTA_MEMORY = 1


class HbmUceUnrecoverableFault(RuntimeError):
    """Device recovery cannot safely resume inference."""


class HbmUceNonKvFault(HbmUceUnrecoverableFault):
    """Known UCE outside KV storage requires repair and engine restart."""


def classify_uce_after_stop(kv_caches, device) -> bool:
    """Return whether this device has a KV UCE. Validate every range before marking storage safe."""
    region = "unknown"
    try:
        status = torch_npu.npu.check_uce_in_memory(device.index)
        if status == _UCE_NO_ADDRESS:
            logger.info("[FT] HBM UCE classification: device=%s region=none (no UCE address)", device)
            return False
        if status == _UCE_NON_PTA_MEMORY:
            region = "non_kv"
            raise HbmUceUnrecoverableFault("UCE in non-PTA memory")
        entries = torch_npu.npu._get_uce_addr()
        if not entries:
            raise HbmUceUnrecoverableFault("Missing UCE address ranges")

        # The V2 runner already holds the device KV tensors. K/V and layer views can share storage.
        storages = {}
        for tensor in kv_caches:
            if tensor.device == device:
                storage = tensor.untyped_storage()
                if storage.nbytes():
                    storages[storage.data_ptr()] = storage
        if not storages:
            raise HbmUceUnrecoverableFault("No live KV storage to classify UCE")
        ranges = sorted(storages.items())
        affected = set()
        for entry in entries:
            cursor, size = int(entry["ptr"]), int(entry["size"])
            if cursor < 0 or size <= 0:
                raise HbmUceUnrecoverableFault("Invalid UCE address range")
            end = cursor + size
            for start, storage in ranges:
                if start > cursor:
                    break
                if cursor < start + storage.nbytes():
                    affected.add(start)
                    cursor = min(end, start + storage.nbytes())
                    if cursor == end:
                        break
            if cursor != end:
                region = "non_kv"
                raise HbmUceNonKvFault(f"UCE range extends outside KV storage at {cursor:#x}")
        region = "kv_cache"
        for start in affected:
            torch_npu.npu._recovery.update_npu_storage_to_safe(storages[start])
        logger.info(
            "[FT] HBM UCE classification: device=%s region=kv_cache recoverable=true ranges=%d storages=%d",
            device,
            len(entries),
            len(affected),
        )
        return True
    except HbmUceUnrecoverableFault as exc:
        logger.error(
            "[FT] HBM UCE classification: device=%s region=%s recoverable=false reason=%s", device, region, exc
        )
        raise
    except Exception as exc:
        logger.error(
            "[FT] HBM UCE classification: device=%s region=%s recoverable=false reason=%s", device, region, exc
        )
        raise HbmUceUnrecoverableFault("Could not classify or mark UCE storage safe") from exc
