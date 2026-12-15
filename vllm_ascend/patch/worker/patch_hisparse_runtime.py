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
"""Ensure HiSparse residency index_put_ inputs are contiguous on Ascend NPU.

Upstream ``update_hisparse_residency`` packs ``(row, page, *group_blocks)``
into a row-major ``(N, 2 + num_groups)`` buffer and indexes columns with
``values[:, 1]`` and ``values[:, 2:].T``. When ``N >= 2`` (e.g. concurrent
requests on a DP rank), those column views are strided and Ascend's
``aclnnIndexPutImpl`` fails with a reshape contiguity error / SIGSEGV.

Transposing the staging buffer to ``(2 + num_groups, N)`` keeps every row
slice (``values[0]``, ``values[1]``, ``values[2:]``) contiguous without extra
device copies.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import torch
import vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker as hisparse_worker
import vllm.v1.hisparse.runtime as hisparse_runtime
from vllm.v1.hisparse.types import SparseKVResidencyUpdate


def update_hisparse_residency(
    residency: torch.Tensor,
    updates: Mapping[str, SparseKVResidencyUpdate],
    request_ids: Sequence[str],
    request_state_indices: torch.Tensor,
) -> None:
    """Apply scheduled requests' residency changes using contiguous NPU views."""
    if not updates:
        return
    batch_rows = {request_id: row for row, request_id in enumerate(request_ids)}
    num_groups = residency.shape[0]
    rows: list[int] = []
    pages: list[int] = []
    block_ids: list[list[int]] = [[] for _ in range(num_groups)]
    for request_id, update in updates.items():
        rows.append(batch_rows[request_id])
        pages.extend(update.pages)
        for group_block_ids, update_block_ids in zip(block_ids, update.block_ids, strict=True):
            group_block_ids.extend(update_block_ids)
    if not pages:
        return
    host_values = np.empty((2 + num_groups, len(pages)), dtype=np.int32)
    host_values[0] = np.repeat(rows, [len(update.pages) for update in updates.values()])
    host_values[1] = pages
    host_values[2:] = np.asarray(block_ids, dtype=np.int32)
    values = hisparse_runtime.async_tensor_h2d(
        host_values,
        device=request_state_indices.device,
        dtype=torch.int32,
    )
    state_rows = request_state_indices[values[0]]
    residency[:, state_rows, values[1]] = values[2:]


hisparse_runtime.update_hisparse_residency = update_hisparse_residency
hisparse_worker.update_hisparse_residency = update_hisparse_residency
