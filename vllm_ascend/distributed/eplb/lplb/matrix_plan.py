#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Layer-invariant LP coefficient plan for the gj route kernel.

The route kernel's plan path evaluates the split-weight LP directly on
device from a flat int32 plan: the per-edge copy-column permutation
(``copy_edges``, ordered as the original scalar row-sum walked them)
followed by the constraint matrix template (rank balance rows, edge
sum-to-one rows, Big-M column), each padded to 8-column alignment.
Built once per placement change from the solve view's ``r2o``.
"""

import torch


def build_matrix_plan(replica_to_origin: torch.Tensor) -> torch.Tensor:
    """Build the flat int32 plan of the route kernel from ``r2o`` [G, D]."""
    group, duplicates = replica_to_origin.shape
    edges = group * duplicates
    columns = 2 * edges + group + 2
    stride = ((columns + 7) // 8) * 8
    template = torch.zeros((group + edges, stride), dtype=torch.float32)
    for rank in range(group):
        template[rank, 2 * edges + rank] = 1
        template[rank, 2 * edges + group] = -1
    for edge in range(edges):
        template[group + edge, edge] = 1
        template[group + edge, edges + edge] = 1
        template[group + edge, columns - 1] = -1

    # Order variable columns as in the original scalar row sum.
    lanes = torch.arange(duplicates, dtype=torch.int32)
    copy_edges = (replica_to_origin.cpu().int() * duplicates + lanes).sort(dim=1).values
    offset = ((edges + 7) // 8) * 8
    plan = torch.zeros(offset + template.numel(), dtype=torch.int32)
    plan[:edges].copy_(copy_edges.flatten())
    plan[offset:].copy_(template.flatten().view(torch.int32))
    return plan
