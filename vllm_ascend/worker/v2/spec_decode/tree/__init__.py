# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
"""Core draft-tree topology, hardware-tile-aligned batch planner, greedy acceptance, and verify runtime."""

from vllm_ascend.worker.v2.spec_decode.tree.accept import (
    greedy_accept_tree,
    greedy_accept_tree_device,
)
from vllm_ascend.worker.v2.spec_decode.tree.planner import (
    DEFAULT_TILE_BUDGETS,
    BatchTreePlan,
    comb_tree,
    plan_batch_trees,
    select_tile_budget,
)
from vllm_ascend.worker.v2.spec_decode.tree.runtime import (
    DraftSplitKVState,
    ReqTreePlan,
    TreeVerifyRuntime,
    draft_split_kv_local_merge,
    get_active_tree_runtime,
    reset_active_tree_runtime,
    set_active_tree_runtime,
)
from vllm_ascend.worker.v2.spec_decode.tree.shapes import (
    D_MAX,
    T_MAX,
    ancestor_table,
    chain,
    top2_then_chains,
    validate_tree,
)

__all__ = [
    "BatchTreePlan",
    "DEFAULT_TILE_BUDGETS",
    "D_MAX",
    "DraftSplitKVState",
    "ReqTreePlan",
    "T_MAX",
    "TreeVerifyRuntime",
    "ancestor_table",
    "chain",
    "comb_tree",
    "draft_split_kv_local_merge",
    "get_active_tree_runtime",
    "greedy_accept_tree",
    "greedy_accept_tree_device",
    "plan_batch_trees",
    "reset_active_tree_runtime",
    "select_tile_budget",
    "set_active_tree_runtime",
    "top2_then_chains",
    "validate_tree",
]
