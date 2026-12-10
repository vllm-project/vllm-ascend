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
"""LPLB：batch 级动态负载均衡（路由级分流，与放置级 EPLB 正交）。

设计文档：LPLB-P1-design.md。``enable_lplb`` 开启后，
router 逻辑 id 在 log2phy 静态查表之前经 LPLB 改写（count→solve→map）。
"""

from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner, get_lplb_planner, init_lplb_planner, lplb_redirect
from vllm_ascend.distributed.eplb.lplb.tables import LayerTables, build_layer_tables

__all__ = [
    "LayerTables",
    "LplbPlanner",
    "build_layer_tables",
    "get_lplb_planner",
    "init_lplb_planner",
    "lplb_redirect",
]
