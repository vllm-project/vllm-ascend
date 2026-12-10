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
"""LPLB: routing-time load balancing for duplicated experts.

LPLB ("logit-path load balancing") rebalances traffic over *duplicated*
experts at routing time: instead of moving expert weights (which is what
EPLB placement does, at minute-scale cadence), it splits each routed token
stream between the physical instances of a logical expert at step cadence,
based on freshly measured per-expert load.  It is therefore orthogonal to
placement-level EPLB and consumes whatever placement the EPLB pipeline
produces.

With ``enable_lplb`` on, the router's logical expert id is rewritten right
before the ``log2phy`` static lookup: a histogram of routed ids (count), a
solver that produces per-edge split weights (solve), and the per-token
remap (map).  The solve/map heavy lifting runs in the NPU kernels
registered as ``torch.ops._C_ascend.lplb_*`` (see ``csrc/lplb_plugin.cpp``);
this package holds the host-side table builders, the virtual-topology
adapter that feeds the kernels, and the planner that orchestrates them.
"""
