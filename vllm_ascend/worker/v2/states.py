# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/states.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

import torch
from vllm.v1.worker.gpu.states import RequestState

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout
from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape


class AscendRequestState(RequestState):
    """Request state for Ascend NPUs."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        num_speculative_steps: int,
        vocab_size: int,
        device: torch.device,
        use_dense_all_token_ids: bool = False,
        tree_shape: TreeShape | None = None,
    ):
        super().__init__(
            max_num_reqs,
            max_model_len,
            max_num_batched_tokens,
            num_speculative_steps,
            vocab_size,
            device,
            # v0.31.0 predates the dense history option used by MRV2 n-gram.
            **({} if vllm_version_is("0.31.0") else {"use_dense_all_token_ids": use_dense_all_token_ids}),
        )
        # Ascend attention needs a torch CPU view of the upstream NumPy state.
        # Sharing storage keeps both APIs coherent without duplicate writes.
        self.num_computed_tokens_cpu: torch.Tensor = torch.from_numpy(self.num_computed_tokens_np)

        self.tree_layout: TreeLayout | None = None
        if tree_shape is not None:
            max_nodes = tree_shape.draft_node_budget
            self.draft_tokens: torch.Tensor = torch.zeros(
                self.max_num_reqs,
                max_nodes,
                dtype=self.draft_tokens.dtype,
                device=device,
            )
            node_shape = (self.max_num_reqs, max_nodes)
            link_shape = (self.max_num_reqs, max_nodes + 1)
            self.tree_layout = TreeLayout(
                tokens=self.draft_tokens,
                depths=torch.zeros(node_shape, dtype=torch.int32, device=device),
                parents=torch.zeros(node_shape, dtype=torch.int32, device=device),
                num_nodes=torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device),
                visibility=torch.zeros((self.max_num_reqs, max_nodes, max_nodes), dtype=torch.bool, device=device),
                first_child=torch.full(link_shape, -1, dtype=torch.int32, device=device),
                next_sibling=torch.full(link_shape, -1, dtype=torch.int32, device=device),
            )

    def add_request(self, req_id, *args, **kwargs):
        result = super().add_request(req_id, *args, **kwargs)
        if self.tree_layout is not None:
            self.tree_layout.reset(self.req_id_to_index[req_id])
        return result
