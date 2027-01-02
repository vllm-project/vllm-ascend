#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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

from __future__ import annotations

import torch


def calculate_acceptance_per_pos(
    metrics: list,
    num_speculative_tokens: int,
    counter_type: type,
    vector_type: type,
) -> list[float]:
    num_drafts = 0
    accepted_per_pos = [0] * num_speculative_tokens
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, counter_type)
            num_drafts += metric.value  # type: ignore[attr-defined]
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, vector_type)
            for pos in range(len(metric.values)):  # type: ignore[attr-defined]
                accepted_per_pos[pos] += metric.values[pos]  # type: ignore[attr-defined]
    return [a / num_drafts for a in accepted_per_pos]


def fp32_boundary_inputs(background: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the rounding-sensitive shortlist from #25107 with per-row K and P."""
    scores = [0.0, -0.9523125290870667, -2.618126630783081, *range(-30, -47, -1)]
    logits = torch.full((4, 248320), background, dtype=torch.float32)
    logits[:, :20] = torch.tensor(scores, dtype=torch.float32)
    k = torch.tensor([20, 20, 20, 2], dtype=torch.int32, device="npu")
    p = torch.tensor([0.9499, 0.95, 0.9501, 0.9501], dtype=torch.float32, device="npu")
    return logits, k, p
