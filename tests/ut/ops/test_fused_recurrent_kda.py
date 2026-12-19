# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton.kda import kda as kda_module


@pytest.mark.parametrize(
    ("H", "HV", "K", "V"),
    [
        (2, 4, 32, 64),
        (4, 4, 48, 64),
        (2, 8, 64, 32),
    ],
)
def test_fused_recurrent_kda_fwd_allocates_output_with_v_shape(H, HV, K, V):
    """Output tensor `o` must have shape [B, T, HV, V] matching `v`, not `k`."""
    B, T = 1, 3
    q = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    v = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    g = torch.randn((B, T, HV, K), dtype=torch.float32)
    beta = torch.randn((B, T, HV), dtype=torch.float32)
    h0 = torch.randn((B, HV, V, K), dtype=torch.float32)

    captured = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            captured["grid"] = grid

            def _launch(**kwargs):
                captured["kwargs"] = kwargs

            return _launch

    with patch.object(kda_module, "fused_recurrent_gated_delta_rule_fwd_kernel", _FakeKernel()):
        o, ht = kda_module.fused_recurrent_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=K**-0.5,
            initial_state=h0,
            inplace_final_state=False,
        )

    assert o.shape == (B, T, HV, V)
    assert o.dtype == v.dtype
    assert captured["kwargs"]["o"] is o
    assert captured["kwargs"]["HV"] == HV
    assert captured["kwargs"]["V"] == V
    assert ht.shape == (T, HV, V, K)
