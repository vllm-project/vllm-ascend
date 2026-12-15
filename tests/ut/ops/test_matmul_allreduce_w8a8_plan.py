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

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.tilelang.w8a8_plan import (
    BUCKET_TOKENS,
    layer_unsupported_reason,
    plan_w8a8,
    select_buckets,
)

GLM_N = 6144
GLM_K = 1024
GLM_WORLD = 16
GLM_AIC = 24


def _layer(**overrides):
    layer = SimpleNamespace(
        custom_op=None,
        reduce_results=True,
        bias=None,
        weight=torch.empty(GLM_K, GLM_N, dtype=torch.int8),
        deq_scale=torch.empty(GLM_N, dtype=torch.float32),
        quant_bias=torch.empty(GLM_N, dtype=torch.int32),
        aclnn_input_scale=torch.empty(GLM_K, dtype=torch.bfloat16),
        aclnn_input_scale_reciprocal=torch.empty(GLM_K, dtype=torch.bfloat16),
        aclnn_input_offset=torch.empty(GLM_K, dtype=torch.bfloat16),
        input_size_per_partition=GLM_K,
        output_size=GLM_N,
    )
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


@pytest.mark.parametrize("m", BUCKET_TOKENS)
def test_plan_geometry(m):
    plan = plan_w8a8(m, GLM_N, GLM_K, GLM_WORLD, GLM_AIC)

    assert plan.block_m == m
    assert plan.block_n == 256
    assert (plan.l1_k, plan.l0_k) == (GLM_K, 64)
    assert (plan.groups, plan.units, plan.steps) == (24, 1, 4)
    assert plan.weight_numel == GLM_N * GLM_K
    assert plan.partials_shape == (24, 1, m, 256)
    assert plan.inbox_shape == (16, 24, 1, m, 256)
    assert plan.out_shape == (m, GLM_N)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"world": 12}, "power-of-two"),
        ({"m": 8}, "supports m"),
        ({"n": 6000}, "divisible by 256"),
        ({"k": 1008}, "divisible by 32"),
        ({"k": 1056}, "divisible by 64"),
        ({"k": 2048}, "one L1 panel"),
        ({"aic": 12}, "only 12 AICs"),
    ],
)
def test_plan_rejects_ineligible_shapes(kwargs, message):
    args = {"m": 16, "n": GLM_N, "k": GLM_K, "world": GLM_WORLD, "aic": GLM_AIC}
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        plan_w8a8(**args)


@pytest.mark.parametrize(
    "max_tokens, expected",
    [(1, (16,)), (16, (16,)), (32, BUCKET_TOKENS), (128, BUCKET_TOKENS)],
)
def test_select_buckets(max_tokens, expected):
    assert select_buckets(max_tokens) == expected


def test_eligible_layer_has_no_reason():
    assert layer_unsupported_reason(_layer()) is None


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"custom_op": object()}, "custom op"),
        ({"reduce_results": False}, "reduce_results"),
        ({"bias": torch.empty(GLM_N)}, "biased"),
        ({"weight": torch.empty(GLM_K, GLM_N, dtype=torch.float16)}, "int8"),
        ({"weight": torch.empty(GLM_N, GLM_K, dtype=torch.int8)}, "layout"),
    ],
)
def test_ineligible_layer_is_rejected(overrides, message):
    assert message in layer_unsupported_reason(_layer(**overrides))


def test_layer_missing_static_scale_is_rejected():
    layer = _layer()
    del layer.aclnn_input_scale
    assert "missing aclnn_input_scale" in layer_unsupported_reason(layer)
