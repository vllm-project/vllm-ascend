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
from torch import nn

from vllm_ascend.distributed.device_communicators.o_proj_shmem import (
    W8A8OProjShmemContext,
    _align_heap,
    _Bucket,
    _HEAP_ALIGN,
    _HEAP_SLACK,
    _numel,
    _planned_heap_bytes,
)
from vllm_ascend.ops.tilelang.w8a8_plan import plan_w8a8, select_buckets

N, K, WORLD, AIC = 6144, 1024, 16, 24
SMALL_N, SMALL_K, SMALL_WORLD, SMALL_AIC = 512, 64, 4, 24


def _context(rank=0):
    buckets = [
        _Bucket(plan_w8a8(tokens, N, K, WORLD, AIC), None, None, None, None, None, None)
        for tokens in (16, 32)
    ]
    return W8A8OProjShmemContext(buckets, rank=rank, ptrs=[])


def _small_context(rank=0):
    buckets = [
        _Bucket(plan_w8a8(tokens, SMALL_N, SMALL_K, SMALL_WORLD, SMALL_AIC), None, None, None, None, None, None)
        for tokens in (16, 32)
    ]
    return W8A8OProjShmemContext(buckets, rank=rank, ptrs=[])


def _packed_reference(weight):
    weight_nk = weight.t().contiguous()
    n, k = weight_nk.shape
    return weight_nk.view(n // 256, 256, k // 32, 32).permute(0, 2, 1, 3).contiguous().view(-1)


def _bound_layer(weight, deq_scale, quant_bias):
    layer = SimpleNamespace(
        weight=nn.Parameter(weight, requires_grad=False),
        deq_scale=nn.Parameter(deq_scale, requires_grad=False),
        quant_bias=nn.Parameter(quant_bias, requires_grad=False),
        aclnn_input_scale=torch.ones(1),
        aclnn_input_scale_reciprocal=torch.ones(1),
        aclnn_input_offset=torch.zeros(1, dtype=torch.int8),
    )
    op = SimpleNamespace(
        weight=None,
        deq_scale=None,
        quant_bias=None,
        input_scale=None,
        input_scale_reciprocal=None,
        input_offset=None,
    )
    return layer, op


def _tp_group(world_size):
    return SimpleNamespace(world_size=world_size)


def test_supports_only_bf16_2d_inside_capacity():
    context = _context()

    assert context.supports(torch.empty(1, K, dtype=torch.bfloat16))
    assert not context.supports(torch.empty(1, K, dtype=torch.float16))
    assert not context.supports(torch.empty(1, K - 1, dtype=torch.bfloat16))
    assert not context.supports(torch.empty(33, K, dtype=torch.bfloat16))


def test_bucket_picks_smallest_fit():
    context = _context()

    assert context._bucket(16).plan.m == 16
    assert context._bucket(17).plan.m == 32
    with pytest.raises(ValueError):
        context._bucket(33)


def test_planned_heap_bytes_matches_tp_buckets():
    buckets = select_buckets(32)
    assert buckets == (16, 32)

    assert _planned_heap_bytes(_tp_group(4), buckets, AIC) == 4 << 20
    assert _planned_heap_bytes(_tp_group(16), buckets, AIC) == 12 << 20


def test_planned_heap_bytes_is_two_mib_aligned():
    buckets = select_buckets(32)
    for world in (2, 4, 8, 16):
        heap = _planned_heap_bytes(_tp_group(world), buckets, AIC)
        assert heap % _HEAP_ALIGN == 0
        assert heap >= _HEAP_ALIGN

    assert _align_heap(_HEAP_ALIGN - 1) == _HEAP_ALIGN
    assert _align_heap(_HEAP_ALIGN + 1) == 2 * _HEAP_ALIGN


def test_planned_heap_bytes_covers_actual_plan_workspace():
    # N = 6144 gives exactly one 256-wide tile per AI core, so the reservation
    # must equal the plan's inbox + flags demand plus the slack, 2 MiB aligned.
    buckets = select_buckets(32)
    for world in (4, 16):
        planned = _planned_heap_bytes(_tp_group(world), buckets, AIC)
        needed = 0
        for tokens in buckets:
            plan = plan_w8a8(tokens, N, K, world, AIC)
            needed += _numel(plan.inbox_shape) * 2 + _numel(plan.flags_shape) * 4
        assert planned >= needed + _HEAP_SLACK
        assert planned == _align_heap(needed + _HEAP_SLACK)


def test_planned_heap_bytes_scales_with_tp():
    buckets = select_buckets(32)
    small = _planned_heap_bytes(_tp_group(4), buckets, AIC)
    large = _planned_heap_bytes(_tp_group(16), buckets, AIC)
    assert small < large
    assert (small, large) == (4 << 20, 12 << 20)


def test_planned_heap_bytes_grows_with_buckets():
    one = _planned_heap_bytes(_tp_group(16), select_buckets(16), AIC)
    two = _planned_heap_bytes(_tp_group(16), select_buckets(32), AIC)
    assert select_buckets(16) == (16,)
    assert one < two


def test_refresh_weights_repacks_updated_layer_weights():
    context = _small_context()
    weight = torch.arange(SMALL_K * SMALL_N, dtype=torch.int32).to(torch.int8).view(SMALL_K, SMALL_N)
    deq_scale = torch.ones(SMALL_N, dtype=torch.float32)
    quant_bias = torch.zeros(SMALL_N, dtype=torch.int32)
    layer, op = _bound_layer(weight, deq_scale, quant_bias)
    context.bind(layer, op)

    old_packed = _packed_reference(weight.clone())
    context.refresh_weights()
    assert torch.equal(op.weight, old_packed)
    assert torch.equal(op.deq_scale, deq_scale)
    assert torch.equal(op.quant_bias, quant_bias)
    assert op.input_scale is layer.aclnn_input_scale
    assert op.input_scale_reciprocal is layer.aclnn_input_scale_reciprocal
    assert op.input_offset is layer.aclnn_input_offset
    packed_tensor = op.weight
    deq_tensor = op.deq_scale
    bias_tensor = op.quant_bias

    updated = torch.full_like(weight, -3)
    with torch.no_grad():
        layer.weight.data.copy_(updated)
        layer.deq_scale.data.fill_(2.0)
        layer.quant_bias.data.fill_(9)
    # Until the refresh runs, the kernel would keep serving the packed copy.
    assert torch.equal(op.weight, old_packed)

    context.refresh_weights()
    # In-place refills keep the data pointers captured by the decode graphs.
    assert op.weight is packed_tensor
    assert op.deq_scale is deq_tensor
    assert op.quant_bias is bias_tensor
    assert torch.equal(op.weight, _packed_reference(updated))
    assert torch.equal(op.deq_scale, torch.full_like(deq_scale, 2.0))
    assert torch.equal(op.quant_bias, torch.full_like(quant_bias, 9))


def test_refresh_weights_keeps_zero_bias_off_rank0():
    context = _small_context(rank=1)
    weight = torch.zeros((SMALL_K, SMALL_N), dtype=torch.int8)
    deq_scale = torch.ones(SMALL_N, dtype=torch.float32)
    zero_bias = torch.zeros(SMALL_N, dtype=torch.int32)
    layer, op = _bound_layer(weight, deq_scale, zero_bias)
    op.quant_bias = zero_bias.clone()
    zero_bias = op.quant_bias
    context.bind(layer, op)

    with torch.no_grad():
        layer.quant_bias.data.fill_(9)
    context.refresh_weights()

    # Non-owner ranks contribute a zero bias so the fused epilogue matches
    # the native one-bias AllReduce.
    assert op.quant_bias is zero_bias
    assert torch.count_nonzero(op.quant_bias) == 0
