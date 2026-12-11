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

import torch

import vllm_ascend.ops.linear_op as linear_op
from vllm_ascend.ops.linear_op import W8A8OProjAllReduceOp

N, K, WORLD = 6144, 1024, 16


class _CommGroup:
    rank_in_group = 0
    world_size = WORLD

    def all_reduce(self, tensor):
        return tensor


class _QuantMethod:
    def __init__(self):
        self.calls = 0

    def apply(self, layer, x, bias=None):
        self.calls += 1
        return torch.zeros(x.shape[0], N)


class _Context:
    def __init__(self, supported):
        self.supported = supported
        self.calls = 0

    def supports(self, activation):
        return self.supported

    def run(self, activation, *args):
        self.calls += 1
        return torch.zeros(activation.shape[0], N)


def _make_op(monkeypatch, context):
    quant_method = _QuantMethod()
    layer = SimpleNamespace(
        bias=None,
        prefix="",
        skip_bias_add=False,
        return_bias=True,
        quant_method=quant_method,
        input_is_parallel=True,
        reduce_results=True,
        input_size_per_partition=K,
    )
    monkeypatch.setattr(linear_op, "get_tp_group", lambda: _CommGroup())
    op = W8A8OProjAllReduceOp(layer, context, None, None, None, None, None, None)
    return op, quant_method


def test_fused_call_uses_shmem_context(monkeypatch):
    context = _Context(supported=True)
    op, quant_method = _make_op(monkeypatch, context)

    output, bias = op.apply_impl(torch.empty(4, K, dtype=torch.bfloat16))

    assert output.shape == (4, N)
    assert bias is None
    assert context.calls == 1
    assert quant_method.calls == 0


def test_unsupported_call_falls_back_to_native(monkeypatch):
    context = _Context(supported=False)
    op, quant_method = _make_op(monkeypatch, context)

    output, bias = op.apply_impl(torch.empty(64, K, dtype=torch.bfloat16))

    assert output.shape == (64, N)
    assert bias is None
    assert context.calls == 0
    assert quant_method.calls == 1