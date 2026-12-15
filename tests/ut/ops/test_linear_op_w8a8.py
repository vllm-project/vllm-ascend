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


@pytest.mark.parametrize("supported,tokens", [(True, 4), (False, 64)])
def test_apply_impl_routes_on_context_support(monkeypatch, supported, tokens):
    context = _Context(supported=supported)
    op, quant_method = _make_op(monkeypatch, context)

    output, bias = op.apply_impl(torch.empty(tokens, K, dtype=torch.bfloat16))

    assert output.shape == (tokens, N)
    assert bias is None
    # Supported: the SHMEM context runs. Unsupported: the native quant_method
    # runs and the TP AllReduce is applied.
    assert (context.calls, quant_method.calls) == ((1, 0) if supported else (0, 1))
