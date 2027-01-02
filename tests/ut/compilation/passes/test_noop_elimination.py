#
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

import torch
import torch.fx as fx

from vllm_ascend.compilation.passes.noop_elimination import NoOpEliminationPass


def _build_pass() -> NoOpEliminationPass:
    return object.__new__(NoOpEliminationPass)


def test_preserves_dtype_reinterpreting_view():
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((4, 8), dtype=torch.int32)

    dtype_view = graph.call_method("view", args=(x, torch.float32))
    dtype_view.meta["val"] = torch.empty((4, 8), dtype=torch.float32)
    graph.output(dtype_view)

    _build_pass()(graph)

    remaining = [n for n in graph.nodes if n.op == "call_method" and n.target == "view"]
    assert remaining == [dtype_view]


def test_preserves_stride_changing_reshape():
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((8, 4), dtype=torch.float16).t()

    contiguous_reshape = graph.call_method("reshape", args=(x, (4, 8)))
    contiguous_reshape.meta["val"] = torch.empty((4, 8), dtype=torch.float16)
    graph.output(contiguous_reshape)

    _build_pass()(graph)

    remaining = [n for n in graph.nodes if n.op == "call_method" and n.target == "reshape"]
    assert remaining == [contiguous_reshape]


def test_eliminates_true_noop_view():
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((4, 8), dtype=torch.float16)

    noop_view = graph.call_method("view", args=(x, 4, 8))
    noop_view.meta["val"] = torch.empty((4, 8), dtype=torch.float16)
    out = graph.output(noop_view)

    _build_pass()(graph)

    assert noop_view not in list(graph.nodes)
    assert out.args[0] is x
