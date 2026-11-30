# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.fx as fx
import torch.nn.functional as F

_PAD = (F.pad, torch._C._nn.pad, torch.ops.aten.constant_pad_nd.default)
_VIEWS = (torch.reshape, torch.ops.aten.view.default, torch.ops.aten.reshape.default)
_ALLOCATIONS = (torch.empty, torch.ops.aten.empty.memory_format)


def _view_of_output_buffer(node: fx.Node) -> bool:
    """Keep GEMM -> pad -> reduce-scatter available for the larger fusion."""
    if not isinstance(node, fx.Node) or not node.args:
        return False
    if not (
        (node.op == "call_method" and node.target in ("view", "reshape"))
        or (node.op == "call_function" and node.target in _VIEWS)
    ):
        return False
    buffer = node.args[0]
    if not (
        isinstance(buffer, fx.Node)
        and buffer.op == "call_function"
        and buffer.target in _ALLOCATIONS
        and len(buffer.users) > 1
    ):
        return False
    # The opaque implementation is registered only for PrivateUse1.
    device = buffer.kwargs.get("device")
    return isinstance(device, (torch.device, str)) and str(device).split(":")[0] == "npu"


def rewrite_output_row_padding(module: fx.GraphModule) -> int:
    """Replace just the zero tail of a two-dimensional output feeding a TP reduction."""
    count = 0
    for node in module.graph.nodes:
        if node.op != "call_function" or node.target not in _PAD or len(node.users) != 1 or len(node.args) < 2:
            continue
        x, padding = node.args[:2]
        if not _view_of_output_buffer(x):
            continue
        consumer = next(iter(node.users))
        if consumer.op != "call_function" or consumer.target not in (
            torch.ops.vllm.reduce_scatter,
            torch.ops.vllm.reduce_scatter.default,
        ):
            continue
        dim = consumer.args[1] if len(consumer.args) > 1 else consumer.kwargs.get("dim")
        if type(dim) is not int or dim != 0:
            continue
        if not isinstance(padding, (tuple, list)) or len(padding) != 4:
            continue
        if any(type(p) is not int or p != 0 for p in padding[:3]):
            continue
        if node.target == torch.ops.aten.constant_pad_nd.default:
            value = node.args[2] if len(node.args) > 2 else node.kwargs.get("value", 0)
        else:
            mode = node.args[2] if len(node.args) > 2 else node.kwargs.get("mode", "constant")
            if mode != "constant":
                continue
            value = node.args[3] if len(node.args) > 3 else node.kwargs.get("value")
        if value is not None and (type(value) not in (float, int) or value != 0 or math.copysign(1.0, value) < 0):
            continue
        meta = x.meta.get("example_value", x.meta.get("val"))
        if (
            not isinstance(meta, torch.Tensor)
            or meta.ndim != 2
            or meta.requires_grad
            or meta.dtype not in (torch.float16, torch.bfloat16)
        ):
            continue
        node.target = torch.ops.vllm.ascend_pad_rows_for_reduce_scatter.default
        node.args = (x, padding[3])
        node.kwargs = {}
        count += 1
    if count:
        module.recompile()
    return count
