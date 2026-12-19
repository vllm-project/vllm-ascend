# SPDX-License-Identifier: Apache-2.0
"""Experimental per-instance replay for explicitly opted-in, frozen tensor heads."""

import dataclasses
from collections import OrderedDict
from typing import Any

import torch


class _CaptureMode(torch.overrides.TorchFunctionMode):
    """Keep MHA on its decomposed path only in this thread during capture."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class HeadReplay:
    def __init__(self, forward, limit=4, threshold=5):
        self.forward = forward
        self.limit = limit
        self.threshold = threshold
        self.entries: dict[tuple, tuple | None] = {}
        self.hits: OrderedDict[tuple, int] = OrderedDict()

    def __call__(self, *args, **kwargs):
        if kwargs or torch.is_grad_enabled() or not torch.is_inference_mode_enabled() or not args:
            return self.forward(*args, **kwargs)
        schema: Any = args[-1] if dataclasses.is_dataclass(args[-1]) else None
        if isinstance(schema, type):
            return self.forward(*args)
        tensors = (
            args if schema is None else args[:-1] + tuple(getattr(schema, f.name) for f in dataclasses.fields(schema))
        )
        if not tensors or any(
            not isinstance(t, torch.Tensor) or t.device.type != "npu" or t.device != tensors[0].device for t in tensors
        ):
            return self.forward(*args)
        if torch.npu.is_current_stream_capturing():
            return self.forward(*args)
        key = (
            torch.npu.current_stream().npu_stream,
            type(schema),
            tuple((t.shape, t.dtype, t.device) for t in tensors),
        )
        if key not in self.entries:
            if len(self.entries) >= self.limit:
                return self.forward(*args)
            count = self.hits.pop(key, 0) + 1
            if count < self.threshold:
                self.hits[key] = count
                if len(self.hits) > 32:
                    self.hits.popitem(last=False)
                return self.forward(*args)
            # Capture only recurring shapes. The first replay must match eager exactly.
            ref = self.forward(*args)
            static = tuple(t.clone(memory_format=torch.contiguous_format) for t in tensors)
            n = len(args) - 1
            inputs = static if schema is None else static[:n] + (type(schema)(*static[n:]),)
            graph = torch.npu.NPUGraph()
            with _CaptureMode():
                self.forward(*inputs)
                with torch.npu.graph(graph):
                    out = self.forward(*inputs)
            graph.replay()
            if not torch.equal(ref, out):
                self.entries[key] = None
                return ref
            self.entries[key] = (static, graph, out)

            return ref
        entry = self.entries[key]
        if entry is None:
            return self.forward(*args)
        static, graph, out = entry
        for dest, src in zip(static, tensors):
            dest.copy_(src)
        graph.replay()
        return out.clone()
