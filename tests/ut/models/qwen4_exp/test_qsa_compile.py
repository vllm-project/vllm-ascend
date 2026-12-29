# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.backends.registry import lookup_backend

from vllm_ascend.models.qwen4_exp import qsa


@pytest.mark.parametrize("backend_name", ["eager", "aot_eager"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compiled_qsa_uses_request_metadata_after_profiling(
    monkeypatch: pytest.MonkeyPatch, backend_name: str, dtype: torch.dtype
) -> None:
    # Trace with the profiling context, then replace its metadata and layer
    # between requests. Neither may be captured as a Python constant.
    context = SimpleNamespace(attn_metadata=None, no_compile_layers={})
    monkeypatch.setattr(qsa, "get_forward_context", lambda: context)
    layer = SimpleNamespace(layer_name="test.qsa")
    seen = []

    def runtime_forward(positions, hidden_states):
        if context.attn_metadata is None:
            return torch.zeros_like(hidden_states)
        scale = context.attn_metadata["scale"]
        seen.append(("original", scale))
        return hidden_states + positions[:, None].to(dtype) * scale

    context.no_compile_layers[layer.layer_name] = SimpleNamespace(forward=runtime_forward)
    library = torch.library.Library("vllm", "IMPL", "CPU")
    library.impl("qwen4_exp_ascend_qsa_forward", qsa._qsa_forward)
    graphs = []

    def backend(graph, example_inputs):
        graphs.append(graph)
        assert context.attn_metadata is None
        # Compilation starts without request metadata; execution gets it.
        context.attn_metadata = {"scale": 2}
        return lookup_backend(backend_name)(graph, example_inputs)

    def forward(positions, hidden_states):
        return qsa.AscendQwen4ExpQSAAttention.forward(layer, positions, hidden_states)

    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=True)
    hidden = torch.ones(3, 4, dtype=dtype)
    positions = torch.arange(hidden.shape[0], dtype=torch.int64)
    first = compiled(positions, hidden)
    torch.testing.assert_close(first, hidden + positions[:, None].to(dtype) * 2)

    def replacement_forward(positions, hidden_states):
        scale = context.attn_metadata["scale"]
        seen.append(("replacement", scale))
        return hidden_states - positions[:, None].to(dtype) * scale

    context.no_compile_layers[layer.layer_name] = SimpleNamespace(forward=replacement_forward)
    context.attn_metadata = {"scale": 3}
    hidden = torch.ones(5, 4, dtype=dtype)
    positions = torch.arange(hidden.shape[0], dtype=torch.int64)
    torch.testing.assert_close(compiled(positions, hidden), hidden - positions[:, None].to(dtype) * 3)
    assert seen == [("original", 2), ("replacement", 3)]
    assert len(graphs) == 1
    assert any(
        node.target
        in (torch.ops.vllm.qwen4_exp_ascend_qsa_forward, torch.ops.vllm.qwen4_exp_ascend_qsa_forward.default)
        for node in graphs[0].graph.nodes
    )
