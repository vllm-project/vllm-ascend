# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Single-card NPU accuracy and ACL Graph tests for HierarchicalLMHead selected_logits."""

from importlib.util import find_spec

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.hierarchical_lm_head import (
    _selected_logits_kernel,
    selected_logits,
)

# Unified floating-point accuracy tolerances from operator_quality_bar.md.
_ACCURACY_THRESHOLDS = {
    torch.float32: (2**-10, 2**-16, 0.01),
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
}


def _assert_matches_reference(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> None:
    rtol, atol, max_limit = _ACCURACY_THRESHOLDS[dtype]
    error = (actual.float() - expected.float()).abs()
    within_tol = error <= (atol + rtol * expected.float().abs())
    assert within_tol.float().mean().item() >= 0.99
    assert error.max().item() <= max_limit


@pytest.mark.parametrize(
    ("num_tokens", "num_selected", "hidden_size"),
    [
        (0, 16, 128),
        (4, 0, 128),
        (4, 16, 0),
        (1, 1, 1),
        (3, 15, 65),
        (5, 17, 130),
        (7, 33, 300),
        (4, 257, 1536),
        (8, 4096, 2560),
        (4, 4096, 5376),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_selected_logits_npu_shapes_and_dtypes(num_tokens, num_selected, hidden_size, dtype):
    torch.manual_seed(42)
    vocab_size = max(64, num_selected * 2)
    w = torch.randn(vocab_size, hidden_size, device="npu", dtype=dtype) * 0.1
    sel = torch.randint(0, vocab_size, (num_tokens, num_selected), device="npu", dtype=torch.long)
    h = torch.randn(num_tokens, hidden_size, device="npu", dtype=dtype) * 0.1

    actual = selected_logits(w, sel, h)
    expected = (w.float()[sel] * h.float()[:, None, :]).sum(-1).to(dtype)

    assert actual.shape == (num_tokens, num_selected)
    assert actual.dtype == dtype
    if num_tokens > 0 and num_selected > 0:
        _assert_matches_reference(actual.cpu(), expected.cpu(), dtype)


@pytest.mark.parametrize("sel_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_selected_logits_npu_non_contiguous_and_index_dtypes(sel_dtype):
    torch.manual_seed(13)
    w_base = torch.randn(64, 150, device="npu", dtype=torch.bfloat16) * 0.1
    w = w_base[::2, ::2]  # [32, 75], non-contiguous
    sel_base = torch.randint(0, 32, (10, 40), device="npu", dtype=sel_dtype)
    sel = sel_base[::2, ::2]  # [5, 20], non-contiguous
    h_base = torch.randn(10, 150, device="npu", dtype=torch.bfloat16) * 0.1
    h = h_base[::2, ::2]  # [5, 75], non-contiguous

    actual = selected_logits(w, sel, h)
    expected = (w.float()[sel.long()] * h.float()[:, None, :]).sum(-1).to(torch.bfloat16)
    _assert_matches_reference(actual.cpu(), expected.cpu(), torch.bfloat16)


@pytest.mark.parametrize(("num_selected", "hidden_size"), [(64, 512), (4096, 2560), (4096, 5376)])
@torch.inference_mode()
def test_selected_logits_reuses_compiled_kernel_for_dynamic_batch(monkeypatch, num_selected, hidden_size):
    torch.manual_seed(7)
    vocab_size = max(256, num_selected * 2)
    w = torch.randn(vocab_size, hidden_size, device="npu", dtype=torch.bfloat16) * 0.05
    sel = torch.randint(0, vocab_size, (32, num_selected), device="npu", dtype=torch.long)
    h = torch.randn(32, hidden_size, device="npu", dtype=torch.bfloat16) * 0.05

    # Warm up compilation at T=1.
    selected_logits(w, sel[:1], h[:1])

    def unexpected_compile(*args, **kwargs):
        pytest.fail("A new token count T must reuse the compiled selected_logits kernel")

    monkeypatch.setattr(_selected_logits_kernel, "_do_compile", unexpected_compile)
    for batch in (2, 4, 7, 16, 32):
        out = selected_logits(w, sel[:batch], h[:batch])
        assert out.shape == (batch, num_selected)


@pytest.mark.skipif(
    find_spec("vllm.model_executor.layers.hierarchical_lm_head") is None,
    reason="vLLM lacks HierarchicalLMHead",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_hierarchical_lm_head_aclgraph_replay_via_override(dtype):
    # tests/e2e/conftest.py registers TRITON_KERNEL_OVERRIDES and asserts
    # hierarchical_lm_head.selected_logits delegates to our Triton impl.
    from vllm.model_executor.layers.hierarchical_lm_head import HierarchicalLMHead

    device = "npu"
    head = HierarchicalLMHead(4, 8, 4, 2).to(device=device, dtype=dtype)
    with torch.no_grad():
        head.centroids.weight.copy_(torch.eye(4, device=device, dtype=dtype))
        head.token_ordering.copy_(torch.tensor([7, 2, 5, 0, 6, 1, 4, 3], device=device))
    weight = torch.arange(32, dtype=dtype, device=device).reshape(8, 4)

    for batch in (1, 3, 7):
        hidden = torch.tensor([[1.0, 4.0, 2.0, 3.0]], device=device, dtype=dtype).repeat(batch, 1)
        logits = head(hidden, weight)
        selected = torch.tensor([5, 0, 4, 3], device=device)
        reference = torch.full_like(logits, torch.finfo(logits.dtype).min)
        reference[:, selected] = (hidden.float() @ weight.float().T).to(dtype)[:, selected]
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        torch.testing.assert_close(head.get_top_tokens(hidden, weight), reference.argmax(-1))

        hidden_buf = hidden.clone()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = head.get_top_tokens(hidden_buf, weight)
        graph.replay()
        torch.testing.assert_close(captured, reference.argmax(-1))

        # Mutate hidden_buf in-place to route to clusters 0 & 2 -> [7, 2, 6, 1].
        new_hidden = torch.tensor([[4.0, 1.0, 3.0, 2.0]], device=device, dtype=dtype).repeat(batch, 1)
        hidden_buf.copy_(new_hidden)
        graph.replay()
        expected_new = head.get_top_tokens(new_hidden, weight)
        torch.testing.assert_close(captured, expected_new)
