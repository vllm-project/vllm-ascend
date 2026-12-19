# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""NPU correctness, contract, and ACL Graph tests for HierarchicalLMHead."""

import pytest
import torch
import torch_npu  # noqa: F401
from transformers import PreTrainedConfig

import vllm_ascend.patch.worker.patch_hierarchical_lm_head  # noqa: F401
from vllm.model_executor.layers import hierarchical_lm_head as hlh_mod
from vllm.model_executor.layers.hierarchical_lm_head import HierarchicalLMHead
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_ascend.ops.triton.spec_decode.hierarchical_lm_head import (
    _selected_logits_kernel,
    selected_logits,
)


def test_worker_patch_binds_ascend_triton_selected_logits():
    assert hlh_mod.selected_logits is selected_logits


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_dynamic_routing_and_aclgraph_replay_on_npu(dtype):
    device = "npu"
    head = HierarchicalLMHead(4, 8, 4, 2).to(device=device, dtype=dtype)
    with torch.no_grad():
        head.centroids.weight.copy_(torch.eye(4, device=device, dtype=dtype))
        head.token_ordering.copy_(torch.tensor([7, 2, 5, 0, 6, 1, 4, 3], device=device))
    weight = torch.arange(32, dtype=dtype, device=device).reshape(8, 4)

    for batch in (1, 3, 7):
        hidden = torch.tensor(
            [[1.0, 4.0, 2.0, 3.0]], device=device, dtype=dtype
        ).repeat(batch, 1)
        logits = head(hidden, weight)
        selected = torch.tensor([5, 0, 4, 3], device=device)
        reference = torch.full_like(logits, torch.finfo(logits.dtype).min)
        reference[:, selected] = (hidden.float() @ weight.float().T).to(dtype)[:, selected]
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        torch.testing.assert_close(
            head.get_top_tokens(hidden, weight), reference.argmax(-1)
        )

        # Capture in ACL Graph and replay with updated in-place hidden buffer.
        hidden_buf = hidden.clone()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = head.get_top_tokens(hidden_buf, weight)
        graph.replay()
        torch.testing.assert_close(captured, reference.argmax(-1))

        # Mutate hidden_buf in-place to route to different centroids (clusters 0 & 2 -> [7, 2, 6, 1]).
        new_hidden = torch.tensor(
            [[4.0, 1.0, 3.0, 2.0]], device=device, dtype=dtype
        ).repeat(batch, 1)
        hidden_buf.copy_(new_hidden)
        graph.replay()
        expected_new = head.get_top_tokens(new_hidden, weight)
        torch.testing.assert_close(captured, expected_new)


@pytest.mark.parametrize(
    "T,K,H",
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
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_selected_logits_npu_shapes_and_dtypes(T, K, H, dtype):
    torch.manual_seed(42)
    V = max(64, K * 2)
    w = torch.randn(V, H, device="npu", dtype=dtype) * 0.1
    sel = torch.randint(0, V, (T, K), device="npu", dtype=torch.long)
    h = torch.randn(T, H, device="npu", dtype=dtype) * 0.1

    actual = selected_logits(w, sel, h)
    expected = (w.float()[sel] * h.float()[:, None, :]).sum(-1).to(dtype)

    rtol, atol = {
        torch.float32: (1e-4, 1e-4),
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (2e-2, 2e-2),
    }[dtype]
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=rtol, atol=atol)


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
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=2e-2, atol=2e-2)


@torch.inference_mode()
def test_selected_logits_reuses_compiled_kernel_for_dynamic_batch(monkeypatch):
    torch.manual_seed(7)
    w = torch.randn(256, 512, device="npu", dtype=torch.bfloat16) * 0.1
    sel = torch.randint(0, 256, (32, 64), device="npu", dtype=torch.long)
    h = torch.randn(32, 512, device="npu", dtype=torch.bfloat16) * 0.1

    # Warm up compilation at T=1.
    selected_logits(w, sel[:1], h[:1])

    def unexpected_compile(*args, **kwargs):
        pytest.fail("A new token count T must reuse the compiled selected_logits kernel")

    monkeypatch.setattr(_selected_logits_kernel, "_do_compile", unexpected_compile)
    for t in (2, 4, 7, 16, 32):
        out = selected_logits(w, sel[:t], h[:t])
        assert out.shape == (t, 64)


@pytest.mark.parametrize("default_device", ["cpu", "meta"])
def test_router_loads_through_auto_weights_loader(default_device):
    model = torch.nn.Module()
    model.masked_embedding = HierarchicalLMHead(4, 8, 4, 2)
    model.other = torch.nn.Linear(4, 4, bias=False)
    ordering = torch.tensor([3, 7, 0, 5, 2, 6, 1, 4])
    weights = [
        ("masked_embedding.centroids.weight", torch.eye(4)),
        ("other.weight", torch.eye(4)),
        ("masked_embedding.token_ordering", ordering),
    ]
    with torch.device(default_device):
        loaded = AutoWeightsLoader(model).load_weights(iter(weights))
    torch.testing.assert_close(model.masked_embedding.centroids.weight, torch.eye(4))
    torch.testing.assert_close(model.masked_embedding.token_ordering, ordering)
    assert "masked_embedding.token_ordering" in loaded


@pytest.mark.parametrize("invalid", ["duplicate", "negative", "dtype", "shape"])
def test_router_checkpoint_rejects_invalid_ordering(invalid):
    head = HierarchicalLMHead(4, 8, 4, 2)
    ordering = torch.arange(8)
    if invalid == "duplicate":
        ordering[0] = 1
    elif invalid == "negative":
        ordering[0] = -1
    elif invalid == "dtype":
        ordering = ordering.float()
    else:
        ordering = ordering[:-1]
    with pytest.raises(ValueError, match="permutation|shape"):
        head.load_weights([("token_ordering", ordering)])


def test_dense_head_path_unaffected_without_ordered_embeddings():
    config = PreTrainedConfig(use_ordered_embeddings=False)
    assert HierarchicalLMHead.from_config(config, hidden_size=4, vocab_size=8) is None
