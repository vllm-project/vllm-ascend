# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft attention must replace target-cache queries without mutating history."""

import pytest
import torch

from vllm_ascend.models.hy_v4_flash.dfly_attention import dequantize_c8_rows
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly model APIs require paired vLLM main")

if not vllm_version_is("0.34.0"):
    from vllm_ascend.models.hy_v4_flash import dfly
    from vllm_ascend.models.hy_v4_flash.dfly import DFlyAttention
    from vllm_ascend.worker.v2.spec_decode.dfly.attention_metadata import DFlyAttentionMetadata


def test_draft_attention_substitutes_causal_query_rows():
    batch = 10
    width = 5
    generator = torch.Generator().manual_seed(1024)
    heads, latent, nope, rope, value, page_size = 2, 4, 3, 2, 3, 4
    history_lengths = [3 + request % 3 for request in range(batch)]
    max_history = max(history_lengths)
    pages_per_request = (max_history + width + page_size - 1) // page_size
    pages = torch.randperm(batch * pages_per_request, generator=generator).view(batch, -1)
    cache = torch.randn(batch * pages_per_request * page_size, latent + rope, generator=generator)
    original_cache = cache.clone()
    positions = torch.tensor(history_lengths)[:, None] + torch.arange(width)
    selected = torch.full((batch, width, 1 + max_history + width), -1, dtype=torch.long)
    shared_history = torch.full((batch, 1 + max_history), -1, dtype=torch.long)
    for request, history in enumerate(history_lengths):
        candidates = torch.arange(history + width)
        selected[request, :, 1 : 1 + candidates.numel()] = candidates
        shared_history[request, 1 : 1 + history] = candidates[:history]
    selected.masked_fill_(selected > positions[..., None], -1)

    layer = DFlyAttention.__new__(DFlyAttention)
    torch.nn.Module.__init__(layer)
    layer.context = DFlyAttentionMetadata(
        block_size=page_size,
        block_table=pages,
        indices=selected,
        query_positions=positions,
        shared_history=shared_history,
    )
    target = torch.nn.Module()
    target.kv_cache = cache
    target.cache_width = target.kv_storage_width = latent + rope
    layer.bind_target(target)
    layer._decode_key_projection = torch.randn(heads, nope, latent, generator=generator)
    layer._decode_value_projection = torch.randn(heads, latent, value, generator=generator)
    layer.use_fp8_cache = layer.native_decode_attention = False
    layer.latent_dim = latent
    layer.scale = (latent + rope) ** -0.5
    layer.learnable_sink_param = torch.randn(heads, generator=generator)
    q_nope = torch.randn(batch * width, heads, nope, generator=generator)
    q_pe = torch.randn(batch * width, heads, rope, generator=generator)
    kv_c = torch.randn(batch * width, latent, generator=generator)
    k_pe = torch.randn(batch * width, rope, generator=generator)
    output = torch.empty(batch * width, heads * value)
    assert layer._forward_paged(q_nope, q_pe, kv_c, k_pe, output) is output

    # Build dense causal histories independently of the paged reader and draft
    # substitution: stale target-cache rows at query positions must be ignored.
    expected = []
    queries = torch.cat((torch.einsum("qhi,hij->qhj", q_nope, layer._decode_key_projection), q_pe), -1)
    draft_kv = torch.cat((kv_c, k_pe), -1).view(batch, width, -1)
    for request, history in enumerate(history_lengths):
        offsets = torch.arange(history)
        slots = pages[request, offsets // page_size] * page_size + offsets % page_size
        for step in range(width):
            rows = torch.cat((cache[slots], draft_kv[request, : step + 1]))
            scores = queries[request * width + step] @ rows.T * layer.scale
            probabilities = torch.cat((scores, layer.learnable_sink_param[:, None]), -1).softmax(-1)[:, :-1]
            context = probabilities @ rows[:, :latent]
            expected.append(torch.einsum("hl,hlv->hv", context, layer._decode_value_projection).flatten())
    torch.testing.assert_close(output, torch.stack(expected), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cache, original_cache, rtol=0, atol=0)


def test_draft_c8_codec_uses_shared_packer_without_changing_bytes(monkeypatch):
    payload = (
        torch.stack((torch.arange(512).remainder(8), -torch.arange(512).remainder(4)))
        .to(torch.float8_e4m3fn)
        .unsqueeze(1)
    )
    scales = torch.tensor([[1.0, 2.0, 4.0, 8.0], [0.5, 1.0, 2.0, 4.0]]).unsqueeze(1)
    rope = torch.stack((torch.arange(64), -torch.arange(64) - 1)).bfloat16()
    layer = DFlyAttention.__new__(DFlyAttention)
    torch.nn.Module.__init__(layer)
    layer.use_fp8_cache = True
    monkeypatch.setattr(layer, "_quantize_c8", lambda latent: (payload, scales))
    packed = layer._pack_kv(torch.empty(2, 512), rope)
    assert packed.dtype == torch.uint8 and packed.shape == (2, 656)
    restored = dequantize_c8_rows(packed)
    expected = payload.float().reshape(2, 4, 128) * scales.reshape(2, 4, 1)
    torch.testing.assert_close(restored[:, :512], expected.flatten(1), rtol=0, atol=0)
    torch.testing.assert_close(restored[:, 512:], rope.float(), rtol=0, atol=0)


def test_residual_fallback_preserves_inputs_and_rounding():
    dtype = torch.bfloat16
    torch.manual_seed(1024)
    hidden, residual = (torch.randn(3, 32).to(dtype)[:, ::2] for _ in range(2))
    norm = torch.nn.RMSNorm(16, eps=1e-6, dtype=dtype)
    before = hidden.clone(), residual.clone()
    expected = (hidden.float() + residual.float()).to(dtype)
    normalized, updated = dfly._draft_add_rms_norm(hidden, residual, norm)
    torch.testing.assert_close(updated, expected, rtol=0, atol=0)
    torch.testing.assert_close(normalized, norm(expected))
    assert updated.data_ptr() != hidden.data_ptr()
    for actual, original in zip((hidden, residual), before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
