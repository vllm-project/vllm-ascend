# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft attention must replace target-cache queries without mutating history."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.hy_v4_flash.dequantize_c8_rows import dequantize_c8_rows
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="HY4 DFly model APIs require paired vLLM main")

if not vllm_version_is("0.34.0"):
    from vllm_ascend.models.hy_v4_flash import dfly
    from vllm_ascend.models.hy_v4_flash.dfly import DFlyAttention, target_attention_layers


@pytest.mark.parametrize("batch", [1, 10, 16, 32])
def test_paged_c8_tiles_requests_without_gathering_history(monkeypatch, batch):
    width, block_size = 6, 64
    layer = DFlyAttention.__new__(DFlyAttention)
    torch.nn.Module.__init__(layer)
    positions = torch.arange(batch * width).view(batch, width)
    selected = torch.zeros(batch, width, 128 + width, dtype=torch.int32)
    layer.context = (block_size, torch.zeros(batch, 4, dtype=torch.int32), selected, positions)
    target = torch.nn.Module()
    target.kv_cache = torch.zeros(4, 1, block_size, 688, dtype=torch.uint8)
    target.cache_width = 688
    target.dfly_c8_cache = torch.zeros((4 + 8) * block_size, 656, dtype=torch.uint8)
    target.dfly_c8_scratch_pages = 8
    target.write_dfly_c8_cache = lambda *args: None
    layer.bind_target(target)
    query = torch.arange(batch * width).float().view(-1, 1, 1)
    monkeypatch.setattr(layer, "_absorb_query", lambda *_: (query, torch.ones(1, 1, 1)))
    monkeypatch.setattr(layer, "_quantize_c8", lambda x: (x, x))
    layer.learnable_sink_param = torch.zeros(1)
    layer.scale = 1.0
    seen = []

    def attend(q, cache, table, block, first_page, *args, **kwargs):
        assert cache is target.dfly_c8_cache
        assert block == block_size and first_page == 4
        assert kwargs["write_cache"] is target.write_dfly_c8_cache
        assert table.shape[0] <= 8
        seen.append(q.shape[0] // width)
        return q

    monkeypatch.setattr(dfly, "draft_paged_c8_attention", attend)
    out = torch.empty(batch * width, 1)
    layer._forward_paged(None, None, None, None, query, query, positions, out)
    torch.testing.assert_close(out, query.flatten(1))
    assert seen == [min(8, batch - first) for first in range(0, batch, 8)]


@pytest.mark.parametrize("batch", [1, 10])
@pytest.mark.parametrize("width", [1, 5])
def test_draft_attention_substitutes_causal_query_rows(batch, width):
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
    for request, history in enumerate(history_lengths):
        candidates = torch.arange(history + width)
        selected[request, :, 1 : 1 + candidates.numel()] = candidates
    selected.masked_fill_(selected > positions[..., None], -1)

    layer = DFlyAttention.__new__(DFlyAttention)
    torch.nn.Module.__init__(layer)
    layer.context = (page_size, pages, selected, positions)
    target = torch.nn.Module()
    target.kv_cache = cache
    target.cache_width = target.kv_storage_width = latent + rope
    target.use_pd_decode = False
    layer.bind_target(target)
    layer._decode_index_constants = {}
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
    assert layer._forward_paged(None, None, q_nope, q_pe, kv_c, k_pe, positions, output) is output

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


@pytest.mark.parametrize("wrapper", [False, True])
def test_target_contract_accepts_text_and_language_model_wrapper(wrapper):
    attention = SimpleNamespace(
        layer_name="target.0", kv_cache=torch.empty(0), cache_width=656, kv_storage_width=656, indexer=object()
    )
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]))
    target = SimpleNamespace(language_model=model) if wrapper else model
    config = SimpleNamespace(target_index_layer=[0], target_kv_layers=[0])
    actual, indices, caches = target_attention_layers(target, config)
    assert actual is model
    assert indices == caches == (attention,)


@pytest.mark.parametrize("missing", ["model", "indexer", "kv_cache"])
def test_target_contract_rejects_incompatible_backends(missing):
    attention = SimpleNamespace(
        layer_name="target.0", kv_cache=torch.empty(0), cache_width=656, kv_storage_width=656, indexer=object()
    )
    target = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]))
    delattr(target if missing == "model" else attention, missing)
    with pytest.raises(ValueError, match="HY4 DFly"):
        target_attention_layers(target, SimpleNamespace(target_index_layer=[0], target_kv_layers=[0]))


def test_draft_c8_codec_uses_shared_packer_without_changing_bytes(monkeypatch):
    layer = DFlyAttention.__new__(DFlyAttention)
    torch.nn.Module.__init__(layer)
    layer.use_fp8_cache = True
    payload = torch.arange(512).remainder(8).to(torch.float8_e4m3fn).repeat(2, 1).unsqueeze(1)
    scales = torch.tensor([1.0, 2.0, 4.0, 8.0]).repeat(2, 1).unsqueeze(1)
    rope = torch.arange(64, dtype=torch.bfloat16).repeat(2, 1)
    monkeypatch.setattr(layer, "_quantize_c8", lambda latent: (payload, scales))
    packed = layer._pack_kv(torch.empty(2, 512), rope)
    assert packed.dtype == torch.uint8 and packed.shape == (2, 656)
    restored = dequantize_c8_rows(packed)
    expected = payload.float().reshape(2, 4, 128) * scales.reshape(2, 4, 1)
    torch.testing.assert_close(restored[:, :512], expected.flatten(1), rtol=0, atol=0)
    torch.testing.assert_close(restored[:, 512:], rope.float(), rtol=0, atol=0)
