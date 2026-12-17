# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV lifecycle, cache writes and graph replay against reconstructed KV."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.attention.attention_nova_kv import NovaKVAttentionImpl
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.nova_kv.cache import write_planar_packets
from vllm_ascend.quantization.methods.kv_cache.nova_kv.cache import planar_cache_views
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import NovaKVCodec

pytestmark = pytest.mark.skipif(
    not HAS_TILELANG or not torch.npu.is_available() or not is_950(), reason="requires Ascend 950 and TileLang"
)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_windowless_replay_writes_live_slots_only(batch):
    torch.manual_seed(319)
    device, heads, groups, dim, capacity = "npu:0", 1, 6, 256, 768
    identity = torch.eye(dim, device=device)[None]
    codec = NovaKVCodec(
        torch.randn(heads, dim, device=device) * 0.1,
        identity,
        identity,
        identity,
        torch.randn(heads, 64, 256, 4, device=device).half(),
        torch.randn(heads, 64, 256, 4, device=device).half(),
    )
    history_key = torch.randn(batch, capacity, heads, dim, device=device, dtype=torch.bfloat16)
    history_value = torch.randn_like(history_key)
    impl = object.__new__(NovaKVAttentionImpl)
    impl.head_size, impl.num_kv_heads, impl.num_heads = dim, heads, heads * groups
    impl.scale = 1 / 16
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=capacity))
    impl.nova_codec = codec
    query = torch.randn(batch, heads * groups, dim, device=device, dtype=torch.bfloat16)
    key, value, output = (
        history_key[:, 0].clone().contiguous(),
        history_value[:, 0].clone().contiguous(),
        torch.empty_like(query),
    )
    cache = torch.zeros(batch * 6, 128, heads, 134, dtype=torch.uint8, device=device)
    views = planar_cache_views(cache)
    encoded = codec.encode(history_key.flatten(0, 1), history_value.flatten(0, 1), chunk_size=64)
    write_planar_packets(views, torch.arange(batch * capacity, device=device), *encoded)
    reconstructed = codec.decode(*encoded)
    metadata = SimpleNamespace(
        seq_lens_list=[1] * batch,
        seq_lens_gpu=torch.ones(batch, dtype=torch.int32, device=device),
        block_tables=torch.arange(batch * 6, dtype=torch.int32, device=device).reshape(batch, 6),
        slot_mapping=torch.full((batch,), -1, dtype=torch.int64, device=device),
        attn_state=AscendAttentionState.DecodeOnly,
    )

    def run():
        return impl.forward(SimpleNamespace(), query, key, value, cache, metadata, output=output)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    for step, length in enumerate((333, 513, 700)):
        # Restore the previous replay's skipped destination before it becomes history.
        write_planar_packets(views, torch.arange(batch * capacity, device=device), *encoded)
        query.normal_(0, 0.2)
        expected = torch.zeros_like(query)
        for row in range(batch):
            request = (row + step) % batch
            metadata.seq_lens_gpu[row] = length
            metadata.slot_mapping[row] = request * capacity + length - 1
            metadata.block_tables[row].copy_(torch.arange(request * 6, request * 6 + 6, device=device))
            key[row].copy_(history_key[request, length - 1])
            value[row].copy_(history_value[request, length - 1])
            # Destroy both destination codes and RMS before replay. A stale read must fail.
            page, offset = divmod(request * capacity + length - 1, 128)
            for view in views:
                view[page, :, :, offset].zero_()
            dense_key, dense_value = [
                x[request * capacity : request * capacity + length].clone() for x in reconstructed
            ]
            scores = torch.einsum("hgd,thd->hgt", query[row].reshape(heads, groups, dim).float(), dense_key) / 16
            expected[row] = torch.einsum("hgt,thd->hgd", scores.softmax(-1), dense_value).reshape_as(expected[row])
        if batch > 1:
            metadata.slot_mapping[-1] = -1
            expected[-1].zero_()
        untouched = [plane[-1, :, :, -1].clone() for plane in views]
        graph.replay()
        if batch > 1:
            for plane in views:
                assert torch.count_nonzero(plane[page, :, :, offset]).item() == 0
        for plane, sentinel in zip(views, untouched, strict=True):
            torch.testing.assert_close(plane[-1, :, :, -1], sentinel, rtol=0, atol=0)
        for row in range(max(1, batch - 1)):
            request = (row + step) % batch
            slot = request * capacity + length - 1
            page, offset = divmod(slot, 128)
            for plane, ref in zip(views, encoded, strict=True):
                torch.testing.assert_close(plane[page, :, :, offset], ref[slot], atol=0, rtol=0)
        actual = captured.clone()
        eager = run().clone()
        torch.npu.synchronize()
        torch.testing.assert_close(actual, eager, rtol=0.01, atol=0.003)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.01)


def test_mtp3_verification_is_causal():
    torch.manual_seed(714)
    device = "npu:0"
    identity = torch.eye(256, device=device)[None]
    codec = NovaKVCodec(
        torch.zeros(1, 256, device=device),
        identity,
        identity,
        identity,
        torch.randn(1, 64, 256, 4, device=device).half(),
        torch.randn(1, 64, 256, 4, device=device).half(),
    )
    impl = object.__new__(NovaKVAttentionImpl)
    impl.head_size, impl.num_kv_heads, impl.num_heads, impl.scale = 256, 1, 6, 1 / 16
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=2048))
    impl.nova_codec = codec
    impl._codec(None, device)
    cache = torch.zeros(16, 128, 1, 134, dtype=torch.uint8, device=device)
    views = planar_cache_views(cache)
    query = torch.randn(4, 6, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(130, 1, 256, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    packets = codec.encode(k, v)
    slots = torch.arange(130, device=device)
    write_planar_packets(views, slots, *packets)
    table = torch.arange(16, device=device, dtype=torch.int32)[None]
    ends = torch.tensor([130], device=device, dtype=torch.int32)
    output = impl._verify_compressed(query, codec, views, table, ends, slots[-4:], 4, torch.empty_like(query))
    dense_k, dense_v = codec.decode(*packets)
    for i in range(4):
        length = 127 + i
        scores = (query[i].float() @ dense_k[:length, 0].T) / 16
        expected = scores.softmax(-1) @ dense_v[:length, 0]
        torch.testing.assert_close(output[i].float(), expected, rtol=0.02, atol=0.01)
