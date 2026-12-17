# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV lifecycle, cache writes and graph replay against reconstructed KV."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.nova_kv.cache import read_history, read_vector, write_vector
from vllm_ascend.ops.triton.nova_kv.encode import encode_vector
from vllm_ascend.ops.triton.nova_kv.prefill import merge_history
from vllm_ascend.ops.triton.nova_kv.query import transform
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks
from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import NovaKVGQA, merge_attention_segments, prefill_writes

pytestmark = pytest.mark.skipif(
    not HAS_TILELANG or not torch.npu.is_available() or not is_950(), reason="requires Ascend 950 and TileLang"
)


def _views(pages, heads, device):
    codes = torch.zeros(pages, heads, 64, 128, dtype=torch.uint8, device=device)
    scales = torch.zeros(pages, heads, 3, 128, dtype=torch.bfloat16, device=device)
    return codes, torch.zeros_like(codes), scales


def _encode(books, key, value):
    kc, kr = encode_vector(key, books.key.transform, books.key.centers, books.key.mean)
    vc, vr = encode_vector(value, books.value.transform, books.value.centers)
    return kc, vc, torch.stack((kr, vr, torch.zeros_like(kr)), -1).bfloat16()


def _write(views, slots, k, v, scales):
    for index, codes in enumerate((k, v)):
        write_vector(
            views[index], views[2], slots, codes, scales[..., index].float().contiguous(), index, clear_last=index == 1
        )


def _reconstruct(books, k, v, scales):
    # Identity transforms in these two graph tests. Reconstruct independently.
    result = []
    for i, (codes, centers) in enumerate(((k, books.key.centers), (v, books.value.centers))):
        index = codes.long() + torch.arange(64, device=k.device) * 256
        vectors = centers.view(-1, 4).index_select(0, index.flatten()).float().view(-1, 1, 256)
        result.append(vectors * scales[..., i : i + 1].float())
    return result[0] + books.key.mean, result[1]


@pytest.mark.parametrize("dim,rows", [(256, 0), (256, 1), (256, 5), (256, 127), (256, 128), (256, 257), (512, 32)])
def test_vector_quantization(dim, rows):
    torch.manual_seed(143)
    x = torch.randn(rows, 1, dim)
    centers = torch.randn(1, dim // 4, 256, 4).half()
    centers[:, 0].zero_()
    matrix = torch.eye(dim).unsqueeze(0)
    codes, rms = encode_vector(x.npu(), matrix.npu(), centers.npu())
    if rows == 0:
        assert codes.numel() == rms.numel() == 0
        return
    exact_scale = x.square().mean(-1).sqrt().clamp_min(1e-8)
    normalized = (x / exact_scale[..., None]).reshape(rows, 1, dim // 4, 1, 4)
    dists = (normalized - centers.float()).square().sum(-1)
    torch.testing.assert_close(rms.cpu(), exact_scale, atol=2e-6, rtol=2e-6)
    selected = dists.gather(-1, codes.cpu().long().unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(selected, dists.amin(-1), atol=5e-6, rtol=2e-5)
    assert not codes.cpu()[..., 0].any()
    plane = torch.zeros(3, 1, dim // 4, 128, device="npu", dtype=torch.uint8)
    scales = torch.zeros(3, 1, 1, 128, device="npu", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="npu")
    write_vector(plane, scales, slots, codes, rms, 0)
    decoded = read_vector(plane, scales, torch.arange(3, dtype=torch.int32, device="npu"), centers.npu(), 0, 0, rows)
    ref = centers[0, torch.arange(dim // 4), codes.cpu().long()].reshape(rows, 1, dim)
    torch.testing.assert_close(decoded.cpu(), (ref.float() * rms.cpu().bfloat16().float()[..., None]).bfloat16())


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_windowless_replay_writes_live_slots_only(batch):
    torch.manual_seed(319)
    device, heads, groups, dim, capacity = "npu:0", 1, 6, 256, 768
    identity = torch.eye(dim, device=device)[None]
    books = GQACodebooks.from_tensors(
        torch.randn(heads, dim, device=device) * 0.1,
        identity,
        identity,
        identity,
        torch.randn(heads, 64, 256, 4, device=device).half(),
        torch.randn(heads, 64, 256, 4, device=device).half(),
    )
    history_key = torch.randn(batch, capacity, heads, dim, device=device, dtype=torch.bfloat16)
    history_value = torch.randn_like(history_key)
    impl = object.__new__(NovaKVGQA)
    impl.head_size, impl.num_kv_heads, impl.num_heads = dim, heads, heads * groups
    impl.scale = 1 / 16
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=capacity))
    impl.books = books
    impl._decode_planes = books.pack_decode_planes()
    query = torch.randn(batch, heads * groups, dim, device=device, dtype=torch.bfloat16)
    key, value, output = (
        history_key[:, 0].clone().contiguous(),
        history_value[:, 0].clone().contiguous(),
        torch.empty_like(query),
    )
    views = _views(batch * 6, heads, device)
    encoded = _encode(books, history_key.flatten(0, 1), history_value.flatten(0, 1))
    _write(views, torch.arange(batch * capacity, device=device), *encoded)
    reconstructed = _reconstruct(books, *encoded)
    metadata = SimpleNamespace(
        seq_lens_list=[1] * batch,
        seq_lens_gpu=torch.ones(batch, dtype=torch.int32, device=device),
        block_tables=torch.arange(batch * 6, dtype=torch.int32, device=device).reshape(batch, 6),
        slot_mapping=torch.full((batch,), -1, dtype=torch.int64, device=device),
        attn_state=AscendAttentionState.DecodeOnly,
    )

    def run():
        return impl.forward(SimpleNamespace(), query, key, value, views, metadata, output=output)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    for step, length in enumerate((333, 513, 700)):
        # Restore the previous replay's skipped destination before it becomes history.
        _write(views, torch.arange(batch * capacity, device=device), *encoded)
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
    books = GQACodebooks.from_tensors(
        torch.zeros(1, 256, device=device),
        identity,
        identity,
        identity,
        torch.randn(1, 64, 256, 4, device=device).half(),
        torch.randn(1, 64, 256, 4, device=device).half(),
    )
    impl = object.__new__(NovaKVGQA)
    impl.head_size, impl.num_kv_heads, impl.num_heads, impl.scale = 256, 1, 6, 1 / 16
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=2048))
    impl.books = books
    views = _views(16, 1, device)
    query = torch.randn(4, 6, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(130, 1, 256, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    packets = _encode(books, k, v)
    slots = torch.arange(130, device=device)
    _write(views, slots, *packets)
    table = torch.arange(16, device=device, dtype=torch.int32)[None]
    ends = torch.tensor([130], device=device, dtype=torch.int32)
    output = impl._verify_compressed(query, books, views, table, ends, slots[-4:], 4, torch.empty_like(query))
    dense_k, dense_v = _reconstruct(books, *packets)
    for i in range(4):
        length = 127 + i
        scores = (query[i].float() @ dense_k[:length, 0].T) / 16
        expected = scores.softmax(-1) @ dense_v[:length, 0]
        torch.testing.assert_close(output[i].float(), expected, rtol=0.02, atol=0.01)


def test_prefill_permuted_partial_pages_and_padding():
    torch.manual_seed(74)
    # A non-zero base address and a gap at the end of every physical page.
    plane = torch.randint(0, 256, (4, 2 * 64 * 128 + 32), device="npu", dtype=torch.uint8)[:, 16:-16].view(
        4, 2, 64, 128
    )
    rms = torch.rand(4, 2, 3, 128, device="npu", dtype=torch.bfloat16)
    table = torch.tensor([3, 1, 0, 2], device="npu", dtype=torch.int32)
    centers = torch.randn(2, 64, 256, 4, device="npu", dtype=torch.float16)
    for start, stop in ((0, 1), (0, 127), (0, 128), (128, 387), (15, 257)):
        expected = read_vector(plane, rms, table, centers, 1, start, stop)
        out = read_history(plane, rms, table, centers, 1, start, stop)
        assert out.is_contiguous()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_prefill_merge_partial_tile_and_empty_rows():
    torch.manual_seed(1)
    a = torch.randn(1, 3, 31, 256, device="npu")
    b = torch.randn_like(a).bfloat16()
    la = torch.randn(1, 3, 31, device="npu")
    lb = torch.randn_like(la)
    la[:, 0, :] = -torch.inf
    lb[:, :, 0] = -torch.inf
    actual = merge_history(a, la, b, lb)
    expected = merge_attention_segments(a, la, b.float(), lb)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)


def test_prefill_grouped_transform_and_mean():
    torch.manual_seed(37)
    x = torch.randn(131, 2, 6, 256).bfloat16()
    matrix = torch.randn(2, 256, 256).bfloat16().float() / 16
    mean = torch.randn(2, 256) / 16
    y, bias = transform(x.npu(), matrix.npu(), correction=mean.npu(), transpose=True)
    expected = torch.einsum("thgd,hed->thge", x.float(), matrix)
    torch.testing.assert_close(y.cpu(), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(bias.cpu(), (x.float() * mean[None, :, None]).sum(-1), atol=1e-5, rtol=1e-5)


def test_prefill_writes_complete_before_next_step():
    torch.manual_seed(222)
    eye = torch.eye(256, device="npu").unsqueeze(0)
    center = torch.randn(1, 64, 256, 4, device="npu", dtype=torch.float16)
    books = GQACodebooks.from_tensors(torch.zeros(1, 256, device="npu"), eye, eye, eye, center, center)
    impl = object.__new__(NovaKVGQA)
    impl.head_size, impl.num_kv_heads, impl.num_heads, impl.scale = 256, 1, 1, 1 / 16
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024), speculative_config=None)
    impl.books = books
    slots = torch.arange(512, device="npu")
    metadata = SimpleNamespace(
        attn_state=AscendAttentionState.ChunkedPrefill,
        seq_lens_list=[512],
        actual_seq_lengths_q=[512],
        num_actual_tokens=512,
        slot_mapping=slots,
        block_tables=torch.arange(4, device="npu", dtype=torch.int32)[None],
    )
    key = torch.randn(512, 1, 256, device="npu", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn_like(key)
    expected = _views(4, 1, "npu")
    _write(expected, slots, *_encode(books, key, value))
    views = [_views(4, 1, "npu") for _ in range(2)]
    outputs = [torch.empty_like(query) for _ in views]
    with prefill_writes():
        for cache, out in zip(views, outputs):
            impl._forward_compressed(None, query, key, value, cache, metadata, out)
        key.zero_()
        value.zero_()
        slots.fill_(-1)
    for cache in views:
        torch.testing.assert_close(cache, expected, atol=0, rtol=0)
    torch.testing.assert_close(outputs[0], outputs[1])
