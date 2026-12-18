# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV lifecycle, cache writes and graph replay against reconstructed KV."""

import pytest
import torch
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

pytest.importorskip("torch_npu")

from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata
from vllm_ascend.attention.nova_kv import NovaKVAttention
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.nova_kv.cache import write_vector
from vllm_ascend.ops.triton.nova_kv.encode import encode_vector
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks
from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import NovaKVGQA

pytestmark = pytest.mark.skipif(
    not HAS_TILELANG or not torch.npu.is_available() or not is_950(), reason="requires Ascend 950 and TileLang"
)


@pytest.fixture(autouse=True)
def worker_workspace():
    pytest.importorskip("tilelang.ascend")
    torch.npu.set_device(0)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield
    torch.npu.synchronize()
    reset_workspace_manager()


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
    # The test uses identity transforms. Reconstruct independently.
    result = []
    for i, (codes, centers) in enumerate(((k, books.key.centers), (v, books.value.centers))):
        index = codes.long() + torch.arange(64, device=k.device) * 256
        vectors = centers.view(-1, 4).index_select(0, index.flatten()).float().view(-1, 1, 256)
        result.append(vectors * scales[..., i : i + 1].float())
    return result[0] + books.key.mean, result[1]


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_windowless_replay_writes_live_slots_only(batch):
    from vllm_ascend.ops.tilelang.nova_kv_decode import NovaKVDecode

    torch.manual_seed(319)
    device, heads, groups, dim, capacity = torch.device("npu", 0), 1, 6, 256, 768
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
    decoder = NovaKVDecode(capacity, batch, heads, groups, device, 1 / 16)
    impl = NovaKVAttention(NovaKVGQA(books), decoder, heads, groups, 1 / 16)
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
    metadata = AscendMetadata(
        seq_lens_list=[1] * batch,
        seq_lens_gpu=torch.ones(batch, dtype=torch.int32, device=device),
        block_tables=torch.arange(batch * 6, dtype=torch.int32, device=device).reshape(batch, 6),
        slot_mapping=torch.full((batch,), -1, dtype=torch.int64, device=device),
        attn_state=AscendAttentionState.DecodeOnly,
    )

    def run():
        return impl.forward(query, key, value, views, metadata, output, decode_only=True)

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


@pytest.mark.parametrize("rows", [3, 129])
def test_prefill_attends_to_compressed_prefix_and_current_causal_chunk(rows):
    from vllm_ascend.ops.tilelang.nova_kv_decode import NovaKVDecode

    torch.manual_seed(222)
    device = torch.device("npu", 0)
    prefix, capacity, groups, dim = 137, 384, 6, 256
    eye = torch.eye(dim, device=device)[None]
    centers = torch.randn(1, 64, 256, 4, device=device, dtype=torch.float16)
    books = GQACodebooks.from_tensors(torch.randn(1, dim, device=device) / 8, eye, eye, eye, centers, -centers)
    decoder = NovaKVDecode(capacity, 1, 1, groups, device, 1 / 16)
    owner = NovaKVAttention(NovaKVGQA(books), decoder, 1, groups, 1 / 16)
    views = _views(3, 1, device)
    key = torch.randn(prefix + rows, 1, dim, device=device, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn(rows, groups, dim, device=device, dtype=torch.bfloat16)
    slots = torch.arange(prefix + rows, device=device)
    encoded = _encode(books, key[:prefix], value[:prefix])
    _write(views, slots[:prefix], *encoded)
    meta = AscendMetadata(
        seq_lens_list=[prefix + rows],
        actual_seq_lengths_q=[rows],
        num_actual_tokens=rows,
        slot_mapping=slots[prefix:],
        block_tables=torch.arange(3, device=device, dtype=torch.int32)[None],
        attn_mask=torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1),
    )
    out = torch.empty_like(query)
    owner.forward(query, key[prefix:], value[prefix:], views, meta, out, decode_only=False)
    dense_key, dense_value = _reconstruct(books, *encoded)
    keys = torch.cat((dense_key, key[prefix:].float()))[:, 0].cpu()
    values = torch.cat((dense_value, value[prefix:].float()))[:, 0].cpu()
    scores = (query.cpu().float() @ keys.T) / 16
    causal = torch.arange(prefix + rows)[None, :] > (prefix + torch.arange(rows))[:, None]
    expected = scores.masked_fill(causal[:, None, :], -torch.inf).softmax(-1) @ values
    torch.testing.assert_close(out.float().cpu(), expected, atol=0.015, rtol=0.02)
    # Synchronous prefill must publish the current chunk before the next step.
    for plane, reference in zip(views, _encode(books, key[prefix:], value[prefix:]), strict=True):
        written = plane.permute(0, 3, 1, 2).reshape(capacity, 1, -1)[prefix : prefix + rows]
        torch.testing.assert_close(written, reference, atol=0, rtol=0)
