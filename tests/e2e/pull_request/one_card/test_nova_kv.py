# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV lifecycle, cache writes and graph replay against reconstructed KV."""

import pytest
import torch
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

pytest.importorskip("torch_npu")

from vllm_ascend.attention.attention_nova_kv import AscendNovaKVMetadata
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.nova_kv import NovaKVDecode
from vllm_ascend.ops.tilelang.nova_kv.cache_io import write_vector
from vllm_ascend.ops.tilelang.nova_kv.decode_prepare import register_codec, reserve_codec
from vllm_ascend.ops.tilelang.nova_kv.encode import encode_vector
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks
from vllm_ascend.quantization.methods.kv_cache.nova_kv.gqa import NovaKVAttention, NovaKVGQA, pack_decode_planes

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
    scales = torch.zeros(pages, heads, 2, 128, dtype=torch.bfloat16, device=device)
    return codes, torch.zeros_like(codes), scales


def _encode(books, key, value):
    kc, kr = encode_vector(key, books.key.transform, books.key.centers, books.key.mean)
    vc, vr = encode_vector(value, books.value.transform, books.value.centers)
    return kc, vc, torch.stack((kr, vr), -1).bfloat16()


def _write(views, slots, k, v, scales):
    for index, codes in enumerate((k, v)):
        write_vector(views[index], views[2], slots, codes, scales[..., index].float().contiguous(), index)


def _reconstruct(books, k, v, scales):
    # The test uses identity transforms. Reconstruct independently.
    result = []
    for i, (codes, centers) in enumerate(((k, books.key.centers), (v, books.value.centers))):
        index = codes.long() + torch.arange(64, device=k.device) * 256
        vectors = centers.view(-1, 4).index_select(0, index.flatten()).float().view(-1, 1, 256)
        result.append(vectors * scales[..., i : i + 1].float())
    return result[0] + books.key.mean, result[1]


@pytest.mark.parametrize(
    "batch,width,groups,joint", [(1, 1, 6, False), (2, 1, 6, False), (3, 1, 3, True), (4, 1, 6, True), (2, 4, 6, False)]
)
def test_windowless_replay_writes_live_slots_only(batch, width, groups, joint):
    """Check replayed attention and every cache byte with both padding and full batches."""
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    torch.manual_seed(319)
    device, heads, dim, capacity = torch.device("npu", 0), 1, 256, 768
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
    tokens = batch * width
    decoder = NovaKVDecode(capacity, tokens, heads, groups, device, 1 / 16)
    planes = pack_decode_planes(books.decode_books) if joint else None
    packed = books.decode_books.transpose(-1, -2).contiguous() if joint else None
    impl = NovaKVAttention(NovaKVGQA(books), decoder, heads, groups, 1 / 16, width, planes, packed)
    query = torch.randn(tokens, heads * groups, dim, device=device, dtype=torch.bfloat16)
    key = torch.zeros(tokens, heads, dim, device=device, dtype=torch.bfloat16)
    value, output = torch.zeros_like(key), torch.empty_like(query)
    views = _views(batch * 6, heads, device)
    encoded = _encode(books, history_key.flatten(0, 1), history_value.flatten(0, 1))
    _write(views, torch.arange(batch * capacity, device=device), *encoded)
    reconstructed = _reconstruct(books, *encoded)
    metadata = AscendNovaKVMetadata(
        seq_lens_list=[1] * batch,
        seq_lens_gpu=torch.ones(batch, dtype=torch.int32, device=device),
        block_tables=torch.arange(batch * 6, dtype=torch.int32, device=device).reshape(batch, 6),
        slot_mapping=torch.full((tokens,), -1, dtype=torch.int64, device=device),
        attn_state=AscendAttentionState.DecodeOnly if width == 1 else AscendAttentionState.SpecDecoding,
        nova_verify_width=width if width > 1 else 0,
    )

    def run():
        return impl.forward(query, key, value, views, metadata, output, decode_only=width == 1)

    # An eager forward here would hide missing registrations before graph capture.
    if joint:
        reserve_codec(device, heads, tokens)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        register_codec(views, (tokens,), width, groups, joint)
        decoder.register_warmup(views, (tokens,), width=width, pipelined=joint)
    registry.warmup()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    # For MTP, a short prefix exposes leakage from future candidates. The
    # other two replays straddle page boundaries with different request lengths.
    lengths = (333, 513, 700) if width == 1 else (5, 130, 258)
    for step, length in enumerate(lengths):
        # Restore the previous replay's skipped destination before it becomes history.
        _write(views, torch.arange(batch * capacity, device=device), *encoded)
        query.normal_(0, 0.2)
        expected = torch.zeros_like(query)
        expected_cache = [tensor.clone() for tensor in encoded]
        skip_last = batch > 1 and step != 1
        for row in range(batch):
            request = (row + step) % batch
            end = length + (row if width > 1 else 0)
            metadata.seq_lens_gpu[row] = end
            metadata.block_tables[row].copy_(torch.arange(request * 6, request * 6 + 6, device=device))
            base = request * capacity
            for i in range(width):
                token = row * width + i
                pos = end - width + i
                slot = base + pos
                live = not (skip_last and token == tokens - 1)
                metadata.slot_mapping[token] = slot if live else -1
                key[token].copy_(history_key[request, pos])
                value[token].copy_(history_value[request, pos])
                # Poison both indices and RMS values to detect stale entries after replay.
                page, offset = divmod(slot, 128)
                for plane, ref in zip(views, expected_cache, strict=True):
                    poison = (ref[slot] == 0).to(plane.dtype)
                    plane[page, :, :, offset].copy_(poison)
                    if not live:
                        ref[slot].copy_(poison)
                if live:
                    dense_key, dense_value = [x[base : slot + 1, 0] for x in reconstructed]
                    scores = (query[token].float() @ dense_key.T) / 16
                    expected[token].copy_(scores.softmax(-1) @ dense_value)
        graph.replay()
        # Check the whole page pool before eager execution can repair a missed
        # write. This includes both ends of the pool and the skipped destination.
        for plane, ref in zip(views, expected_cache, strict=True):
            packets = plane.permute(0, 3, 1, 2).reshape_as(ref)
            torch.testing.assert_close(packets, ref, atol=0, rtol=0)
        actual = captured.clone()
        eager = run().clone()
        torch.npu.synchronize()
        torch.testing.assert_close(actual, eager, rtol=0.01, atol=0.003)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.01)


@pytest.mark.parametrize("rows,tile", [(1, None), (3, None), (129, None), (129, 128)])
def test_prefill_attends_to_compressed_prefix_and_current_causal_chunk(monkeypatch, rows, tile):
    torch.manual_seed(222)
    if tile is not None:
        # Exercise the final one-row chunk after a full tile. Current K/V
        # must remain in BF16 and the history still comes from both VQ planes.
        monkeypatch.setattr(f"{NovaKVAttention.__module__}.PREFILL_TILE_TOKENS", tile)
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
    meta = AscendNovaKVMetadata(
        nova_is_prefilling=[True],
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
