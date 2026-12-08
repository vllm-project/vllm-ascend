# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native PCP cache preparation: real CPU math, mocked device operators/HCCL."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_v41_cp
from vllm_ascend.models.deepseek_v41.indexer import DeepseekV41Indexer


def _rotary(value, cos, sin, *, start, end, **kwargs):
    if value.shape[0] == 0:
        return
    x = value[..., start:end].clone()
    paired = x.reshape(x.shape[0], -1, (end - start) // 2, 2)
    rotated = torch.stack((-paired[..., 1], paired[..., 0]), dim=-1).reshape_as(x)
    value[..., start:end] = x * cos.reshape(-1, 1, end - start) + rotated * sin.reshape(-1, 1, end - start)


def _quantize(value, **kwargs):
    scale = value.float().abs().amax(dim=-1).clamp_min(1e-6) / 127
    quantized = (value.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def _scatter(cache, slots, values):
    valid = slots[:, 0] >= 0
    cache[slots[valid, 0].long(), slots[valid, 1].long(), 0] = values[valid].to(cache.dtype)


def _publish(packet, restore, kv_slots, index_slots, caches):
    """Replace only the NPU publication boundary with exact CPU copies."""
    restored = packet.index_select(0, restore)
    widths = [cache.shape[-1] * cache.element_size() for cache in caches]
    for fragment, cache, slots in zip(restored.split(widths, -1), caches, (kv_slots, index_slots, index_slots)):
        values = fragment.clone(memory_format=torch.contiguous_format).view(cache.dtype)
        _scatter(cache, slots, values)


@pytest.mark.parametrize("world", [4, 8])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("layout", ["prefill", "mixed", "empty"])
@pytest.mark.parametrize("graph_padding", [False, True])
def test_local_cache_matches_global_reference(monkeypatch, world, ratio, layout, graph_padding):
    torch.manual_seed(7)
    count = 1 if layout == "empty" else 2 * world + 3
    ids = [[g for g in range(count) if g % world == rank] for rank in range(world)]
    if layout == "mixed":
        # The existing restore map selects one copy of a replicated decode row.
        ids = [[count - 1] + [g for g in rows if g != count - 1] for rows in ids]
    padded = max(map(len, ids)) + 2
    restore = [next(rank * padded + rows.index(g) for rank, rows in enumerate(ids) if g in rows) for g in range(count)]
    if graph_padding:
        restore.append(0)
    positions = torch.arange(count) + 5
    source_positions = positions if ratio == 1 else torch.where(positions % 2 == 1, positions - 1, 0)
    angles = source_positions.float()[:, None, None] / 11
    cos, sin = angles.cos().expand(-1, 1, 2), angles.sin().expand(-1, 1, 2)
    latent = torch.randn(count, 8, dtype=torch.bfloat16)
    if ratio == 2:
        latent[positions % 2 == 0] = 0
    slots = torch.stack((torch.arange(count), torch.zeros(count, dtype=torch.long)), dim=-1)
    if ratio == 2:
        slots[positions % 2 == 0] = -1
    if graph_padding:
        slots = torch.cat((slots, torch.full((1, 2), -1)))

    monkeypatch.setattr(dsa_v41_cp, "publish_gathered_rows", _publish)
    monkeypatch.setattr(dsa_v41.DeviceOperator, "apply_partial_rotary_inplace", _rotary)
    monkeypatch.setattr(dsa_v41_cp.v41, "scatter_cache_sk", _scatter)
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.indexer.scatter_cache_sk", _scatter)
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.indexer.torch_npu.npu_dynamic_quant", _quantize, raising=False)
    indexer = DeepseekV41Indexer.__new__(DeepseekV41Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.owns_k, indexer.width, indexer.rope_width = True, 4, 2
    indexer.packed_cache_ops = None
    indexer.wk = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    indexer.k_norm = torch.nn.RMSNorm(4, eps=1e-6, dtype=torch.bfloat16)

    # Reference is the original global update, before moving any computation.
    expected_k = torch.full((64, 1, 1, 4), -99, dtype=torch.int8)
    expected_scale = torch.full((64, 1, 1, 1), -99, dtype=torch.float16)
    indexer.k_cache = SimpleNamespace(kv_cache=(expected_k, expected_scale))
    indexer.update_keys(latent, slots[:count], cos, sin)
    expected_kv = torch.full((64, 1, 1, 8), -99, dtype=torch.bfloat16)
    rotated = latent.clone()
    _rotary(rotated.view(-1, 1, 8), cos, sin, start=6, end=8)
    _scatter(expected_kv, slots[:count], rotated)

    packets = []
    for rows in ids:
        local = latent[rows].clone()
        key = indexer.project_keys(local, cos[rows], sin[rows])
        key, scale = indexer.quantize_keys(key)
        _rotary(local.view(-1, 1, 8), cos[rows], sin[rows], start=6, end=8)
        packet = torch.zeros(padded, 8 * 2 + 4 + 2, dtype=torch.uint8)
        packet[: len(rows)] = torch.cat(
            (local.view(torch.uint8), key.view(torch.uint8), scale.view(torch.uint8)), dim=-1
        )
        packets.append(packet)
    gathered = torch.cat(packets)
    global_meta = SimpleNamespace(
        compressor=SimpleNamespace(cache=SimpleNamespace(slot_mapping=slots)),
        indexer=SimpleNamespace(cache=SimpleNamespace(slot_mapping=slots)),
    )
    for rank, rows in enumerate(ids):
        # Strided destination planes must retain untouched rows and features.
        k_backing = torch.full((64, 1, 1, 8), -99, dtype=torch.int8)
        k_cache = k_backing[..., :4]
        scale_cache = torch.full((64, 1, 1, 2), -99, dtype=torch.float16)[..., :1]
        indexer.k_cache = SimpleNamespace(kv_cache=(k_cache, scale_cache))
        kv_cache = torch.full((64, 1, 1, 16), -99, dtype=torch.bfloat16)[..., :8]
        attn = SimpleNamespace(
            indexer=indexer,
            compressor=torch.nn.Identity(),
            packed_cache_ops=None,
            head_dim=8,
            nope_head_dim=6,
            long_kv_cache=SimpleNamespace(kv_cache=kv_cache),
            rotary_emb=SimpleNamespace(layername="layer"),
        )
        swa = dsa_v41_cp.AscendDSAV41PCPMetadata.__new__(dsa_v41_cp.AscendDSAV41PCPMetadata)
        swa.local_num_tokens_after_padding = padded
        swa.hidden_restore_idx = torch.tensor(restore)
        local_meta = SimpleNamespace(
            swa=swa,
            compressor=SimpleNamespace(
                state=SimpleNamespace(
                    c2_source_cos=cos[rows],
                    c2_source_sin=sin[rows],
                )
            ),
        )

        def gather(value, dim, rank=rank):
            assert dim == 0
            torch.testing.assert_close(value, packets[rank], rtol=0, atol=0)
            return gathered

        collective = Mock(side_effect=gather)
        monkeypatch.setattr(
            dsa_v41_cp, "get_pcp_group", lambda collective=collective: SimpleNamespace(all_gather=collective)
        )
        impl = dsa_v41_cp.AscendDSAV41PCPImpl.__new__(dsa_v41_cp.AscendDSAV41PCPImpl)
        impl.role = SimpleNamespace(compress_ratio=ratio)
        impl._quantize_indexer_query = lambda *args: None
        impl._compress_local_c2 = lambda *args, rows=rows: latent[rows].clone()
        calls = []
        handle = indexer.wk.register_forward_pre_hook(lambda module, args, calls=calls: calls.append(args[0].shape[0]))
        query_cos, query_sin = (cos[rows], sin[rows]) if ratio == 1 else (None, None)
        impl._compress_and_write_caches(attn, latent[rows].clone(), query_cos, query_sin, local_meta, global_meta)
        handle.remove()
        assert calls == ([len(rows)] if rows else [])
        assert collective.call_count == 1
        torch.testing.assert_close(k_cache, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(scale_cache, expected_scale, rtol=0, atol=0)
        torch.testing.assert_close(kv_cache, expected_kv, rtol=0, atol=0)
        assert torch.all(k_backing[..., 4:] == -99)


@pytest.mark.parametrize("width", [3, 128])
def test_cache_packet_preserves_bits(monkeypatch, width):
    latent = torch.tensor([[0, 32768, 32640, 65472]], dtype=torch.uint16).view(torch.bfloat16)
    key = torch.arange(width, dtype=torch.int16).to(torch.int8).view(1, -1)
    scale = torch.tensor([[32768]], dtype=torch.uint16).view(torch.float16)
    metadata = SimpleNamespace(local_num_tokens_after_padding=1, hidden_restore_idx=torch.tensor([0]))
    group = Mock(side_effect=lambda value, dim: value)
    monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda: SimpleNamespace(all_gather=group))
    actual = dsa_v41_cp.AscendDSAV41PCPImpl._gather_compressed_cache_rows(latent, key, scale, metadata)
    expected = torch.cat([value.view(torch.uint8) for value in (latent, key, scale)], dim=-1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert group.call_count == 1
