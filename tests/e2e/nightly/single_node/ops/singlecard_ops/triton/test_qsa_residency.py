# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native HiSparse C4 and C8 refill checks on mapped Host memory, including graph replay."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.models.qwen4_exp import hisparse_offload
from vllm_ascend.models.qwen4_exp.hisparse_connector import _check_qsa_refill
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa_lru import qsa_lru_refill
from vllm_ascend.ops.triton.qwen4_exp.qsa_residency import qsa_refill_groups, qsa_refill_pages

pytestmark = pytest.mark.skipif(not is_950(), reason="requires A5 mapped Host access")


@pytest.fixture(params=[(272, 16384), (544, 32768)], ids=["C4", "C8"])
def mx_cache(request):
    width, plane = request.param
    pitch = 128 * width
    host = allocate_mapped_host((65, 128, width), torch.int8)
    registration = host._hisparse_registration
    try:
        payload = host.view(torch.uint8).flatten(1).random_(0, 256)
        storage = torch.randint(256, (65, 2 * pitch), dtype=torch.uint8).npu()
        device = storage[:, pitch:].view(-1, 128, width)
        mapped = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host))
        yield payload, mapped.view(torch.uint8), device, plane
    finally:
        torch.npu.synchronize()
        registration.close()


def _group_bytes(pages, plane):
    key, value, scale = pages[..., : 2 * plane + 1024].split((plane, plane, 1024), dim=-1)
    return torch.cat((key.reshape(-1, plane // 32), value.reshape(-1, plane // 32), scale.reshape(-1, 32)), dim=-1)


def test_qsa_refill_pages_and_groups(mx_cache):
    payload, mapped, device, plane = mx_cache
    src = torch.tensor([[1, 2, -1, len(payload)]], dtype=torch.int32, device="npu")
    dst = src.new_tensor([[1, 3, 4, 5]])
    stats = torch.zeros(4, device="npu", dtype=torch.int64)
    size = 2 * plane + 2048
    # Write one strided page to Host, then restore it into a different slot.
    expected = device[3].cpu().flatten()[:size]
    qsa_refill_pages(mapped, device, src, dst, 1, 4, stats, offload=True)
    torch.npu.synchronize()
    assert torch.equal(payload[2, :size], expected)
    dst[0, 1] = 5
    qsa_refill_pages(mapped, device, src, dst, 1, 4, stats)
    assert torch.equal(device[5].cpu().flatten()[:size], expected)
    assert stats.tolist() == [32, size, size, 2]

    # Two MTP rows share a group and a missing page. Tail tokens select group 63.
    compact = src.new_full((2, 2051), -1)[:, :515]
    compact[:, :3] = src.new_tensor([[32, 32, 64], [32, 33, 64]])
    compact[1, -3:] = src.new_tensor([252, 253, 254])
    scales = torch.arange(256, dtype=torch.uint8)
    stats.zero_()
    dst[0, 1] = 6
    failed = src.new_zeros(1)
    missing = qsa_refill_groups(mapped, device, src, dst, compact, src.new_zeros(2), 1, 3, stats, scales.npu(), failed)
    assert missing.tolist() == [True] and failed.item() == 1
    assert stats.tolist() == [3, 3 * (2 * plane // 32 + 32), 0, 1]
    restored = device[6].cpu().flatten()
    groups = [0, 1, 31]
    assert torch.equal(_group_bytes(restored, plane)[groups], _group_bytes(payload[2], plane)[groups])
    assert torch.equal(restored[2 * plane + 1024 : size], scales.repeat_interleave(2).repeat(2))


@pytest.mark.parametrize("capacity,prefill", [(32, 0), (32, 8), (0, 0)])
def test_required_cold_group_on_replay(mx_cache, monkeypatch, capacity, prefill):
    _, mapped, device, _ = mx_cache
    requests = 1 + bool(prefill)
    rows = 1 + prefill
    host = torch.full((requests, 97), -1, dtype=torch.int32, device="npu")
    host[:, 0] = host.new_tensor([1, 2][:requests])
    blocks = host.new_zeros((requests, 17))
    blocks[:, 0] = host[:, 0]
    blocks[0, 16] = 3
    failed = host.new_zeros(1)
    stats = torch.zeros(6 if capacity else 4, dtype=torch.int64, device="npu")
    queue = host.new_zeros((requests, capacity)) if capacity else None
    views = hisparse_offload.OffloadViews(None, device, device, mapped, 0, stats, queue)
    runtime = NS(host_pool=NS(_qsa_refill_failed=failed), request_state_indices=host.new_tensor([0, 1][:requests]))
    cache = NS(runtime=runtime, block_table=blocks, host_block_table=host, source_block_table=host)
    layer = NS(
        _qsa_cold_range=(0, 96),
        _resident_qsa_limit=97 * 128,
        qsa_kv_format=NS(resident_packing=1),
        attn=NS(v_cache_scale=torch.arange(256, dtype=torch.uint8).npu()),
    )
    meta = NS(
        num_reqs=requests,
        num_decodes=1,
        num_decode_tokens=1,
        num_actual_tokens=rows,
        max_query_len=max(1, prefill),
        req_id_per_token=host.new_tensor([0] + [1] * prefill),
        slot_mapping=host.new_ones(rows),
        query_start_loc=host.new_tensor([0, 1, rows][: requests + 1]),
    )
    indexer = NS(
        seq_lens=host.new_tensor([12289, prefill][:requests]),
        logical_positions=host.new_tensor([12288, *range(prefill)]),
    )
    compact = host.new_full((rows, 515), -1)
    compact[0, -3] = 12288
    if prefill:
        compact[-1, 0] = 0

    def prepare(layer, native, batch, indices, query, output):
        output.extend(
            prepare_qsa_gbsa_inputs(
                indices, batch.positions, batch.seq_lens, batch.token_to_req, batch.table, 1, group_map=batch.group_map
            )
        )

    monkeypatch.setattr(hisparse_offload, "get_offload_views", lambda *_: views)
    monkeypatch.setattr(hisparse_offload, "store_resident_qsa", lambda *_: None)
    monkeypatch.setattr(hisparse_offload, "attend_resident_qsa", prepare)

    def forward():
        meta.offload_batch = None
        output = []
        hisparse_offload.run_offload(layer, cache, meta, indexer, compact, None, None, None, output)
        return output

    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            packed, counts, visible, _, table = forward()
        # Unselected pages and -1 padding are harmless until group 64 needs host[0, 2].
        graph.replay()
        _check_qsa_refill(failed.cpu())
        compact[0, 0] = 64
        graph.replay()
        with pytest.raises(RuntimeError, match="selected cold group"):
            _check_qsa_refill(failed.cpu())
        assert stats[3].item() == 1
        assert not counts[0, 0].item() and not visible[0].item() and not table[0].cpu().any()
        assert (packed[0, 0].cpu() == -1).all()
        if prefill:
            assert counts[0, -1].item() == 1 and visible[-1].item() == prefill
        host[0, 2] = 3
        failed.zero_()
        graph.replay()
        _check_qsa_refill(failed.cpu())
        assert counts[0, 0].item() == 1 and visible[0].item() == 12289
    finally:
        torch.npu.synchronize()
        graph.reset()


def test_qsa_lru_mtp_mapped_replay(mx_cache):
    payload, mapped, device, plane = mx_cache
    capacity, rows = 1280, 4  # MTP3 can demand 2048 distinct groups.
    pages = torch.arange(1, len(payload), dtype=torch.int32, device="npu").unsqueeze(0)
    src = pages.clone()
    payload[1, :plane].fill_(0x5A)
    source = _group_bytes(payload[1:], plane)
    queue = pages.new_zeros((2, capacity))
    stats = torch.zeros(6, dtype=torch.int64, device="npu")
    indices = pages.new_full((rows, 2051), -1)[:, :515]
    ids, starts, states = pages.new_zeros(rows), pages.new_tensor([0, rows]), pages.new_tensor([1])
    active = states.bool()
    scale = torch.arange(256, dtype=torch.uint8).npu()
    failed = pages.new_zeros(1)
    positions = pages.new_full((rows,), pages.size(1) * 128 - 1)
    lengths = positions[:1] + 1

    def forward():
        slots = qsa_lru_refill(
            mapped,
            device,
            src,
            pages,
            indices,
            ids,
            starts,
            states,
            active,
            0,
            pages.size(1),
            queue,
            stats,
            scale,
            failed,
        )
        packed, counts, visible, _, table = prepare_qsa_gbsa_inputs(
            indices, positions, lengths, ids, pages, 1, group_map=(0, slots)
        )
        return slots, packed, counts, visible, table

    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            result, packed, counts, visible, row_table = forward()

        # Seed victim zero with another group's bytes. Never expose it to GBSA
        # on this replay, including when all four MTP rows share the miss.
        device[1].flatten()[:plane].fill_(0xA5)
        indices[:, 0] = 0
        for table, invalid in ((pages, 0), (pages, len(device)), (src, len(payload)), (src, -1)):
            queue.zero_()
            stats.zero_()
            failed.zero_()
            table[0, 0] = invalid
            graph.replay()
            with pytest.raises(RuntimeError, match="selected cold group"):
                _check_qsa_refill(failed.cpu())
            assert stats.tolist() == [0, 0, 0, 1, 0, 0]
            assert result[0, 0].item() > 0
            assert (packed.cpu() == -1).all() and not counts.cpu().any() and not visible.cpu().any()
            assert not row_table.cpu().any()
            assert (device[1].cpu().flatten()[:plane] == 0xA5).all()
            table[0, 0] = 1
        failed.zero_()
        # Keep the first half hot. A temporary overflow must miss again on the last replay.
        half = capacity // 2
        for start, count, misses, overflow in [
            (0, capacity, capacity, 0),
            (0, half, 0, 0),
            (capacity, half, half, 0),
            (0, capacity + half, half, half),
            (half, half, half, 0),
        ]:
            groups = torch.arange(start, start + count)
            selection = torch.full((rows, 512), -1, dtype=torch.int32)
            selection.view(-1)[:count] = groups
            indices[:, :512].copy_(selection)
            stats.zero_()
            graph.replay()
            _check_qsa_refill(failed.cpu())
            assert stats.tolist() == [misses, misses * (2 * plane // 32 + 32), 0, 0, count - misses, overflow]
            slots = -result[0].cpu()[groups] - 1
            assert slots.min() >= 0
            assert packed[0, 0, 0].item() == slots[0]
            target = _group_bytes(device[1:].cpu().flatten(1), plane)
            assert torch.equal(source[groups], target[slots])
    finally:
        torch.npu.synchronize()
        graph.reset()


def test_qsa_lru_remaps_after_logical_sort():
    # Cold groups 32 and 33 map to physical groups 39 and 32. Sorting the
    # physical slots would change the order in which GBSA sees these groups.
    compact = torch.full((1, 515), -1, dtype=torch.int32, device="npu")
    compact[0, :4] = compact.new_tensor([64, 33, 31, 32])
    slots = compact.new_zeros((1, 32))
    slots[0, :2] = slots.new_tensor([-8, -1])
    ids = compact.new_tensor
    indices, counts, *_ = prepare_qsa_gbsa_inputs(
        compact, ids([383]), ids([384]), ids([0]), ids([[1, 2, 3]]), 1, group_map=(32, slots)
    )
    assert counts.item() == 4
    assert indices[0, 0, :4].tolist() == [31, 39, 32, 64]
