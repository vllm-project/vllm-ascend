# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check QSA Host and device addresses without launching NPU kernels."""

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
from vllm.v1.hisparse.runtime import PagedCacheView

from vllm_ascend.hisparse.qsa import QSADeviceManager
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.hisparse_c8 import bind_resident_qsa_c8, prepare_resident_qsa_c8
from vllm_ascend.models.qwen4_exp.hisparse_offload import bind_offload, prepare_offload


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


def _plan(states, completed, sizes, decodes, padding=0, offset=0, cache_groups=False, packing=1):
    # The compressed device table is in scheduler-state order. Its six
    # physical entries cover two head, twelve cold and two tail pages.
    rows = len(states)
    cache = SimpleNamespace(
        forward=SimpleNamespace(request_offset=offset),
        runtime=SimpleNamespace(request_state_indices=_i32([-1] * offset + states)),
        block_table=_i32([[1, 2, 3, 4, 5, 6] + [99] * 10]) + 10 * torch.arange(rows, dtype=torch.int32)[:, None],
        host_block_table=torch.arange(100, 100 + rows * 16, dtype=torch.int32).view(rows, 16),
    )
    if offset:
        cache.host_block_table = torch.cat([torch.zeros((offset, 16), dtype=torch.int32), cache.host_block_table])
    lengths = [done + count for done, count in zip(completed, sizes)]
    ids = [i for i, count in enumerate(sizes) for _ in range(count)]
    positions = [pos for done, length in zip(completed, lengths) for pos in range(done, length)]
    indexer = SimpleNamespace(seq_lens=_i32(lengths), logical_positions=_i32(positions + [0] * padding))
    metadata = SimpleNamespace(
        max_query_len=max(sizes),
        num_reqs=rows,
        num_actual_tokens=len(ids) + padding,
        num_decodes=decodes,
        num_decode_tokens=sum(sizes[:decodes]) + (padding if decodes == rows else 0),
        req_id_per_token=_i32(ids + [0] * padding),
        query_start_loc=_i32([0] + sizes).cumsum(0, dtype=torch.int32),
        slot_mapping=_i32([1] * len(ids) + [-1] * padding),
    )
    return prepare_offload(
        cache, metadata, indexer, start=2, end=14, limit=16 * 128, cache_groups=cache_groups, packing=packing
    )


@pytest.mark.parametrize("offset", [0, 2])
def test_chunked_prefill_and_mtp_cross_cold_boundaries(offset):
    # Decode spans two scratch blocks. The prefills cross the cold-to-tail
    # and head-to-cold boundaries, respectively, in a permuted batch.
    plan = _plan([2, 0, 1], [8 * 128 - 1, 14 * 128 - 2, 2 * 128 - 1], [3, 5, 4], decodes=1, offset=offset)
    assert plan.states.tolist() == [2, 0, 1]
    assert plan.decode_ids.tolist() == [0, 0, 0]
    assert plan.partial.tolist() == [[107]]
    assert plan.write_host.tolist() == [[107, 108], [129, -1], [134, -1]]
    assert plan.write_device[0].tolist() == [23 * 6 + 5, 24 * 6]
    assert plan.restore[0, 2:14].tolist() == list(range(118, 130))
    assert plan.restore[1, 2:14].tolist() == [-1] * 12
    for lane, batch in enumerate(plan.batches):
        # Only the head and tail select a layer-specific lane. The six
        # subpages of a cold block are reused by subsequent layer pairs.
        assert batch.table[1].tolist() == [6 + lane, 12 + lane, *range(18, 30), 30 + lane, 0]
        assert batch.table[2, 3:].count_nonzero() == 0
        assert batch.slots[:3].tolist() == [144 * 128 - 1, 144 * 128, 144 * 128 + 1]
        assert batch.slots[3:8].tolist() == [
            29 * 128 + 126,
            29 * 128 + 127,
            *range((30 + lane) * 128, (30 + lane) * 128 + 3),
        ]
        assert batch.slots[8:].tolist() == [(72 + lane) * 128 + 127, 78 * 128, 78 * 128 + 1, 78 * 128 + 2]


def test_native_worker_skips_only_the_mirror_snapshot(monkeypatch):
    staged = []
    monkeypatch.setattr(HiSparseConnectorWorker, "_stage_row_mirror_mapping", lambda self, n: staged.append(n))
    worker = object.__new__(AscendHiSparseConnectorWorker)
    worker._stage_row_mirror_mapping(168)
    worker.native_qsa = True
    worker._stage_row_mirror_mapping(144)
    assert staged == [168]


def test_decode_graph_padding_never_reads_or_writes_live_pages():
    # A padded state can retain old table entries. Extra token padding can
    # also point at request zero while its slot mapping is invalid.
    plan = _plan([1, 0, -1, 4], [0, 16 * 128 - 3, 300, 300], [3] * 4, decodes=4, padding=3)
    assert plan.decode_ids.tolist() == [0] * 3 + [1] * 3 + [-1] * 9
    assert plan.host[2:].eq(-1).all()
    assert plan.write_host.shape == (4, 2) and plan.write_host.eq(-1).all()
    assert plan.partial.eq(-1).all() and plan.restore.numel() == 0
    for lane, batch in enumerate(plan.batches):
        assert batch.seq_lens.tolist() == [3, 16 * 128, 0, 0]
        assert batch.table[2:].count_nonzero() == 0
        assert batch.slots[:3].tolist() == list(range((66 + lane) * 128, (66 + lane) * 128 + 3))
        assert batch.slots[3:6].tolist() == list(range((37 + lane) * 128 - 3, (37 + lane) * 128))
        assert batch.slots[6:].eq(-1).all()


def test_layer_pairs_alias_scratch_without_overlapping_resident_planes(monkeypatch):
    # A5 HMA geometry. The Host view starts at a nonzero layer offset.
    stride, pitch, page = 887808, 147968, 128 * 544
    slab = torch.full((3, stride), 255, dtype=torch.uint8)
    host = torch.zeros((12, 3 * 128, 272), dtype=torch.bfloat16)
    pool = SimpleNamespace()
    mapping = SimpleNamespace(address_of=lambda t: t.data_ptr())

    def mapped_view(cpu, address):
        assert cpu.is_contiguous() and cpu.dtype == torch.int8 and cpu.data_ptr() == address
        return cpu

    monkeypatch.setattr(torch.ops._C_ascend, "hisparse_mapped_host_view", mapped_view, raising=False)
    views = []
    for index in range(12):
        layer = SimpleNamespace(
            qsa_kv_format=QSAKVCacheFormat.MXFP8_C8, num_kv_heads=1, head_dim=256, _resident_qsa_limit=2048
        )
        cache = SimpleNamespace(
            view=PagedCacheView.bind(
                slab.flatten(),
                dtype=torch.bfloat16,
                row_width=272,
                byte_offset=index * page,
                block_stride=stride,
                num_blocks=3,
                block_size=128,
            ),
            block_table=torch.zeros((1, 16), dtype=torch.int32),
            runtime=SimpleNamespace(
                host_cache=host[index], cache_ops=SimpleNamespace(host_mapping=mapping), host_pool=pool
            ),
        )
        view = bind_offload(layer, cache)
        views.append(view)
        assert view.host[2].data_ptr() == host[index].data_ptr() + 2 * page
        assert view.stats is views[0].stats
        assert view.lane == index // 2
        assert view.device.stride() == (pitch, 544, 1)
        assert view.device.data_ptr() == views[index % 2].device.data_ptr()
        # Block one is permanent. Every layer must own four disjoint planes.
        address = slab[1].data_ptr() + index // 2 * pitch + index % 2 * page
        for plane, offset in zip(
            (view.native.key, view.native.value, view.native.key_scale, view.native.value_scale),
            (0, 32768, 65536, 66560),
        ):
            target = plane[6 + view.lane].view(torch.uint8)
            assert target.data_ptr() == address + offset
            target.fill_(index)
    # Scratch block two is shared across layers with the same parity.
    views[10].device[12:18].fill_(42)
    assert views[0].device[12:18].eq(42).all()
    assert views[11].device[12:18].eq(255).all()
    pairs = slab[1].view(6, pitch)
    for index in range(12):
        start = index % 2 * page
        assert pairs[index // 2, start : start + 67584].eq(index).all()
    assert pairs[:, 2 * page :].eq(255).all() and slab[0].eq(255).all()


def test_decode_can_read_disjoint_persistent_lanes_only_after_cold_kv_is_final():
    plan = _plan([1, 0, -1], [14 * 128, 14 * 128 - 1, 0], [3, 3, 0], decodes=3, padding=3, cache_groups=True)
    assert plan.persistent.tolist() == [True, False, False]
    for lane, table in enumerate(plan.read_tables):
        assert table[0, 2:4].tolist() == [13 * 6 + lane, 14 * 6 + lane]
        assert torch.equal(table[0, :2], plan.batches[lane].table[0, :2])
        assert torch.equal(table[0, 14:], plan.batches[lane].table[0, 14:])
        assert torch.equal(table[1], plan.batches[lane].table[1])
        assert not table[2].any()
    assert plan.batches[0].table[0, 2:4].tolist() == [13 * 6, 13 * 6 + 1]


@pytest.mark.parametrize("sizes,decodes", [([3, 4], 1), ([4, 4], 2), ([3, 3], 0)])
def test_shared_scratch_fallback_for_mixed_prefill_or_large_speculation(sizes, decodes):
    plan = _plan([0, 1], [14 * 128, 14 * 128], sizes, decodes, cache_groups=True)
    assert plan.persistent is None and plan.read_tables is None


def test_c4_two_banks_are_disjoint_and_follow_request_order():
    pitch = 887808
    slab = torch.full((4, pitch), 255, dtype=torch.uint8)
    table = _i32([[2, 1, 0, 0], [3, 0, 0, 0]])
    layer = SimpleNamespace(qsa_kv_format=QSAKVCacheFormat.MXFP4_C4, head_dim=256, num_kv_heads=1)
    for i in range(12):
        storage = slab.as_strided((4, 128, 272), (pitch, 272, 1), storage_offset=i * 34816)
        native = bind_resident_qsa_c8(layer, storage, table, 512)
        for bank in range(2):
            for plane in (native.key, native.value, native.key_scale, native.value_scale):
                plane[4 + bank].view(torch.uint8).fill_(i + bank * 12)
    for bank in range(2):
        start = bank * (pitch // 2)
        for i in range(12):
            off = start + i * 34816
            assert slab[2, off : off + 34816].eq(i + 12 * bank).all()
        assert slab[2, start + 12 * 34816 : start + pitch // 2].eq(255).all()
    assert slab[:2].eq(255).all() and slab[3].eq(255).all()
    meta = SimpleNamespace(
        num_reqs=2, num_actual_tokens=5, req_id_per_token=_i32([0, 1, 1, 1, 0]), slot_mapping=_i32([0, 0, 0, 0, -1])
    )
    idx = SimpleNamespace(logical_positions=_i32([127, 254, 255, 256, 0]), seq_lens=_i32([128, 257]))
    batch = prepare_resident_qsa_c8(native, meta, idx, _i32([1, 0]), _i32([-1] * 5))
    assert batch.table.tolist() == [[6, 7, 0, 0], [4, 5, 2, 3]]
    assert batch.slots.tolist() == [6 * 128 + 127, 5 * 128 + 126, 5 * 128 + 127, 2 * 128, -1]


def test_c4_packed_cold_window_with_reordered_requests():
    policy = QSADeviceManager.Params(cold_start=2, cold_end=14, resident_packing=2)
    assert [policy.physical_pages(i * 128) for i in range(17)] == [0, 1, 1] + [2] * 6 + [3] * 6 + [4] * 2
    plan = _plan([1, 0], [15 * 128, 14 * 128], [3, 1], 2, cache_groups=True, packing=2)
    assert len(plan.batches) == 3
    for lane, batch in enumerate(plan.batches):
        assert batch.table[0, :2].tolist() == [11 * 6 + lane, 11 * 6 + lane + 3]
        assert batch.table[0, 2:14].tolist() == list(range(12 * 6, 14 * 6))
        assert batch.table[0, 14:].tolist() == [14 * 6 + lane, 14 * 6 + lane + 3]
        assert plan.read_tables[lane, 0, 2:4].tolist() == [12 * 6 + lane, 13 * 6 + lane]
        assert batch.slots[-1].item() == (4 * 6 + lane) * 128
