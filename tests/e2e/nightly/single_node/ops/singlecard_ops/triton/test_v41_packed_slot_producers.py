# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.ops.triton.packed_cache_slot_mapping import build_packed_cache_slot_mapping
from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.packed_slots import PackedSlotPlan


def make_builders(layouts, capacity):
    groups = []
    builders = []
    for page, ratio in layouts:
        builder = object.__new__(AscendDSAV41MetadataBuilder)
        builder._cache_kind = "swa" if ratio == 1 else "long_kv"
        builder.kv_cache_spec = SimpleNamespace(num_states=page, tokens_per_state=ratio)
        builder._uses_a5_packed_cache = True
        builder._slot_mapping_2d = torch.full((capacity, 2), -1, dtype=torch.int32, device="npu")
        builder._flat_slot_mapping = torch.full((capacity,), -1, dtype=torch.int64, device="npu")
        builder._device_backend = SimpleNamespace(build_packed_cache_slot_mapping=build_packed_cache_slot_mapping)
        groups.append([SimpleNamespace(get_metadata_builder=lambda index, b=builder: b)])
        builders.append(builder)
    return groups, builders


def target_case(req_count=8, rows_per_req=4, capacity=512, groups=13):
    device = "npu"
    raw = torch.full((groups, capacity), -1, dtype=torch.int32, device=device)
    blocks = object.__new__(AscendBlockTables)
    blocks.num_kv_cache_groups = groups
    blocks.slot_mappings = raw
    host_tables = [
        torch.arange(req_count * 8, dtype=torch.int32).reshape(req_count, 8) + 37 * i + 1 for i in range(groups)
    ]
    block_tables = [t.to(device) for t in host_tables]
    blocks.block_table_ptrs = torch.tensor([t.data_ptr() for t in block_tables], dtype=torch.uint64, device=device)
    blocks.block_table_strides = torch.full((groups,), 8, dtype=torch.int64, device=device)
    blocks.block_sizes_tensor = torch.full((groups,), 128, dtype=torch.int32, device=device)
    blocks.cp_rank, blocks.cp_size, blocks.cp_interleave = 0, 1, 1
    blocks.slot_mapping_enabled = torch.ones(groups, dtype=torch.bool, device=device)
    blocks.dcp_sharded = blocks.slot_mapping_enabled
    blocks._triton_block_size, blocks._block_table_window_size = 1024, 16
    layouts = [(128 if i % 3 else 64, 1 if i % 3 else 2) for i in range(groups)]
    attn, builders = make_builders(layouts, capacity)
    plan = PackedSlotPlan.bind(attn, raw)
    blocks.packed_slots = plan
    idx = torch.arange(req_count, dtype=torch.int32, device=device)
    loc_cpu = torch.arange(req_count + 1, dtype=torch.int32) * rows_per_req
    loc = loc_cpu.to(device)
    positions = (torch.arange(capacity, dtype=torch.int64, device=device) % rows_per_req + 126).contiguous()
    return SimpleNamespace(**locals())


def addresses(flat, page):
    pages = torch.where(flat >= 0, flat // page, -1)
    rows = torch.where(flat >= 0, flat % page, -1)
    return torch.stack((pages, rows), dim=-1).int()


def check(case, num_rows, skip=False):
    host_idx = case.idx.cpu().tolist()
    positions = case.positions[:num_rows].cpu()
    loc = case.loc.cpu().tolist()
    for gid, ((page, ratio), b) in enumerate(zip(case.layouts, case.builders)):
        b.common_v41_metadata = {}
        common = SimpleNamespace(
            slot_mapping=case.raw[gid, :num_rows], query_start_loc=case.loc, query_start_loc_cpu=case.loc_cpu
        )
        meta = SimpleNamespace(
            cache_kind=b._cache_kind,
            is_compressor_state=False,
            storage_block_size=page,
            compress_ratio=ratio,
            positions=case.positions,
            num_input_tokens=num_rows,
            num_actual_reqs=case.req_count,
            num_actual_tokens=loc[-1],
        )
        b._build_cache_slots(common, meta, skip_ring_state_update=skip)
        assert b.common_v41_metadata[f"slot:coordinates:c{ratio}:b{page}"] is meta.slot_mapping
        assert b.common_v41_metadata[f"slot:flat:c{ratio}:b{page}"] is meta.flat_slot_mapping
        # This checks the existing metadata consumer and its graph-visible addresses.
        assert meta.slot_mapping.data_ptr() == b._slot_mapping_2d[:num_rows].data_ptr()
        assert meta.flat_slot_mapping.data_ptr() == b._flat_slot_mapping[:num_rows].data_ptr()
        raw_ref = torch.full((num_rows,), -1, dtype=torch.int64)
        for j, req in enumerate(host_idx):
            if req < 0 or not bool(case.blocks.slot_mapping_enabled[gid].cpu()):
                continue
            lo, hi = loc[j : j + 2]
            ps = positions[lo:hi]
            raw_ref[lo:hi] = case.host_tables[gid][req, ps // 128].long() * 128 + ps % 128
        torch.testing.assert_close(case.raw[gid, :num_rows].cpu().long(), raw_ref)
        ref = (
            raw_ref
            if ratio == 1
            else torch.where((raw_ref >= 0) & (raw_ref % 2 == 1) & (positions % 2 == 1) & (not skip), raw_ref // 2, -1)
        )
        torch.testing.assert_close(meta.flat_slot_mapping.cpu(), ref)
        torch.testing.assert_close(meta.slot_mapping.cpu(), addresses(ref, page))


def test_groups_replay_and_metadata_fallback():
    c = target_case()
    visible = 48
    calls = lambda: c.blocks.compute_slot_mappings(c.idx, c.loc, c.positions, visible)
    calls()
    check(c, visible)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        calls()
    for start, rejected, dummy in [(127, 1, 1), (255, 2, 0), (126, 3, 4)]:
        c.idx.copy_(torch.arange(c.req_count, dtype=torch.int32, device="npu"))
        c.idx[dummy] = -1
        c.loc_cpu = torch.arange(c.req_count + 1, dtype=torch.int32) * (4 - rejected)
        c.loc.copy_(c.loc_cpu)
        c.positions.copy_(torch.arange(c.capacity, device="npu") % (4 - rejected) + start)
        g.replay()
        torch.npu.synchronize()
        check(c, visible)
    c.blocks.slot_mapping_enabled[1] = False
    g.replay()
    torch.npu.synchronize()
    check(c, visible)
    check(c, visible, skip=True)
    c.blocks.get_dummy_slot_mappings(visible)
    assert all(p.batch.num_rows == 0 for p in c.plan.groups)


@pytest.mark.parametrize("rows", [0, 1, 256])
def test_padded_prefix_only(rows):
    c = target_case(req_count=1, rows_per_req=1, capacity=320, groups=2)
    if rows == 0:
        c.loc.zero_()
        c.loc_cpu.zero_()
    c.blocks.compute_slot_mappings(c.idx, c.loc, c.positions, rows)
    check(c, rows)


@pytest.mark.parametrize("native_long", [False, True])
def test_c1_c2_share_manager_pages_and_publish_distinct_packed_slots(native_long):
    case = target_case(req_count=64, rows_per_req=4, capacity=256, groups=2)
    layouts = [(64, 2), (64, 2), (128, 1), (128, 1), (16, 8)]
    attn, builders = make_builders(layouts, case.capacity)
    for b, kind in zip(builders, ("long_kv", "index_k", "long_kv", "index_k", "index_k_folded")):
        b._cache_kind = kind
        b._producer_slots = None
        if kind == "long_kv" and native_long:
            b._flat_slot_mapping = b._flat_slot_mapping.int()
    # The manager can enumerate an index builder before its long writer.
    mixed = [[attn[i][0] for i in (1, 0, 3, 2, 4)], []]
    case.blocks.packed_slots = PackedSlotPlan.bind(mixed, case.raw)
    assert builders[0]._producer_slots is builders[1]._producer_slots
    assert builders[2]._producer_slots is builders[3]._producer_slots
    assert builders[0]._producer_slots is not builders[2]._producer_slots
    assert builders[4]._producer_slots is None

    def deny_fallback(*args, **kwargs):
        pytest.fail("A regular decode step should have published the mixed target layouts")

    for builder in builders[:-1]:
        builder._device_backend = SimpleNamespace(build_packed_cache_slot_mapping=deny_fallback)

    def produce():
        case.blocks.compute_slot_mappings(case.idx, case.loc, case.positions, case.capacity)

    produce()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        produce()
    for counts, enabled in (([4] * 64, True), ([1, 3, 2, 4] * 16, True), ([2] * 64, False)):
        case.loc_cpu = torch.tensor([0, *counts], dtype=torch.int32).cumsum(0, dtype=torch.int32)
        case.loc.copy_(case.loc_cpu)
        case.idx[11] = -1
        case.blocks.slot_mapping_enabled[0] = enabled
        graph.replay()
        torch.npu.synchronize()
        positions = case.positions.cpu()
        raw = torch.full((case.capacity,), -1, dtype=torch.int64)
        for req, (lo, hi) in enumerate(zip(case.loc_cpu[:-1], case.loc_cpu[1:])):
            if req != 11 and enabled:
                token_pos = positions[lo:hi]
                raw[lo:hi] = case.host_tables[0][req, token_pos // 128] * 128 + token_pos % 128
        torch.testing.assert_close(case.raw[0].cpu().long(), raw)
        shared = {}
        for builder, (page, ratio) in zip(builders[:-1], layouts):
            builder.common_v41_metadata = shared
            common = SimpleNamespace(
                slot_mapping=case.raw[0], query_start_loc=case.loc, query_start_loc_cpu=case.loc_cpu
            )
            req = SimpleNamespace(
                cache_kind=builder._cache_kind,
                is_compressor_state=False,
                storage_block_size=page,
                compress_ratio=ratio,
                positions=case.positions,
                num_input_tokens=case.capacity,
                num_actual_reqs=case.req_count,
                num_actual_tokens=int(case.loc_cpu[-1]),
            )
            builder._build_cache_slots(common, req)
            flat = raw if ratio == 1 else torch.where((raw >= 0) & (raw % 2 == 1) & (positions % 2 == 1), raw // 2, -1)
            dtype = torch.int32 if native_long else torch.int64
            torch.testing.assert_close(req.flat_slot_mapping.cpu(), flat.to(dtype))
            torch.testing.assert_close(req.slot_mapping.cpu(), addresses(flat, page))
            assert req.slot_mapping.data_ptr() == builder._producer_slots.coordinates.data_ptr()
            if native_long:
                assert req.flat_slot_mapping.to(torch.int32).contiguous().data_ptr() == req.flat_slot_mapping.data_ptr()


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("width, expected", [(288, torch.int32), (320, torch.int64)])
def test_long_writer_slot_width_matches_physical_spec(ratio, width, expected):
    spec = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=width,
        dtype=torch.uint8,
        tokens_per_state=ratio,
        model_version="deepseek_v41",
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        cache_config=SimpleNamespace(block_size=128),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(head_dim=512, qk_rope_head_dim=64)),
        speculative_config=None,
    )
    builder = AscendDSAV41MetadataBuilder(spec, [], config, torch.device("cpu"))
    assert builder._flat_slot_mapping.dtype == expected


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_unbound_native_long_slots_after_index_metadata(device, ratio):
    # An alternate carrier (e.g. restored/gathered slots) can miss the producer.
    # Keep the typed private buffers correct even if the index publishes first.
    page = 128 // ratio
    slots = torch.tensor([126, 127, 128, 129, 511, -1, -1, -1], device=device, dtype=torch.int64)
    positions = torch.tensor([126, 127, 128, 129, 254, 255, 256, 257], device=device)
    loc = torch.tensor([0, 6], dtype=torch.int32)
    common = SimpleNamespace(slot_mapping=slots, query_start_loc=loc.to(device), query_start_loc_cpu=loc)
    shared = {}
    for kind, dtype in (("index_k", torch.int64), ("long_kv", torch.int32)):
        builder = object.__new__(AscendDSAV41MetadataBuilder)
        builder._uses_a5_packed_cache = device == "npu"
        builder._device_backend = SimpleNamespace(build_packed_cache_slot_mapping=build_packed_cache_slot_mapping)
        builder._slot_mapping_2d = torch.empty((slots.numel(), 2), dtype=torch.int32, device=device)
        builder._flat_slot_mapping = torch.empty_like(slots, dtype=dtype)
        builder.common_v41_metadata = shared
        req = SimpleNamespace(
            cache_kind=kind,
            is_compressor_state=False,
            storage_block_size=page,
            compress_ratio=ratio,
            positions=positions,
            num_input_tokens=slots.numel(),
            num_actual_reqs=1,
            num_actual_tokens=6,
        )
        builder._build_cache_slots(common, req)
        expected = slots.cpu() if ratio == 1 else torch.tensor([-1, 63, -1, 64, -1, -1, -1, -1])
        torch.testing.assert_close(req.flat_slot_mapping.cpu(), expected.to(dtype))
        torch.testing.assert_close(req.slot_mapping.cpu(), addresses(expected, page))
