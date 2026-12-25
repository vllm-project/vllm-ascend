# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Native MX page layout and request remapping."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.hisparse_offload import prepare_offload
from vllm_ascend.models.qwen4_exp.hisparse_resident import bind_resident_qsa, prepare_resident_qsa


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


def test_c4_two_banks_are_disjoint_and_follow_request_order():
    pitch, page = 887808, 128 * 272
    slab = torch.full((4, pitch), 255, dtype=torch.uint8)
    table = _i32([[2, 1, 0, 0], [3, 0, 0, 0]])
    layer = SimpleNamespace(qsa_kv_format=QSAKVCacheFormat.MXFP4_C4, head_dim=256, num_kv_heads=1)
    for i in range(12):
        storage = slab.as_strided((4, 128, 272), (pitch, 272, 1), storage_offset=i * page)
        native = bind_resident_qsa(layer, storage, table, 512)
        for bank in range(2):
            for plane in (native.key, native.value, native.key_scale, native.value_scale):
                plane[4 + bank].view(torch.uint8).fill_(i + bank * 12)
    banks = slab[2].view(2, -1)
    contents = banks[:, : 12 * page].reshape(24, page)
    assert contents.eq(torch.arange(24)[:, None]).all()
    assert banks[:, 12 * page :].eq(255).all() and slab[[0, 1, 3]].eq(255).all()
    meta = SimpleNamespace(
        num_reqs=2, num_actual_tokens=5, req_id_per_token=_i32([0, 1, 1, 1, 0]), slot_mapping=_i32([0, 0, 0, 0, -1])
    )
    idx = SimpleNamespace(logical_positions=_i32([127, 254, 255, 256, 0]), seq_lens=_i32([128, 257]))
    batch = prepare_resident_qsa(native, meta, idx, _i32([1, 0]), _i32([-1] * 5))
    assert batch.table.tolist() == [[6, 7, 0, 0], [4, 5, 2, 3]]
    assert batch.slots.tolist() == [6 * 128 + 127, 5 * 128 + 126, 5 * 128 + 127, 2 * 128, -1]


@pytest.mark.parametrize("rows,packing,decodes", [(3, 1, 1), (4, 2, 4)])
def test_mtp_and_prefill_cross_cold_boundaries(rows, packing, decodes):
    # Requests cross the scratch block boundary and the cold tail, then a
    # resident decode and an invalid row exercise the persistent read table.
    starts = _i32([8, 14, 15, 2]) * 128 - 1
    cache = SimpleNamespace(
        runtime=SimpleNamespace(request_state_indices=_i32([2, 0, 1, -1])),
        block_table=torch.arange(1, 7, dtype=torch.int32)[None, :] + 10 * torch.arange(4, dtype=torch.int32)[:, None],
        host_block_table=torch.arange(100, 164, dtype=torch.int32).view(4, 16),
    )
    positions = (starts[:, None] + torch.arange(rows, dtype=torch.int32)).flatten()
    indexer = SimpleNamespace(seq_lens=starts + rows, logical_positions=positions)
    metadata = SimpleNamespace(
        max_query_len=rows,
        num_reqs=4,
        num_actual_tokens=4 * rows,
        num_decodes=decodes,
        num_decode_tokens=decodes * rows,
        req_id_per_token=torch.arange(4, dtype=torch.int32).repeat_interleave(rows),
        query_start_loc=torch.arange(5, dtype=torch.int32) * rows,
        slot_mapping=torch.ones_like(positions),
    )
    plan = prepare_offload(cache, metadata, indexer, 2, 14, 16 * 128, cache_groups=True, packing=packing)
    assert plan.write_host.tolist() == [[107, 108], [129, -1], [-1, -1], [-1, -1]]
    assert plan.partial[0].item() == 107
    first_cold = 21 + 2 // packing
    assert plan.write_device[0].tolist() == [first_cold * 6 + 5, (first_cold + 1) * 6]
    if decodes == 1:
        assert plan.restore[0, 2:14].tolist() == list(range(118, 130))
    else:
        assert plan.persistent.tolist() == [False, False, True, False]
    for lane, batch in enumerate(plan.batches):
        table = batch.table if decodes == 1 else plan.read_tables[lane]
        assert batch.slots[-rows:].eq(-1).all() and not table[-1].any()
        # Last verification token in a cold page and first token of the next one.
        assert batch.slots[:2].tolist() == [table[0, 7].item() * 128 + 127, table[0, 8].item() * 128]
