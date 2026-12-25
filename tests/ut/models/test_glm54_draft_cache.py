# SPDX-License-Identifier: Apache-2.0
"""GLM Loop hybrid cache placement and MRV2 binding invariants."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.models.glm54_spec_decode import (
    SharedDraftKV,
    check_draft_bindings,
    place_draft_slots,
    split_draft_groups,
)


def mla(rank=512, dtype=torch.bfloat16):
    return NS(
        block_size=128,
        num_kv_heads=1,
        dtype=dtype,
        head_size=rank + 64,
        kv_lora_rank=rank,
        qk_rope_head_dim=64,
        page_size_bytes=128 * (rank + 64) * dtype.itemsize,
    )


def dense(heads=3):
    size = 128 * heads * 64 * 4
    return NS(
        block_size=128,
        num_kv_heads=heads,
        dtype=torch.bfloat16,
        head_size=64,
        head_size_v=64,
        page_size_bytes=size,
        real_page_size_bytes=size,
        dcp_sharded=False,
    )


def plan(targets, drafts, groups):
    layouts = {**targets, **drafts}
    slots = {("mla", spec.page_size_bytes, name, 0): [name] for name, spec in targets.items()}
    place_draft_slots(slots, layouts, groups, lambda spec: hasattr(spec, "head_size_v"))
    return slots


def test_five_layers_share_distinct_latents_in_one_group():
    targets = {f"t{i}": mla() for i in range(5)}
    drafts = {f"d{i}": dense() for i in range(5)}
    configs = {n: NS(spec=s, manager_config=("swa", 2048)) for n, s in drafts.items()}
    groups = split_draft_groups(list(drafts), configs)
    assert groups == [list(drafts)]
    slots = plan(targets, drafts, groups)
    assert list(slots.values()) == [[f"t{i}", f"d{i}"] for i in range(5)]
    assert sum(key[1] for key in slots) == sum(t.page_size_bytes for t in targets.values())


@pytest.mark.parametrize("target", [mla(dtype=torch.int8), mla(256), mla(dtype=torch.float16)])
def test_dense_private_fallback(target):
    slots = plan({"t": target}, {"d": dense()}, [["d"]])
    assert list(slots.values()) == [["t"], ["d"]]
    assert sum(key[1] for key in slots) == target.page_size_bytes + dense().page_size_bytes


def test_disjoint_groups_reuse_only_matching_slots():
    drafts = {"a": dense(), "b": dense(), "c": mla(), "d": mla(256)}
    slots = plan({"t": mla()}, drafts, [["a", "b"], ["c", "d"]])
    assert list(slots.values()) == [["t", "a", "c"], ["b"], ["d"]]


def test_window_inherits_split_and_packed_pages_are_excluded():
    t = mla()
    w = mla()
    del w.kv_lora_rank, w.qk_rope_head_dim
    for packed in (False, True):
        w.uses_packed_sfa_main_cache = packed
        slots = {("mla", t.page_size_bytes, 0, 0): ["t", "w"]}
        place_draft_slots(slots, {"t": t, "w": w, "d": dense()}, [["d"]], lambda s: True)
        assert len(slots) == 1 + int(packed)


def test_invalid_dense_geometry_and_storage():
    draft = dense()
    draft.head_size_v = 32
    with pytest.raises(ValueError, match="equal"):
        plan({"t": mla()}, {"d": draft}, [["d"]])
    for raw in (
        torch.empty(128, dtype=torch.int8),
        torch.empty(128),
        torch.empty(2 * 128 * 1024 + 1, dtype=torch.int8),
    ):
        with pytest.raises(ValueError, match="GLM-5.4"):
            SharedDraftKV(raw, 2, dense())


@pytest.mark.parametrize("kernel_block", [64, 128])
def test_shared_draft_write_stays_inside_owned_block(kernel_block):
    from vllm_ascend.worker.v2.attn_utils import _reshape_combined_attention_kv_cache

    stride = 128 * 512 * 2
    raw = torch.full((4 * stride + 64,), 1, dtype=torch.int8)
    backing = SharedDraftKV(raw[32:-32], 4, dense())
    subblocks = 128 // kernel_block
    k, v = _reshape_combined_attention_kv_cache(
        backing.raw, (2, 4 * subblocks, kernel_block, 3, 64), torch.bfloat16, backing.stride, subblocks
    )
    assert k.stride(0) * k.element_size() * subblocks == stride
    owned = slice(subblocks, 2 * subblocks)
    k[owned].fill_(3)
    v[owned].fill_(5)
    assert (k[owned] == 3).all() and (v[owned] == 5).all()
    assert (raw[: 32 + stride] == 1).all() and (raw[32 + 2 * stride :] == 1).all()
    for i in range(subblocks):
        start = 32 + stride + i * stride // subblocks
        assert (raw[start + dense().page_size_bytes // subblocks : start + stride // subblocks] == 1).all()


def test_dspark_final_group_ownership():
    config = NS(cache_config=NS(cache_dtype="int8"))
    runner = NS(
        model=NS(get_draft_kv_cache_layer_names=lambda: ["a", "b"]),
        vllm_config=config,
        draft_kv_cache_group_ids=[2, 4],
        _layer_group_idx=[1, 0],
        _context_slot_mappings=torch.zeros(2, 8),
    )
    a, b = dense(), dense()
    layouts = {2: {"b": b}, 4: {"a": a}}
    assert check_draft_bindings(runner, layouts)[1] == [a, b]
    runner.block_tables = NS(block_sizes=[128, 128, 128, 128, 64])
    with pytest.raises(ValueError, match="block table size"):
        check_draft_bindings(runner, layouts)
    runner.block_tables.block_sizes[4] = 128
    for indices in (None, [-1, 0], [0, 1], [1, 1], [1, 2]):
        runner._layer_group_idx = indices
        with pytest.raises(ValueError):
            check_draft_bindings(runner, layouts)
    runner.draft_kv_cache_group_ids = [2]
    runner._layer_group_idx = None
    with pytest.raises(ValueError, match="slot mappings"):
        check_draft_bindings(runner, {2: {"a": a, "b": b}})
    runner._context_slot_mappings = torch.zeros(1, 8)
    check_draft_bindings(runner, {2: {"a": a, "b": b}})
    b.dtype = torch.int8
    with pytest.raises(ValueError, match="BF16"):
        check_draft_bindings(runner, {2: {"a": a, "b": b}})
