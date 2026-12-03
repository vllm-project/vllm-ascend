# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as ns

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as skv_ct
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import sparse_column_layout as scl
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import SharedBlockData

HI_GVA, FakeEvent, load_host_sim = skv_ct.HI_GVA, skv_ct.FakeEvent, skv_ct.load_host_sim
make_shared, raises = skv_ct.make_shared, skv_ct.raises
__all__ = [
    "HI_GVA",
    "FakeEvent",
    "idx_entry",
    "load_host_sim",
    "make_idx_descriptor",
    "make_shared",
    "make_task",
    "make_worker_stub",
    "raises",
    "register_sim_region",
]


def register_sim_region(ops, lib, ptr: int, size: int) -> None:
    cb, u64, t = (
        skv_ct.MAPPER_CB(lambda g, _mt, ov: (ov.__setitem__(0, g), 0)[1]),
        skv_ct.torch.uint64,
        skv_ct.torch.tensor,
    )
    skv_ct.with_mapper(
        lib, cb, lambda: ops.selected_kv_export_bases(t([ptr], dtype=u64), t([size], dtype=u64), int(size), False)
    )


def make_task(lid: int, sh: SharedBlockData, rids: list[str], *, group_id: int = 0, use_km: bool = False):
    d = dict(
        layer_id=lid, layer_name=f"model.layers.{lid}.self_attn.indexer.k_cache", req_ids=rids, shared_block_data=sh
    )
    return ns(**d, group_id=group_id, layer_idx_in_group=lid, use_key_major_ranges=use_km, block_ranges=[])


def make_idx_descriptor(*args, **kwargs) -> scl.SparseColumnDescriptor:
    return skv_ct.make_sparse_entry(*args, role=scl.SparseColumnRole.SPARSE_INDEXER, **kwargs)


def idx_entry(lid: int, pr: int, sc: int, cs, offs, rbs, dstr, cols=(0, 1), tpr: int = 1) -> scl.SparseColumnDescriptor:
    ln = f"model.layers.{lid}.self_attn.indexer.k_cache"
    return make_idx_descriptor(ln, lid, 0, lid, pr, pr * sc, cs, offs, rbs, dstr, cols, tokens_per_row=tpr)


def make_worker_stub(num_blocks: int, layers: int, load_shared, *, prefetch_layer_map=None, **kw):
    w = skv_ct.make_worker_stub(num_blocks, layers, load_shared, task_fn=make_task, **kw)
    if prefetch_layer_map:
        w.prefetch_layer_map = prefetch_layer_map
    return w
