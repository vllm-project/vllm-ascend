# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for StateTier Triton kernel interface and worker context."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import pytest
import torch
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core import single_type_kv_cache_manager as stm

from vllm_ascend.ops.triton.mamba import statetier as st

_LC, _GRP = stm.MambaManager.layer_config, kvi.KVCacheGroup.from_layers


def _make_kv_and_layout(
    *,
    d_v: int = 128,
    d_k: int = 128,
    slot_count: int = 10,
    supports_r5: bool = True,
    second_gdn_ssm_dtype: torch.dtype | None = None,
) -> tuple[kvi.KVCacheConfig, st.StateTierBackingLayout]:
    gdn = _LC(
        kvi.MambaSpec(1152, ((3, 4096), (16, d_v, d_k)), (torch.bfloat16, torch.float32)), enable_prefix_caching=True
    )
    gdn_layers = {"l0.gdn": gdn}
    owners: list[tuple[str, int, int]] = [("l0.gdn", 0, 0)]
    if second_gdn_ssm_dtype is not None:
        gdn1 = _LC(
            kvi.MambaSpec(1152, ((3, 4096), (16, d_v, d_k)), (torch.bfloat16, second_gdn_ssm_dtype)),
            enable_prefix_caching=True,
        )
        gdn_layers["l1.gdn"] = gdn1
        owners.append(("l1.gdn", 0, 1))
    ple = _LC(kvi.MambaSpec(1152, ((9, 8192),), (torch.bfloat16,)), enable_prefix_caching=True)
    kv = kvi.KVCacheConfig(2, [], [_GRP(gdn_layers), _GRP({"l0.ple": ple})])
    conv_b, r5_pg = 3 * 4096 * 2, 73_728
    r0_pg = 4 * st._packed_gdn_slot_bytes(16, d_v, d_k, conv_b)[2]
    stride = max(r0_pg, conv_b + 16 * d_v * d_k * 4)
    args = (2 * stride + 2 * r5_pg, slot_count, stride, 0, r0_pg, 0, conv_b, 2 * stride, r5_pg, r5_pg)
    return kv, st.StateTierBackingLayout(*args, tuple(owners), "l0.ple", supports_r5)


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({}, 4),
        ({"second_gdn_ssm_dtype": torch.float32}, 4),
        ({"second_gdn_ssm_dtype": torch.bfloat16}, None),
        ({"supports_r5": False}, None),
        ({"slot_count": 7}, None),
        ({"d_v": 10}, None),
        ({"d_k": 96}, None),
    ],
)
def test_compute_statetier_slab_capacity(kw: dict[str, Any], expected: int | None) -> None:
    kv, layout = _make_kv_and_layout(**kw)
    assert st.compute_statetier_slab_capacity(kv, backing_layout=None) is None
    assert st.compute_statetier_slab_capacity(kv, backing_layout=layout) == expected


def _make_backing_sfc(
    lay: st.StateTierBackingLayout, *, buf_bytes: int | None = None
) -> tuple[torch.Tensor, dict[str, Any]]:
    num_slots = max(lay.slot_count, max(slot for _, _, slot in lay.gdn_owners) + 1)
    min_bytes = num_slots * lay.slot_backing_size
    if lay.r5_slot_backing_size is not None:
        min_bytes = max(min_bytes, lay.r5_offset + lay.slot_count * lay.r5_slot_backing_size)
    buf = torch.empty(min_bytes if buf_bytes is None else buf_bytes, dtype=torch.uint8)
    sfc: dict[str, Any] = {}
    for name, _, slot in lay.gdn_owners:
        base = slot * lay.slot_backing_size
        conv = torch.as_strided(
            buf[base + lay.r1_offset :].view(torch.bfloat16), (2, 3, 4096), (lay.state_stride // 2, 4096, 1)
        )
        ssm = torch.as_strided(
            buf[base + lay.r2_offset :].view(torch.float32), (2, 16, 128, 128), (lay.state_stride // 4, 16384, 128, 1)
        )
        sfc[name] = NS(kv_cache=(conv, ssm))
    if lay.ple_layer_name is not None:
        sfc[lay.ple_layer_name] = NS(kv_cache=(torch.empty((2, 9, 8192), dtype=torch.bfloat16),))
    return buf, sfc


def test_worker_context_dispatch_validation_and_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    kv, lay = _make_kv_and_layout()
    _buf, sfc = _make_backing_sfc(lay)
    assert not st.StateTierWorkerContext(kv, sfc, torch.device("cpu")).enabled
    ctx, calls = st.StateTierWorkerContext(kv, sfc, torch.device("cpu"), backing_layout=lay), []
    monkeypatch.setattr(
        st, "statetier_state_transfer_kernel", {(1, 1, 16): lambda *a, **k: calls.append((len(a), k["IS_RESTORE"]))}
    )
    ctx.run_snapshots([(0, 1, 0)])
    ctx.run_restores([(1, 0, 0)])
    assert ctx.enabled and calls == [(20, False), (20, True)]

    kw, l_idx, z = ctx._kernel_kwargs, ctx.layer_group_idx, lambda n, c: torch.zeros((n, c), dtype=torch.int32)
    st.launch_statetier_snapshot(z(0, 3), l_idx, l_idx, **kw)
    for err, ops, lg, ls, ov in (
        ("Expected int32 ops tensor", z(1, 2), l_idx, l_idx, {}),
        ("Expected int32 ops tensor", z(3, 2).t(), l_idx, l_idx, {}),
        ("1D contiguous int32", z(1, 3), torch.zeros(4, dtype=torch.int32)[::2], l_idx, {}),
        ("1D contiguous int32", z(1, 3), l_idx, torch.zeros(2, dtype=torch.int32), {}),
        ("1D contiguous int32", z(1, 3), l_idx, torch.zeros(1, dtype=torch.int64), {}),
        ("1D contiguous int32", z(1, 3), l_idx, torch.empty(1, dtype=torch.int32, device="meta"), {}),
        ("Unsupported GDN SSM head shape", z(1, 3), l_idx, l_idx, {"d_k": 96}),
        ("4-byte aligned", z(1, 3), l_idx, l_idx, {"conv_bytes": 6}),
    ):
        with pytest.raises(ValueError, match=err):
            st.launch_statetier_restore(ops, lg, ls, **(kw | ov))

    cap0, rsz, syncs, ev_ord, inf = st._INITIAL_OP_CAP, st._OP_RING_SLOTS, [], [], dict[int, int]()
    mk = lambda c: [torch.empty((c, 3), dtype=torch.int32) for _ in range(rsz)]
    ar = lambda c: ctx.__dict__.update(_ops_cpu_ring=mk(c), _ops_npu_ring=mk(c), _ops_slot_events=[None] * rsz)
    ctx.__dict__.update(
        device=NS(type="npu"),
        _alloc_ring=ar,
        _run_block_limits=(2 * cap0 + 16,),
        _ckpt_block_limits=(2 * cap0 + 16,),
        _kernel_kwargs=ctx._kernel_kwargs | {"has_ple": False},
    )
    rec = lambda s, _=0: inf.__setitem__(id(s), int(ctx._ops_cpu_ring[(ctx._ring_idx - 1) % rsz][0, 0]))
    ev = type("_E", (), {"record": rec, "synchronize": lambda s: ev_ord.append(inf.pop(id(s)))})
    monkeypatch.setattr(
        torch, "npu", NS(current_stream=lambda _: NS(synchronize=lambda: syncs.append(1)), Event=ev), raising=False
    )
    ctx._init_op_buffers()
    _ = [ctx._stage_ops([(i + 1, 0, 0)]) for i in range(rsz + 2)]
    big_ops: list[tuple[int, ...]] = [(i, i + cap0 + 4, 0) for i in range(cap0 + 4)]
    assert ev_ord == [1, 2] and not syncs and len(ctx._stage_ops(big_ops)) == cap0 + 4 and syncs == [1]


@pytest.mark.parametrize(
    ("ops", "is_restore", "err"),
    [
        ([(0, 1)], False, "Expected op record of width 3"),
        ([(0, 1, 4)], False, "sub_slot 4 out of bounds"),
        ([(2, 0, 0)], False, "run_blk 2 out of bounds"),
        ([(0, -1, 0)], True, "ckpt_blk -1 out of bounds"),
        ([(0, 1, 0), (1, 1, 0)], False, "write-write"),
        ([(0, 1, 0), (0, 1, 1)], True, "write-write"),
        ([(0, 1, 0), (1, 0, 0)], False, "read-write"),
        ([(0, 1, 0), (1, 0, 0)], True, "read-write"),
    ],
)
def test_stage_ops_rejects_invalid_and_conflicting_ops(ops: list[tuple[int, ...]], is_restore: bool, err: str) -> None:
    kv, lay = _make_kv_and_layout()
    _buf, sfc = _make_backing_sfc(lay)
    ctx = st.StateTierWorkerContext(kv, sfc, torch.device("cpu"), backing_layout=lay)
    with pytest.raises(ValueError, match=err):
        ctx._stage_ops(ops, is_restore=is_restore)


def test_cross_group_slot_conflict_and_disjoint_slots() -> None:
    gdn_spec = kvi.MambaSpec(1152, ((3, 4096), (16, 128, 128)), (torch.bfloat16, torch.float32))
    gdn0 = _LC(gdn_spec, enable_prefix_caching=True)
    gdn1 = _LC(gdn_spec, enable_prefix_caching=True)
    kv = kvi.KVCacheConfig(3, [], [_GRP({"l0.gdn": gdn0}), _GRP({"l1.gdn": gdn1})])
    conv_b = 3 * 4096 * 2
    r0_pg = 4 * st._packed_gdn_slot_bytes(16, 128, 128, conv_b)[2]
    stride = max(r0_pg, conv_b + 16 * 128 * 128 * 4)
    base_args = (3 * stride, 4, stride, 0, r0_pg, 0, conv_b, 0, 0, 0)

    # Shared physical slot across 2 groups: snapshot (0,1,2,2,0) & restore (2,2,0,1,0) must fail WW check.
    shared_lay = st.StateTierBackingLayout(*base_args, (("l0.gdn", 0, 0), ("l1.gdn", 1, 0)), None, True)
    buf = torch.empty(4 * shared_lay.slot_backing_size, dtype=torch.uint8)
    conv = torch.as_strided(buf.view(torch.bfloat16), (3, 3, 4096), (stride // 2, 4096, 1))
    ssm = torch.as_strided(buf[conv_b:].view(torch.float32), (3, 16, 128, 128), (stride // 4, 16384, 128, 1))
    shared_sfc = {"l0.gdn": NS(kv_cache=(conv, ssm)), "l1.gdn": NS(kv_cache=(conv, ssm))}
    ctx_shared = st.StateTierWorkerContext(kv, shared_sfc, torch.device("cpu"), backing_layout=shared_lay)
    with pytest.raises(ValueError, match="write-write"):
        ctx_shared._stage_ops([(0, 1, 2, 2, 0)], is_restore=False)
    with pytest.raises(ValueError, match="write-write"):
        ctx_shared._stage_ops([(2, 2, 0, 1, 0)], is_restore=True)

    # Distinct physical slots with identical block IDs remain valid.
    disjoint_lay = st.StateTierBackingLayout(*base_args, (("l0.gdn", 0, 0), ("l1.gdn", 1, 1)), None, True)
    b1 = disjoint_lay.slot_backing_size
    conv1 = torch.as_strided(buf[b1:].view(torch.bfloat16), (3, 3, 4096), (stride // 2, 4096, 1))
    ssm1 = torch.as_strided(buf[b1 + conv_b :].view(torch.float32), (3, 16, 128, 128), (stride // 4, 16384, 128, 1))
    disjoint_sfc = {"l0.gdn": NS(kv_cache=(conv, ssm)), "l1.gdn": NS(kv_cache=(conv1, ssm1))}
    ctx_disjoint = st.StateTierWorkerContext(kv, disjoint_sfc, torch.device("cpu"), backing_layout=disjoint_lay)
    assert ctx_disjoint._stage_ops([(0, 0, 2, 2, 0)], is_restore=False).shape == (1, 5)
    assert ctx_disjoint._stage_ops([(2, 2, 0, 0, 0)], is_restore=True).shape == (1, 5)


def test_independent_r5_bank_and_backing_bounds() -> None:
    kv, lay = _make_kv_and_layout()
    # Independent R5 bank: global r5_offset=2359296, bank size=147456, stride=73728 -> 2 valid blocks.
    indep_lay = st.StateTierBackingLayout(
        lay.slot_backing_size,
        lay.slot_count,
        lay.state_stride,
        lay.r0_offset,
        lay.r0_page_bytes,
        lay.r1_offset,
        lay.r2_offset,
        2_359_296,
        73_728,
        73_728,
        lay.gdn_owners,
        lay.ple_layer_name,
        True,
        147_456,
    )
    assert st.compute_statetier_slab_capacity(kv, backing_layout=indep_lay) == 4
    exact_r5_end = 2_359_296 + 8 * 147_456
    _buf, sfc = _make_backing_sfc(indep_lay, buf_bytes=max(lay.slot_backing_size, exact_r5_end))
    ctx = st.StateTierWorkerContext(kv, sfc, torch.device("cpu"), backing_layout=indep_lay)
    assert ctx.enabled and ctx._ckpt_block_limits == (2,)
    _short_r5_buf, short_r5_sfc = _make_backing_sfc(indep_lay, buf_bytes=exact_r5_end - 4)
    with pytest.raises(ValueError, match="R5 backing allocation out of bounds"):
        st.StateTierWorkerContext(kv, short_r5_sfc, torch.device("cpu"), backing_layout=indep_lay)

    # Undersized backing buffer (1 slot for embedded R5 needing 8 slots) must be rejected.
    _small_buf, small_sfc = _make_backing_sfc(lay, buf_bytes=lay.slot_backing_size)
    with pytest.raises(ValueError, match="R5 backing allocation out of bounds"):
        st.StateTierWorkerContext(kv, small_sfc, torch.device("cpu"), backing_layout=lay)

    # r0_page_bytes larger than state_stride (5 packed slots in 4-slot stride) must be rejected.
    packed = st._packed_gdn_slot_bytes(16, 128, 128, 3 * 4096 * 2)[2]
    bad_r0 = st.StateTierBackingLayout(
        lay.slot_backing_size,
        lay.slot_count,
        4 * packed,
        0,
        5 * packed,
        0,
        3 * 4096 * 2,
        lay.r5_offset,
        lay.r5_stride,
        lay.r5_page_bytes,
        lay.gdn_owners,
        lay.ple_layer_name,
        True,
    )
    assert st.compute_statetier_slab_capacity(kv, backing_layout=bad_r0) is None


@pytest.mark.parametrize(
    ("mutate", "err"),
    [
        ("transpose_ssm", "contiguous within each block"),
        ("wrong_dtype", "Mismatched GDN dtypes"),
        ("wrong_device", "must reside on"),
        ("wrong_ssm_heads", "Mismatched GDN shapes"),
        ("wrong_ple_shape", "Mismatched PLE shape"),
    ],
)
def test_worker_context_validates_all_layers(mutate: str, err: str) -> None:
    kv, lay = _make_kv_and_layout(second_gdn_ssm_dtype=torch.float32)
    _buf, sfc = _make_backing_sfc(lay)
    conv1, ssm1 = sfc["l1.gdn"].kv_cache
    if mutate == "transpose_ssm":
        sfc["l1.gdn"] = NS(kv_cache=(conv1, ssm1.transpose(-1, -2)))
    elif mutate == "wrong_dtype":
        sfc["l1.gdn"] = NS(kv_cache=(conv1, ssm1.to(torch.bfloat16)))
    elif mutate == "wrong_device":
        sfc["l1.gdn"] = NS(kv_cache=(conv1, torch.empty_like(ssm1, device="meta")))
    elif mutate == "wrong_ssm_heads":
        sfc["l0.gdn"] = NS(kv_cache=(sfc["l0.gdn"].kv_cache[0], torch.empty((2, 17, 128, 128), dtype=torch.float32)))
    elif mutate == "wrong_ple_shape":
        sfc["l0.ple"] = NS(kv_cache=(torch.empty((2, 5, 8192), dtype=torch.bfloat16),))
    with pytest.raises(ValueError, match=err):
        st.StateTierWorkerContext(kv, sfc, torch.device("cpu"), backing_layout=lay)
