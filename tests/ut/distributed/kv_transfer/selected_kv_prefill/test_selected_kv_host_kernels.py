# SPDX-License-Identifier: Apache-2.0
import ctypes
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import prod
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from tests.ut.distributed.kv_transfer.selected_kv_prefill import _helpers as ct
from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import npu_fixture as npu_fixture
from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import sim_fixture as sim_fixture
from vllm_ascend.device import device_config, hardware_profile
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import spec

zeros, tensor = partial(torch.zeros, dtype=torch.int32), partial(torch.tensor, dtype=torch.int32)
reject, assert_equal = partial(ct.raises, RuntimeError), np.testing.assert_array_equal


@pytest.fixture
def sim(sim_env):
    ops, lib, _ = sim_env
    guards: list[torch.Tensor] = []

    def guarded(shape, fill=-7, dtype=torch.int32):
        raw = torch.full((prod(shape) + 16,), 0x5A, dtype=dtype)
        guards.extend((raw[:8], raw[-8:]))
        return raw[8:-8].view(shape).fill_(fill)

    yield ops, lib, guarded
    assert all((g == 0x5A).all() for g in guards)


def _union(sim, topk, spans, cap=128, *, invalid=(), scratch=None):
    ops, lib, guarded = sim
    ids, status = (guarded((len(spans) + 1, w)) for w in (cap, 8))
    scratch = scratch or [guarded(s, -1) for s in spec.SCRATCH_SHAPES]
    st = lib.sim
    u, c, s = st.union_launches, st.copy_launches, st.sync_count
    meta = tensor([[2 * i, *sp] for i, sp in enumerate(spans)])
    ops.selected_kv_union_plan(topk, scratch, [ids, status], meta, cap)
    assert st.union_launches == u + 1 and st.copy_launches == c
    assert (ids[-1] == -7).all() and (status[-1] == -7).all()
    assert st.sync_count - s == 2 * (len(spans) - len(invalid))
    for i, (h, st_col, q) in enumerate(spans):
        if i in invalid:
            assert status[i].tolist() == [0, 0, 0, 1, 0, 0, 0, 0] and (ids[i] == -7).all()
            continue
        x = topk.numpy()[st_col : st_col + q]
        sel = np.unique(x[(x >= 0) & (x < h)])
        n, err = len(sel), np.any((x < -1) | (x >= h + q))
        w = 0 if err or n > cap else n
        assert status[i].tolist() == [n, q, n + q, int(err), int(n > cap), 0, 0, 0]
        assert np.array_equal(ids[i, :w], sel[:w]) and (ids[i, w:] == -7).all()
    return ids[:-1], status[:-1]


def _pool(sim, pages, span, mapped):
    pool, gvas, export = ct.register_sim_pool(sim[0], sim[1], pages, span, mapped_pages=mapped)
    return pool, torch.from_numpy(export(gvas, np.full_like(gvas, span), span))


def _copy(sim, selected, mapped, components, pages, *, rows=128, cap=128, scale=1, domain=None, table=None):
    ops, lib, guarded = sim
    lib.selected_kv_sim_reset()
    domain = pages if domain is None else domain
    cols = np.arange(domain * scale) if table is None else table
    hist, q = len(cols) * rows, (len(selected) + spec.MAX_TOPK_WIDTH - 1) // spec.MAX_TOPK_WIDTH
    w = (len(selected) + q - 1) // q
    topk = guarded((q, w + 5), -99)[:, :w].fill_(-1)
    topk.numpy().flat[: len(selected)] = selected
    ids, status = _union(sim, topk, [(hist, 0, q)], cap)
    t_view, meta = guarded((1, len(cols) + 1))[:, :-1], tensor([[0, hist, 0, q]])
    t_view[0] = torch.as_tensor(cols)
    offs, wids, strs = zip(*components)
    pool, bases = _pool(sim, pages, max(off + scale * rows * w for off, w, _ in components), mapped)
    raw = [guarded((pages * scale, st), 0x33, torch.uint8) for st in strs]
    dt, exp = torch.bfloat16 if len(components) == 2 else torch.int8, [d.numpy().copy() for d in raw]
    views = [d[:, : rows * w].view(dt).view(pages * scale, rows, 1, -1) for d, w in zip(raw, wids)]
    for res, (off, w, _) in zip(exp, components):
        for tok in selected:
            page = int(cols[tok // rows])
            src_pg, sub = divmod(page, scale)
            if src_pg in mapped:
                st, s = tok % rows * w, off + (sub * rows + tok % rows) * w
                res[page, st : st + w] = pool[src_pg, s : s + w]
    ops.selected_kv_inplace_copy(ids, status, bases[:domain], meta, t_view, views, offs, wids, strs, rows, scale)
    assert lib.sim.copy_launches == 1 and lib.sim.copy_blocks == 32 and not lib.sim.trap_count
    assert all(np.array_equal(d.numpy(), r) for d, r in zip(raw, exp))
    return lib.sim.peak_queue


def _args():
    meta, out = tensor([[0, 128, 0, 2], [1, 128, 2, 2]]), [zeros(2, 1024), zeros(2, 8)]
    scratch, cache = [zeros(s) for s in spec.SCRATCH_SHAPES], zeros(8, 128, 1, 656, dtype=torch.int8)
    union = zeros(4, 4096)[:, :2048], scratch, out, meta, 1024
    return union, (*out, zeros(8, dtype=torch.uint64), meta, zeros(2, 8), [cache], [4096], [656], [83968], 128, 1)


def test_v1_operator_abi(sim_env, monkeypatch):
    ops, _, _ = sim_env
    assert tuple(ops.selected_kv_union_layout()) == spec.EXPECTED_UNION_LAYOUT
    for dev in ("cpu", "meta"):
        with torch.device(dev):
            union, copy = _args()
            assert ops.selected_kv_union_plan(*union) is None
            assert ops.selected_kv_inplace_copy(*copy) is None
            e = zeros(0, dtype=torch.uint64)
            assert all(ops.selected_kv_export_bases(e, e, 4096, a).device.type == dev for a in (False, True))
    monkeypatch.setattr(spec, "_OPS_NAMESPACE", "_C_ascend_host_sim")
    reject("missing the PrivateUse1 kernel for .*union_plan", spec.verify_selected_kv_ops, ops)


def test_hybm_export_validates_spans_and_slab_contiguity(sim_env):
    ops, lib, _ = sim_env
    export, seen = ops.selected_kv_export_bases, []
    span, first, missing, last, split = 5 << 20, 0x100000, 0x200000, 0x900000, None

    @ct.MAPPER_CB
    def mapper(g, k, o):
        seen.append((g, k))
        o[0] = g + 0x50000000 + 4096 * (g == split)
        return -2 if g == missing else 0

    addrs = tensor([first, missing, last], dtype=torch.uint64)
    sizes = torch.full_like(addrs, span)
    reject("initialized HyBM mapper", export, addrs, sizes, span)
    reject("span_bytes", export, addrs, sizes, 0)
    lib.selected_kv_sim_set_mapper(ctypes.cast(mapper, ctypes.c_void_p).value)
    assert export(addrs, sizes, span, True).tolist() == [0x50100000, 0, 0x50900000]
    assert {seen.count((a, 1)) for a in (first, missing, last)} == {1} and {k for _, k in seen} == {1}
    reject("No live device mapping", export, addrs, sizes, span)
    addrs = tensor([first, last, missing], dtype=torch.uint64)
    reject("index 2 exceeds its leased", export, addrs, tensor([span, span, span - 1], dtype=torch.uint64), span)
    for length, split, reason in ((span, first + (2 << 20), "non-contiguous"), (4096, first + 4095, "no contiguous")):
        reject(reason, export, addrs[:2], sizes[:2], length)
        seen.clear()
        assert export(addrs, sizes, length, True).tolist() == [0, 0x50900000, 0]
        assert {seen.count((a, 1)) for a in (first, split, last, missing)} == {1}


@pytest.mark.parametrize("available,blocks", [(1, 1), (7, 4), (47, 32), (48, 48), (64, 48)])
def test_batch_union_launch_and_barriers(sim, available, blocks):
    sim[1].sim.core_count, guarded = available, sim[2]
    histories = [983040, 983041, 0, 1048576, 1024, 256, 256, 65536] + ([512] * 248 if available > 48 else [])
    queries = [1 + i % 2 for i in range(len(histories))]
    queries[3], stride = 10000 if available == 48 else 3, 257 if available == 48 else 272
    topk = guarded((sum(queries) + len(queries), stride), -99)[:, :257].unsqueeze(1)
    spans, start = [], 1
    for i, (history, query) in enumerate(zip(histories, queries)):
        spans.append((history, start, query))
        x = topk[start : start + query, 0].fill_(-1)
        if history:
            x[:, 0] = (torch.arange(query) % 64 * 1021 + i) % history
        x[:, 1], x[-1, -1] = history + query - 1, history - 1
        if i == 4:
            x[0, :129] = torch.arange(129)
        elif i in (5, 6):
            x[-1, -2] = -2 if i == 5 else history + query
        start += query + 1
    _union(sim, topk, spans)
    assert sim[1].sim.union_blocks == blocks


def test_union_splits_aligned_topk_blocks_and_reuses_scratch(sim):
    guarded = sim[2]
    scratch = [guarded(shape, -1) for shape in spec.SCRATCH_SHAPES]
    partials, history = scratch[0].numpy().reshape(spec.KERNEL_CORES, -1), 16384
    for cores, query, width in ((48, 8, 2048), (32, 3, 2051), (48, 1, 7)):
        sim[1].sim.core_count = cores
        size, topk = query * width, zeros(query, width + 5).fill_(-2)[:, :width]
        topk[:] = torch.arange(size).view(query, width)
        _union(sim, topk, [(history, 0, query)], history, scratch=scratch)
        bits = np.unpackbits(partials[:cores, : history // 32].view(np.uint8), axis=1, bitorder="little")
        cuts = np.minimum(np.arange(cores + 1)[:, None] * ((size + 7) // 8) // cores * 8, size)
        assert_equal(bits, (cuts[:-1] <= np.arange(history)) & (np.arange(history) < cuts[1:]))


def test_invalid_device_spans_preserve_other_requests(sim):
    spans = [(256, 2, 2), (256, 1, 2), (1048577, 4, 4), (-1, 4, 4), (128, -1, 1), (128, 5, 0), (128, 6, 3), (128, 7, 1)]
    _union(sim, tensor([[i] for i in range(8)]), spans, invalid=(1, 2, 3, 4, 5, 6))


def _truncated(original, size=0):
    t = original.clone()
    t.untyped_storage().resize_(size)
    return t


def test_reject_unsafe_union_buffers_before_launch(sim_env):
    ops, lib, _ = sim_env
    (topk, scratch, out, meta, cap), _ = _args()
    u = lambda tk=topk, sc=scratch, o=out, md=meta, c=cap: ops.selected_kv_union_plan(tk, sc, o, md, c)
    arena = zeros(scratch[0].numel() + 8)
    scratch[0], adjacent = arena[:-8], arena[-8:].view_as(meta).copy_(meta)
    ids, status = out
    ov = [(scratch, out, arena[:8].view_as(meta)), (scratch, [ids, scratch[1][:2]], meta)]
    ov += [(scratch, [topk[-1].view_as(ids), status], meta), ([scratch[0], arena[: scratch[1].numel()]], out, meta)]
    for sc, o, md in (*ov, (scratch, [ids, ids.flatten()[:16].view_as(status)], meta)):
        reject("must not overlap", u, sc=sc, o=o, md=md)
    for b in (topk.long(), zeros(4, 2, 2048), topk[:, ::2], _truncated(topk)):
        reject("TopK", u, tk=b)
    for b in (zeros(2, 3), zeros(2, 8)[:, ::2], _truncated(meta)):
        reject("request metadata", u, md=b)
    for n, c in ((0, cap), (257, cap), (2, 1048704), (2, 129)):
        reject("union geometry", u, md=zeros(n, 4), c=c)
    reject("buffer count", u, sc=scratch[:1])
    for i, t in enumerate(out):
        reject("scratch too small", u, sc=[s.flatten()[:-1] if j == i else s for j, s in enumerate(scratch)])
        for bad in (t.long(), t[:, ::2], _truncated(t), t.flatten(), t[:1], t[:, :-1].contiguous()):
            reject("Union buffers|output shape", u, o=[bad if j == i else out[j] for j in (0, 1)])
    lib.sim.core_count = 0
    reject("at least one AIV core", u)
    assert lib.sim.union_launches == 0
    lib.sim.core_count = 48
    u(md=adjacent)
    assert lib.sim.union_launches == 1 and np.array_equal(status.numpy(), [[1, 2, 3, 0, 0, 0, 0, 0]] * 2)


def test_reject_unsafe_copy_and_export_buffers_before_launch(sim_env):
    ops, lib, _ = sim_env
    copy, (_, args) = ops.selected_kv_inplace_copy, _args()
    for i in range(5):
        reject(None, copy, *args[:i], _truncated(args[i]), *args[i + 1 :])
    u, eb = tensor([4096], dtype=torch.uint64), ops.selected_kv_export_bases
    for pair in ((_truncated(u), u), (u, _truncated(u))):
        reject("uint64 vectors", eb, *pair, 4096)
    cache = args[5][0]
    bad = [(0, zeros(2, 129), "IDs"), (4, args[4][:, ::2], "unit column"), (9, 4097, "page_rows"), (10, 2, "domain")]
    bad += [(10, v, "block_scale") for v in (0, 3)] + [(7, [v], "geometry") for v in (655, 1 << 60, -(1 << 63))]
    bad += [(8, [83967], "geometry"), *((5, [v], "intra-page") for v in (cache[..., ::2], cache[:, :64]))]
    bad += [(5, [_truncated(cache, s)], p) for s, p in ((83968, "storage too small"), (0, "out of bounds"))]
    for idx, val, pat in bad:
        reject(pat, copy, *args[:idx], val, *args[idx + 1 :])
    reject("1 or 2 cache components", copy, *args[:5], [cache] * 3, [0] * 3, [656] * 3, [83968] * 3, 128)
    stride = 83968 + 64
    raw = zeros(9, stride, dtype=torch.int8)
    first = raw[:8, :83968].view_as(cache)
    for other in (first, raw[:8, 32 : 32 + 83968].view_as(cache), raw[1:, :83968].view_as(cache)):
        reject("must not overlap", copy, *args[:5], [first, other], [0, 0], [656] * 2, [stride] * 2, 128)
    assert not lib.sim.copy_launches


def test_packed_and_split_copy_across_physical_pages(sim):
    reject("union geometry", _copy, sim, [0], {0}, [(64, 64, 96 * 64)], 1, rows=96, cap=96)
    for r, c in ((96, 128), (256, 128)):
        _copy(sim, [0, r - 1, r, r + 1, 2 * r - 1], {0, 1}, [(64, 64, r * 64 + 32)], 2, rows=r, cap=c)
    t = np.r_[np.arange(547), [549] * 7644, 547].astype(np.int32)
    assert _copy(sim, np.r_[1:70000, 1048575], set(range(548)), [(2048, 656, 83968)], 550, cap=131072, table=t) == 2
    assert _copy(sim, np.arange(0, 216 * 32, 2), set(range(200)), [(1536, 656, 32 * 656)], 220, rows=32, cap=4096) == 2
    bw = np.array([0, 4099, 0, 0, 0, 0], np.int32)
    _copy(sim, [0, 16, *range(32, 95)], {0, 4099}, [(64, 64, 16 * 64)], 4100, rows=16, cap=262272, table=bw)
    s = [512, 643, 902, 1553, 1796, 2047, 2092, 2565, 2818, 3069]
    _copy(sim, s, {1, 3, 5}, [(2048, 528, 128 * 592)], 12, domain=6, scale=4)
    for key, rope in ((1024, 128), (520, 132)):
        comps = [(256, key, 64 * (key + 64)), (768 + 128 * key, rope, 64 * (rope + 32))]
        _copy(sim, [0, 64, 129, 195, 255, 384, 447], {1, 3}, comps, 5, rows=64, scale=2)


def test_last_legal_history_column_and_copy_traps(sim):
    ops, lib, guarded = sim
    rows, w, off, history, st = 32, 528, 2048, 32 * spec.MAX_TABLE_COLUMNS, 32 * 528
    pool, bases = _pool(sim, 2, off + st, {1})
    table, ids, dst = zeros(2, spec.MAX_TABLE_COLUMNS + 1), zeros(2, 128), guarded((2, rows, w), 0x2A, torch.int8)
    meta = tensor([[0, rows, 0, 1], [1, history, 1, 1]])
    status = tensor([[0, 1, 1, 0, 0, 0, 0, 0], [1, 1, 2, 0, 0, 0, 0, 0]])
    ids[1, 0], table[1, -2] = history - 1, 1
    args = (ids, status, bases, meta, table, [dst], [off], [w], [st], rows)
    ops.selected_kv_inplace_copy(*args)
    assert_equal(dst[1, -1].numpy().view(np.uint8), pool[1, off + st - w : off + st])
    dst.fill_(0x2A)
    bad = [("Invalid original-page", history + 1, 5, 0, 1, 0), ("Invalid original-page", history, 5, 1, 1, 0)]
    bad += [("outside history", history, history, 0, 1, 0), ("destination domain", history, 5, 0, 2, 0)]
    bad += [(r, history, 5, 0, 1, (1 << 64) - o) for r, o in (("selected row address", 4096), ("overflows", 1024))]
    for reason, length, token, error, page, address in bad:
        before = lib.sim.trap_count
        meta[1, 1], ids[1, 0], status[1, 3], table[1, 0] = length, token, error, page
        bases.numpy()[1] = address or bases.numpy()[1]
        reject(reason, ops.selected_kv_inplace_copy, *args)
        assert lib.sim.trap_count > before and (dst == 0x2A).all()


def test_bind_hybm_dlopen_lifecycle(sim_env, tmp_path, monkeypatch):
    ops, lib, _ = sim_env

    def sdk(tag, code):
        path = str(tmp_path / f"{tag}.so")
        cmd = ["c++", "-std=c++17", "-shared", "-fPIC", "-x", "c++", "-", "-o", path]
        subprocess.run(cmd, input=code, text=True, check=True)
        return path

    sig = '#include <cstdint>\nextern "C" int32_t hybm_gva_to_va(uint64_t g, uint32_t, uint64_t* o)'
    a, b = [sdk(str(n), sig + f" {{ *o = g + {n}; return 0; }}") for n in (16, 32)]
    empty = sdk("empty", 'extern "C" int unused_hybm_stub() { return 0; }')
    order, load = Mock(), Mock(return_value=ops)
    order.attach_mock(load, "load")
    order.attach_mock(Mock(side_effect=ops.selected_kv_bind_hybm), "bind")
    monkeypatch.setattr(ct.skv_rt, "load_selected_kv_ops", load)
    monkeypatch.setattr(ct.skv_rt, "hybm_candidate_paths", lambda _: [])
    reject("candidate HyBM library paths", ops.selected_kv_bind_hybm, [])
    bind = ct.skv_rt.bind_default_gva_exporter
    reject("initialized native HyBM SDK", bind, a)
    load.assert_not_called()
    monkeypatch.setattr(ct.skv_rt, "hybm_candidate_paths", lambda path: [path])
    with monkeypatch.context() as mp:
        mp.setattr(ops, "selected_kv_bind_hybm", order.bind)
        reject("already initialized native HyBM SDK", bind, a)
        assert order.mock_calls == [call.load(), call.bind([a])]
    stub, winner = ctypes.CDLL(empty), ctypes.CDLL(a)
    with ThreadPoolExecutor(max_workers=2) as threads:
        list(threads.map(ops.selected_kv_bind_hybm, (["", empty, a], [a])))
    dlclose = ctypes.CDLL(None).dlclose
    dlclose.argtypes = [ctypes.c_void_p]
    assert dlclose(stub._handle) == 0
    assert dlclose(winner._handle) == 0
    order.reset_mock()
    with monkeypatch.context() as mp:
        mp.setattr(ops, "selected_kv_bind_hybm", order.bind)
        export, gvas = bind(a), np.array([0x100000, 0x900000], np.uint64)
        sizes: NDArray[np.uint64] = np.full(2, 4096, np.uint64)
    assert order.mock_calls == [call.load(), call.bind([a])]
    bases = export(gvas, sizes, 4096, False)
    assert isinstance(bases, np.ndarray) and bases.dtype == np.uint64 and np.array_equal(bases, gvas + 16)
    conflict = ctypes.CDLL(b)
    reject("conflicts with an already bound SDK", bind, b)
    assert dlclose(conflict._handle) == 0
    reject("already initialized native HyBM SDK", bind, b)
    assert_equal(export(gvas, sizes, 4096, True), gvas + 16)
    lib.selected_kv_sim_reset()
    reject("requires an initialized HyBM mapper", export, gvas, sizes, 4096, False)
    reject("already initialized native HyBM SDK", bind, a)


def test_loader_requires_local_versioned_ops_and_compatible_layout(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "vllm_ascend"
    outside = root.parent / "libselected_kv.so"
    root.mkdir()
    outside.touch()
    library, load, ll, mp = root / outside.name, spec.load_selected_kv_ops, Mock(), monkeypatch.setattr
    ops, leg = ct.ns(), ct.ns(**{name: Mock() for name, _ in spec._OP_DISPATCH})
    layout = leg.selected_kv_union_layout.return_value = spec.EXPECTED_UNION_LAYOUT
    a2, a3 = (hardware_profile.get_hardware_profile(t) for t in (AscendDeviceType.A2, AscendDeviceType.A3))
    check, avail, prof = Mock(), Mock(return_value=True), Mock(return_value=a2)
    mp(device_config, "check_ascend_device_type", check)
    mp(torch.npu, "is_available", avail)
    mp(hardware_profile, "get_current_hardware_profile", prof)
    mp(torch.ops, "loaded_libraries", set())
    mp(torch.ops, "_C_ascend", leg)
    mp(torch.ops, "_C_ascend_selected_kv_v1", ops)
    mp(torch.ops, "load_library", ll)
    mp(spec, "__file__", str(root / "distributed/kv_transfer/selected_kv_prefill/spec.py"))
    reject("requires an Atlas A3 build", load)
    prof.return_value, avail.return_value = a3, False
    reject("available Atlas A3", load)
    avail.return_value, check.side_effect = True, RuntimeError("SoC")
    reject("SoC", load)
    check.side_effect = None
    reject("requires libselected_kv.so", load)
    library.symlink_to(tmp_path / "dangling.so")
    reject("requires libselected_kv.so", load)
    library.unlink()
    library.symlink_to(outside)
    ops.selected_kv_export_bases = Mock()
    reject("Conflicting.*_C_ascend_selected_kv_v1", load)
    ll.assert_not_called()
    del ops.selected_kv_export_bases
    ll.side_effect = OSError("missing dependency")
    reject("libselected_kv.so.*missing dependency", load)
    ll.reset_mock()
    ll.side_effect = torch.ops.loaded_libraries.add
    reject("did not register", load)
    vars(ops).update(vars(leg))
    missing: tuple[str, str] | None = None
    mp(torch._C, "_dispatch_has_kernel_for_dispatch_key", lambda n, k: (n.split("::")[1], k) != missing)
    for missing in ((n, k) for n, ks in spec._OP_DISPATCH for k in ks):
        reject(f"missing the {missing[1]} kernel for .*{missing[0]}", load)
    missing = None
    for bad in (layout[:7], *(tuple(v + (j == i) for j, v in enumerate(layout)) for i in (0, len(layout) - 1))):
        ops.selected_kv_union_layout.return_value = bad
        reject("layout mismatch", load)
    ops.selected_kv_union_layout.return_value = layout
    assert load() is ops
    assert load() is ops
    ll.assert_called_once_with(str(outside))
