# SPDX-License-Identifier: Apache-2.0
import gc
import os
import subprocess
import sys
from functools import partial

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)

assert_exact = partial(torch.testing.assert_close, atol=0, rtol=0)


def _require_a3():
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("Selected KV requires A3")


@pytest.fixture(scope="module")
def a3():
    from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.spec import load_selected_kv_ops

    _require_a3()
    dev = torch.device("npu:0")
    with torch.npu.device(dev):
        yield dev, load_selected_kv_ops()
        gc.collect()
        torch.npu.synchronize()
        torch.npu.empty_cache()


def test_selected_kv_registration_is_lazy():
    _require_a3()
    script = """import sys, torch, torch_npu
from pathlib import Path
from vllm_ascend.utils import enable_custom_op
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import spec
torch.npu.set_device(torch.device(sys.argv[1]))
hk = torch._C._dispatch_has_kernel_for_dispatch_key
assert enable_custom_op()
assert hk("_C_ascend::npu_kv_quant_sparse_flash_attention_vllm", "PrivateUse1")
maps = Path("/proc/self/maps")
assert "/libselected_kv.so" not in maps.read_text()
assert not any("selected_kv" in n for n in torch._C._dispatch_get_all_op_names())
ops = spec.load_selected_kv_ops()
assert spec.load_selected_kv_ops() is ops
assert "/libselected_kv.so" in maps.read_text() and tuple(ops.selected_kv_union_layout()) == spec.EXPECTED_UNION_LAYOUT
c = [("CompositeExplicitAutograd", ("union_layout", "bind_hybm")), ("CPU", ("export_bases",)),
     ("PrivateUse1", ("union_plan", "inplace_copy")), ("Meta", ("export_bases", "union_plan", "inplace_copy"))]
assert all(hk(f"_C_ascend_selected_kv_v1::selected_kv_{op}", k) for k, ns in c for op in ns)"""
    env = os.environ | {"VLLM_BATCH_INVARIANT": "0", "PYTHONOPTIMIZE": "0"}
    subprocess.run([sys.executable, "-c", script, "npu:0"], env=env, check=True, timeout=90)


@torch.inference_mode()
def test_selected_kv_union_strided_sfa_mixed_batch(a3):
    from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.spec import KERNEL_CORES, SCRATCH_SHAPES

    (dev, ops), n, cap, w = a3, KERNEL_CORES + 3, 128, 2049
    topk, status = torch.full((n * 6, w + 7), -2, dtype=torch.int32), torch.zeros((n, 8), dtype=torch.int32)
    exp = torch.full((n, cap), -7, dtype=torch.int32)
    histories = [983040, 983041, 0, 1048576, *[(65537, 2047, 262144)[i % 3] for i in range(4, n)]]
    meta = [[2 * i, h, 6 * i, 1 + i % 5] for i, h in enumerate(histories)]
    for i, (_, h, start, q) in enumerate(meta):
        span = topk[start : start + q, :w].fill_(-1)
        if h:
            span[0, :3], span[-1, -2:] = torch.tensor([h - 1, i, h - 1]), torch.tensor([i + 1, h + q - 1])
        if i == 4:
            span[0, : cap + 1] = torch.arange(cap + 1)
        elif i in (5, 6):
            span[-1, -1] = -2 if i == 5 else h + q
        ids, bad = torch.unique(span[(span >= 0) & (span < h)]), bool(((span < -1) | (span >= h + q)).any())
        status[i, :5] = torch.tensor([len(ids), q, len(ids) + q, bad, len(ids) > cap])
        if not bad and len(ids) <= cap:
            exp[i, : len(ids)] = ids
    sc = [torch.full(s, -1, dtype=torch.int32, device=dev) for s in SCRATCH_SHAPES]
    out = [torch.full_like(t, -7, device=dev) for t in (exp, status)]
    ops.selected_kv_union_plan(topk.to(dev)[:, :w], sc, out, torch.tensor(meta, dtype=torch.int32, device=dev), cap)
    assert_exact(out[0].cpu(), exp)
    assert_exact(out[1].cpu(), status)


@pytest.fixture(scope="module", params=[(65536, 1), (65537, 125), (262144, 2048), (1048576, 4)], ids=str)
@torch.inference_mode()
def sfa_case(a3, request):
    from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.spec import SelectedWorkspaceSpec

    (dev, ops), (h, q), t, rows, moff = a3, request.param, torch, 128, 4096
    reqs, sel_rows = (4, (0, 2, 3)) if h <= 262144 else (3, (0, 2))
    cols, gen = (h + q + rows - 1) // rows, t.Generator().manual_seed(31031)
    npages, sh = reqs * cols + 2, (reqs * cols + 2, rows, 1)
    table_cpu = t.randperm(reqs * cols, generator=gen).reshape(reqs, cols).to(t.int32) + 1
    table_cpu[list(sel_rows), 0] = table_cpu[1, 0]
    p_n = t.randint(-8, 8, (*sh, 512), generator=gen, dtype=t.int8)
    p_r = t.randn((*sh, 64), generator=gen).to(t.bfloat16).view(t.int8)
    ref_cpu = t.cat((p_n, p_r, (t.rand((*sh, 4), generator=gen) * 0.05 + 0.05).view(t.int8)), dim=-1)
    src, exp_cpu = ref_cpu.to(dev), ref_cpu.clone()
    omitted = table_cpu[list(sel_rows), 1 : h // rows].flatten()
    exp_cpu[omitted] = -1
    bases_cpu = t.zeros(npages, dtype=t.uint64)
    bases_cpu.numpy()[omitted.numpy()] = src.data_ptr() - moff + omitted.numpy().astype("u8") * (rows * 656)
    dst, bases = exp_cpu.to(dev), bases_cpu.to(dev)
    lq, base = t.arange(q, dtype=t.int32), t.arange(2048, dtype=t.int32) * 17
    topk_cpu = t.stack([(base + lq[:, None] * 79 + r * 11) % h for r in range(reqs)])
    topk_cpu[:, :, -2], topk_cpu[:, :, -1], topk_cpu[:, 0, -3] = h + lq, -1, h - 1
    last_omitted = h // rows * rows - 1
    if h % rows:
        topk_cpu[:, 0, -4] = last_omitted
    exp_ids: list[torch.Tensor] = []
    selected_indices = []
    for row in sel_rows:
        ids = t.unique(topk_cpu[row][(topk_cpu[row] >= 0) & (topk_cpu[row] < h)], sorted=True)
        assert ids[-1] == h - 1 and last_omitted in ids and all(not t.equal(ids, o) for o in exp_ids)
        exp_ids.append(ids)
        pages = table_cpu[row, ids // rows]
        m = t.isin(pages, omitted)
        idx = pages[m], ids[m] % rows
        exp_cpu[idx] = ref_cpu[idx]
        selected_indices.append(idx)
    cp_c, co_c = (t.cat(axis).long() for axis in zip(*selected_indices))
    orig = exp_cpu[cp_c, co_c]
    flip = orig.clone()
    flip[:, :, :512] = ~flip[:, :, :512]
    perturb = (cp_c.to(dev), co_c.to(dev), orig.to(dev), flip.to(dev))
    sp = SelectedWorkspaceSpec.from_bounds(reqs * q, len(sel_rows), h)
    sc, out = ([t.empty(s, dtype=t.int32, device=dev) for s in p] for p in (sp.scratch_shapes, sp.output_shapes))
    topk = topk_cpu.reshape(reqs * q, 1, 2048).to(dev)
    meta = t.tensor([[r, h, r * q, q] for r in sel_rows], dtype=t.int32, device=dev)
    ops.selected_kv_union_plan(topk, sc, out, meta, sp.union_capacity)
    pad = t.nn.functional.pad(table_cpu, (0, 3), value=-1).to(dev)[:, :cols]
    ops.selected_kv_inplace_copy(*out, bases, meta, pad, [dst], [moff], [656], [rows * 656], rows)
    t.npu.synchronize()
    ids_cpu, status_cpu = out[0].cpu(), out[1].cpu()
    for i, exp in enumerate(exp_ids):
        assert status_cpu[i, :5].tolist() == [len(exp), q, len(exp) + q, 0, 0] and t.equal(ids_cpu[i, : len(exp)], exp)
    assert_exact(dst.cpu(), exp_cpu)
    assert_exact(src.cpu(), ref_cpu)
    ql, kl = t.arange(1, reqs + 1, dtype=t.int32, device=dev) * q, t.full((reqs,), h + q, dtype=t.int32, device=dev)
    kw = dict(scale_value=576**-0.5, sparse_block_size=1, layout_query="TND", layout_kv="PA_BSND", sparse_mode=3)
    kw |= dict(block_table=table_cpu.to(dev), actual_seq_lengths_query=ql, actual_seq_lengths_kv=kl, rope_head_dim=64)
    kw |= dict(attention_mode=2, tile_size=128, quant_scale_repo_mode=1, key_quant_mode=2, value_quant_mode=2)
    try:
        yield t.randn((reqs * q, 16, 576), generator=gen).bfloat16().to(dev), topk, kw, src, dst, perturb
    finally:
        del src, dst, topk, sc, out, perturb, kw
        gc.collect()
        t.npu.empty_cache()


@pytest.mark.parametrize("backend", ["custom", "cann"])
@torch.inference_mode()
def test_selected_kv_ops_preserve_exact_mixed_batch_sfa(sfa_case, backend):
    from vllm_ascend.utils import enable_custom_op

    query, topk, kw, full, selected, (cp, co, orig, flip) = sfa_case
    if backend == "cann" and not hasattr(torch_npu, "npu_kv_quant_sparse_flash_attention"):
        pytest.skip("CANN SFA unavailable in this torch_npu build")
    if backend == "custom":
        enable_custom_op()
        fn = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm
        run = lambda c: fn(query=query, key=c, value=c, sparse_indices=topk, return_softmax_lse=False, **kw)
    else:
        run = lambda c: torch_npu.npu_kv_quant_sparse_flash_attention(query, c, c, topk, **kw)

    def attn(cache):
        result = run(cache)
        return (result[0] if isinstance(result, tuple) else result).cpu()

    reference, actual = attn(full), attn(selected)
    assert torch.isfinite(actual).all()
    assert_exact(actual, reference)
    selected[cp, co] = flip
    try:
        changed = attn(selected)
    finally:
        selected[cp, co] = orig
    assert torch.isfinite(changed).all() and not torch.equal(changed, reference)
