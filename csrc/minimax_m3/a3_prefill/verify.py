# SPDX-License-Identifier: Apache-2.0
"""A3 single-device smoke through the shipped submit queue, using the installed CANN operators."""

import argparse
import ctypes as ct
from pathlib import Path

import torch

PAGE, TOPK, PREFIX, SUFFIX, ROWS = 128, 16, 117760, 13312, 16384


def layout(step):
    pos, left = step * ROWS % SUFFIX, ROWS
    batch = []
    while left:
        length = min(SUFFIX - pos, left)
        batch.append((PREFIX + pos, length))
        left -= length
        pos = 0
    batch.sort(key=lambda b: b[1])
    begin, lens = torch.IntTensor(batch).T
    cu = torch.tensor([0, *lens.tolist()], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    ends = begin + lens
    table = torch.zeros((len(batch), 1040), dtype=torch.int32)
    shared = PREFIX // PAGE
    table[:, :shared] = torch.arange(shared)
    pages = shared
    for i, end in enumerate(ends.tolist()):
        count = end // PAGE - shared
        table[i, shared : shared + count] = torch.arange(pages, pages + count)
        pages += count
    # MSA sees one query page at a time. GBSA sees the original 2- or 3-request batch.
    page_ends = torch.cat(
        [
            torch.arange(a // PAGE + 1, b // PAGE + 1, dtype=torch.int32)
            for a, b in zip(begin.tolist(), ends.tolist(), strict=True)
        ]
    )
    owner = torch.arange(len(batch)).repeat_interleave(lens // PAGE)
    split = (torch.arange(0, ROWS + 1, PAGE, dtype=torch.int32), page_ends * PAGE, page_ends - 1, table[owner])
    return cu, ends, table, split, pages


def signature(meta, batch):
    header = meta.flatten()[:16].cpu().tolist()
    if header[:2] != [0x5341534D, 8] or header[3:6] != [20, ROWS, 0] or header[8] != 2:
        raise RuntimeError(f"Unexpected GBSA metadata {header}")
    for flag in (0, 1):
        value = 2166136261
        for i in (batch, 16, 1, PAGE, 1, PAGE, TOPK, ROWS, 1, 0, flag):
            for b in i.to_bytes(4, "little"):
                value = ((value ^ b) * 16777619) & 0xFFFFFFFF
        if header[11] & 0xFFFFFFFF == value:
            return flag
    raise RuntimeError(f"Unexpected GBSA signature {header}")


def rand8(*shape):
    import torch_npu

    x = torch.randn(*shape, PAGE, device="npu", dtype=torch.bfloat16)
    y, s = torch_npu.npu_dynamic_quant(x.view(-1, PAGE))
    return y.view_as(x), torch.where(s > 0, s, 1.0).view(*shape)


def addresses(tensors):
    assert all(t.device.type == "npu" and t.data_ptr() % 32 == 0 for t in tensors)
    return (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))


def same(got, expected, label):
    a, b = got.contiguous().cpu(), expected.contiguous().cpu()
    assert a.shape == b.shape and a.dtype == b.dtype, (label, a.shape, b.shape, a.dtype, b.dtype)
    if a.dtype in (torch.float32, torch.bfloat16):
        bits = torch.int32 if a.dtype == torch.float32 else torch.int16
        a, b = a.view(bits), b.view(bits)
    if not torch.equal(a, b):
        raise AssertionError(f"{label}: {int((a != b).sum())} mismatches")


def check_msa(libs, data, bf16):
    from cann_ops_transformer.ops import msa_index_score, msa_index_score_v2

    cu, seq, table, split, pages = data
    packed, limits, first, pt = split
    pt = pt.masked_fill(torch.arange(1040)[None, :] > first[:, None], 0)
    current = first.repeat_interleave(PAGE)
    visible = torch.arange(1024)[None, :] <= current[:, None]
    packed, limits, first, pt = (x.npu() for x in (packed, limits, first, pt))
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), 1).npu()
    if bf16:
        kernel = libs["bf25"].launch_msa
        op = msa_index_score
        q = torch.randn(ROWS, 1, PAGE, dtype=torch.bfloat16, device="npu")
        k = torch.randn(pages, PAGE, 1, PAGE, dtype=torch.bfloat16, device="npu")
        qs, ks = q, k  # BF16 does not read either scale slot.
        opts = {}
        original = tuple(x.npu() for x in (cu, seq, (seq - cu.diff()) // PAGE, table))
    else:
        kernel = libs["cursor"].launch_msa
        op = msa_index_score_v2
        q, qs = rand8(ROWS, 1)
        k, ks = rand8(pages, PAGE, 1)
        ks = ks.transpose(1, 2)
        opts = dict(query_scale=qs, key_scale=ks)
        original = packed, limits, first, pt

    def native(metadata, **kwargs):
        offsets, ends, start, blocks = metadata
        out = op(
            q,
            k,
            start,
            block_table=blocks,
            atten_mask=mask,
            actual_seq_qlen=offsets,
            actual_seq_klen=ends,
            layout_key="BBND",
            sparse_mode=3,
            init_blocks=0,
            local_blocks=1,
            **opts,
            **kwargs,
        )
        return out[0] if isinstance(out, tuple) else out

    scores = torch.empty((ROWS, 1040), dtype=torch.float32, device="npu")
    scratch = torch.empty(64 << 20, dtype=torch.uint8, device="npu")
    counts = scratch[-4 * ROWS :].view(torch.int32).view(1, ROWS)
    for ties in (False, True):
        if ties:
            q.zero_()
        expected = native(original, return_choice=1, topk=TOPK)
        raw = native((packed, limits, first, pt))[0]
        assert raw.dtype == torch.float32 and raw.shape[0] == ROWS and raw.shape[1] >= 1024
        ids = torch.full((1, ROWS, TOPK), -1, dtype=torch.int32, device="npu")
        counts.zero_()
        scores.fill_(float("nan"))
        tensors = (q, k, qs, ks, pt, packed, limits, first, scores, ids, scratch)
        assert all(x.is_contiguous() for x in tensors)
        libs["submit"].submit_m(kernel, torch.npu.current_stream().npu_stream, addresses(tensors), 2)
        torch.npu.synchronize()
        same(ids, expected, "ordered page IDs")
        same(counts, torch.full_like(counts, TOPK), "page counts")
        same(scores.cpu()[:, :1024][visible], raw.cpu()[:, :1024][visible], "visible FP32 scores")
        if not ties:
            selected = ids
    return selected


def check_gbsa(libs, data, idx):
    from cann_ops_transformer.ops import generic_block_sparse_attention as gbsa
    from cann_ops_transformer.ops import generic_block_sparse_attention_metadata as schedule

    cu, seq, table, _, pages = data
    q, qs = rand8(ROWS, 16)
    k, ks = rand8(pages, PAGE, 1)
    v = torch.randn(pages, PAGE, 1, PAGE, device="npu", dtype=torch.bfloat16)
    vs = v.float().abs().amax((0, 1)).clamp_min(1e-6) / 127
    vi = (v.float() / vs).round().clamp(-127, 127).to(torch.int8)
    ps = torch.full((1,), 127.0, device="npu")
    del v
    cache = torch.empty((pages, 33280), dtype=torch.int8, device="npu")
    k = cache[:, :16384].view_as(k).copy_(k)
    vi = cache[:, 16384:32768].view_as(vi).copy_(vi)
    ks = cache[:, 32768:].view(torch.float32).view(pages, 1, PAGE).copy_(ks.transpose(1, 2))
    assert (k.stride(0), vi.stride(0), ks.stride(0)) == (33280, 33280, 8320)
    maxlen = int(cu.diff().max())
    batch, width = table.shape
    cu, seq, table = cu.long().npu(), seq.npu(), table.npu()
    count = torch.full((1, ROWS), TOPK, dtype=torch.int32, device="npu")
    opts = dict(
        cu_seqlens_q=cu,
        seqused_kv=seq,
        layout_q="TND",
        layout_kv="PA_BBND",
        mask_mode=1,
        quant_mode=7,
        softmax_precision=0,
    )
    meta = schedule(idx, count, 16, 1, PAGE, [1, PAGE], max_seqlen_q=maxlen, **opts)
    flag = signature(meta, batch)

    def native():
        return gbsa(
            q,
            k,
            vi,
            idx,
            count,
            [1, PAGE],
            metadata=meta,
            block_table=table,
            softmax_scale=PAGE**-0.5,
            return_softmax_lse=False,
            attention_out_dtype=torch.bfloat16,
            q_dequant_scale=qs,
            k_dequant_scale=ks,
            v_dequant_scale=vs,
            p_quant_scale=ps,
            **opts,
        )[0]

    ref = native()
    out = torch.full_like(ref, float("nan"))
    scratch = torch.empty(16 << 20, dtype=torch.uint8, device="npu")
    tensors = (q, k, vi, idx, count, meta, cu, seq, table, out, scratch, qs, ks, vs, ps)
    assert idx.shape == (1, ROWS, TOPK) and int(idx.min()) >= 0 and int(idx.max()) < width
    assert cu.dtype == torch.int64 and seq.dtype == idx.dtype == table.dtype == torch.int32
    assert ref.isfinite().all() and ref.dtype == torch.bfloat16 and ref.numel() == q.numel()
    assert all(t.device == q.device and t.data_ptr() % 32 == 0 for t in tensors)
    assert all(t.is_contiguous() for i, t in enumerate(tensors) if i not in (1, 2, 12))
    libs["submit"].submit_g(
        libs["m31_gbsa_padded"].m31_launch,
        torch.npu.current_stream().npu_stream,
        addresses(tensors),
        batch,
        width,
        flag,
    )
    torch.npu.synchronize()
    same(out, ref, "GBSA BF16 output")


def load(directory):
    names = ("cursor", "bf25", "m31_gbsa_padded", "fc3", "fc8", "submit")
    libs = {k: ct.CDLL(str((directory / (k + ".so")).resolve()), mode=ct.RTLD_LOCAL) for k in names}
    ptr = ct.c_void_p
    q = libs["submit"]
    q.submit_m.argtypes = [ptr, ptr, ct.POINTER(ptr), ct.c_uint32]
    q.submit_g.argtypes = [ptr, ptr, ct.POINTER(ptr), ct.c_uint32, ct.c_uint32, ct.c_uint32]
    q.submit_m.restype = q.submit_g.restype = None
    # Real MegaMoE execution requires the EP4 symmetric memory context.
    for kind in ("fc3", "fc8"):
        assert libs[kind].m31_fc3 and libs[kind].m31_info
    assert q.submit_f and q.submit_i
    return libs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("."))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--steps", type=int, nargs="+", choices=range(13), default=[0, 4])
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cpu:
        for i in range(13):
            cu, seq, table, (packed, limits, first, pt), pages = layout(i)
            assert (packed.diff() == PAGE).all() and int(packed[-1]) == ROWS
            assert (limits == (first + 1) * PAGE).all() and int(first.min()) >= 16 and int(first.max()) == 1023
            assert pt.shape == (128, 1040) and int(pt.min()) >= 0 and int(pt.max()) < pages
            assert torch.equal(table.repeat_interleave(cu.diff() // PAGE, dim=0), pt)
        print("PASS CPU page mappings (13 steps)")
        raise SystemExit()
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    torch.manual_seed(173)
    libs = load(args.directory)
    print("PASS six libraries loaded; MegaMoE symbols only", flush=True)
    for step in args.steps:
        data = layout(step)
        chosen = check_msa(libs, data, False)
        check_msa(libs, data, True)
        check_gbsa(libs, data, chosen)
        print(f"PASS step {step}: C8 and BF16 MSA, GBSA, queue", flush=True)
