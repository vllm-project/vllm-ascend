# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify R(A(C), B(D)) at odd prefix 1, then continue from R/A/C.

Before starting Python, set VENDOR to the installed
vllm_ascend/_cann_ops_custom/vendors/custom_transformer directory and run
    export ASCEND_CUSTOM_OPP_PATH="$VENDOR:${ASCEND_CUSTOM_OPP_PATH:-}"
    export LD_LIBRARY_PATH="$VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
The dynamic loader needs the library path at process startup.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401
from smoke1_qli_qm5 import PAGE, i32, ops

from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.mixed_quant_attention import qsmla, write_attention_cache
from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num
from vllm_ascend.worker.v2.spec_decode.tree.commit import commit_verified, publish_packed
from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import CachePlane


def sparse(paths, width):
    return i32([[path + [-1] * (width - len(path))] for path in paths]), i32([[len(path)] for path in paths])


def verify(x, score, q, paths, serial=False):
    # Row zero is the committed prefix. Each tree row is an independent C2
    # segment. The serial oracle instead runs one contiguous compressor chunk.
    n = len(paths)
    ring = torch.zeros(2, STATE_RING_ROWS, 1, 1024, device="npu", dtype=torch.float32)
    ring[1, 0, 0] = torch.cat((x[0], score[0]))
    before = ring.clone()
    state = SimpleNamespace(
        state_cache=SimpleNamespace(kv_cache=ring),
        _ring_pooled=torch.empty(n, 512, dtype=torch.bfloat16, device="npu"),
        _ring_num_cores=_cube_core_num(),
    )
    pos = [len(path) for path in paths]
    meta = i32([[1], [n], [0], [0], [1]]) if serial else i32([pos, [1] * n, [0] * n, list(range(n)), [1] * n])
    prev = None if serial else torch.cat((x[1:], score[1:]), dim=1)
    parent = None if serial else i32([p[-2] if len(p) > 1 else -1 for p in paths]).long()
    pooled = DeepseekV41Compressor.pool_projected(
        state,
        x[1:],
        score[1:],
        SimpleNamespace(c2_ring_metadata=meta, max_query_len=n if serial else 1),
        prev_rows=prev,
        prev_row_indices=parent,
        normalize=False,
    )
    if not serial:
        assert torch.equal(before, ring)
    win, cmp = (torch.zeros(3, PAGE, 1, width, dtype=torch.uint8, device="npu") for width in (544, 320))
    slots = torch.arange(n, dtype=torch.int64, device="npu") + 2 * PAGE
    write_attention_cache(win, i32([PAGE]).long(), x[:1].bfloat16(), kind="win")
    write_attention_cache(win, slots, x[1:].bfloat16(), kind="win")
    write_attention_cache(cmp, slots, pooled, kind="cmp")
    output = attend(
        q, win, cmp, [[0] + [PAGE + j for j in p] for p in paths], [[PAGE + j for j in p[::2]] for p in paths], [1, 2]
    )
    return output, pooled, (win, cmp, state, prev)


def attend(q, win, cmp, windows, compressed, pages):
    ori, ol = sparse(windows, 128)
    ci, cl = sparse(compressed, 512)
    starts = i32([0, len(windows)])
    task = ops.mixed_quant_sparse_flash_mla_metadata(
        ol,
        cl,
        cu_seqlens_q=starts,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    )
    swa = SimpleNamespace(
        block_table=i32([pages]),
        seq_lens=None,
        ori_sparse_indices=ori,
        ori_topk_length=ol,
        query_start_loc=starts,
        a5_smla_plans={2: task},
    )
    att = SimpleNamespace(block_table=swa.block_table, cache_seq_lens=None, compress_ratio=2)
    output = qsmla(
        q,
        win,
        cmp,
        SimpleNamespace(swa=swa, attention=att),
        ci[:, 0],
        window_size=128,
        sinks=torch.zeros(64, device="npu"),
        softmax_scale=512**-0.5,
        compressed_lengths=cl,
    )
    assert output.isfinite().all()
    return output


def commit_and_continue(buffers, paths, x, score, q):
    win, cmp, state, projected = buffers
    ring = state.state_cache.kv_cache
    # Real history page 1, private page 2. Node 3 is C, whose path skips B.
    table = i32([[1]])
    scratch = SimpleNamespace(req_pages_cpu=(2,), req_lane_offsets_cpu=(0,))
    records = [(CachePlane(cache, table, ratio, PAGE, 2), scratch) for cache, ratio in ((win, 1), (cmp, 2))]
    plan = dict(
        mixed=False,
        n_req=1,
        req_cu=(0, 5),
        query_start_loc=i32([0, 5]),
        prefix=i32([1]),
        start=i32([1] * 5).long(),
        counts=i32([4]),
        max_q=3,
        depths=i32([len(p) - 1 for p in paths]),
        ancestors=i32([p + [0] * (3 - len(p)) for p in paths]),
        records=records,
        rings=[(ring, projected, i32([1]))],
        publish=[publish_packed],
    )
    acceptance = SimpleNamespace(active=i32([1]).bool(), endpoint_node=i32([3]).long())
    # publish_packed dispatches commit_packed_scratch_rows_direct and commit_ring_rows.
    expected_win, expected_cmp, expected_ring = win.clone(), cmp.clone(), ring.clone()
    expected_win[1, 1:4] = win[2, [0, 1, 3]]
    expected_cmp[1, :2] = cmp[2, [0, 3]]
    expected_ring[1, 1:4, 0] = projected[[0, 1, 3]]
    commit_verified(SimpleNamespace(tree_plan=plan), acceptance)
    for actual, expected in ((win, expected_win), (cmp, expected_cmp), (ring, expected_ring)):
        assert torch.equal(actual, expected), "commit changed a rejected or unrelated row"

    # Destroy scratch. Decode position 4, then 5 to force a C2 residual read
    # from the updated ring. Only the committed page is present in the table.
    win[2].zero_()
    cmp[2].zero_()
    outputs = []
    state._ring_pooled = state._ring_pooled[:1]
    for offset, pos in enumerate((4, 5)):
        row = x[offset : offset + 1]
        pooled = DeepseekV41Compressor.pool_projected(
            state,
            row,
            score[offset : offset + 1],
            SimpleNamespace(c2_ring_metadata=i32([[pos], [1], [0], [0], [1]]), max_query_len=1),
            prev_rows=None,
            prev_row_indices=None,
            normalize=False,
        )
        write_attention_cache(win, i32([PAGE + pos]).long(), row.bfloat16(), kind="win")
        if pos % 2:
            write_attention_cache(cmp, i32([PAGE + pos // 2]).long(), pooled, kind="cmp")
        outputs.append(
            attend(q[offset : offset + 1], win, cmp, [list(range(pos + 1))], [list(range((pos + 1) // 2))], [1])
        )
    return torch.cat(outputs), ring


def main():
    vendor = Path(vllm_ascend.__file__).resolve().parent / "_cann_ops_custom/vendors/custom_transformer"
    for name, directory in (("ASCEND_CUSTOM_OPP_PATH", vendor), ("LD_LIBRARY_PATH", vendor / "op_api/lib")):
        if not directory.is_dir() or directory.resolve() not in {
            Path(p).resolve() for p in os.environ.get(name, "").split(os.pathsep) if p
        }:
            raise RuntimeError(f"Add {directory} to {name} before starting Python")
    if not hasattr(torch.ops._C_ascend, "kv_compress_epilog_v2"):
        raise RuntimeError("vllm_ascend_C did not register kv_compress_epilog_v2")
    torch.manual_seed(7)
    x, score = torch.randn(2, 8, 512, device="npu", dtype=torch.float32).unbind()
    q = torch.randn(7, 64, 512, device="npu", dtype=torch.bfloat16)
    paths = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 4]]
    out, pool, original = verify(x[:6], score[:6], q[:5], paths)
    for path in paths[-2:]:
        rows = [0] + [i + 1 for i in path]
        ref, latent, _ = verify(x[rows], score[rows], q[path], [list(range(j + 1)) for j in range(3)], True)
        torch.testing.assert_close(out[path], ref, rtol=0.015, atol=0.015)
        torch.testing.assert_close(pool[path][::2], latent[::2])
    x[[3, 5]] *= 100
    score[[3, 5]] += 100
    alt, _, mutated = verify(x[:6], score[:6], q[:5], paths)
    torch.testing.assert_close(out[[0, 1, 3]], alt[[0, 1, 3]], atol=0, rtol=0)
    keep = [0, 1, 2, 4, 6, 7]
    linear = [list(range(i + 1)) for i in range(5)]
    ref, _, serial = verify(x[keep], score[keep], q[[0, 1, 3, 5, 6]], linear, True)
    continuations = []
    for buffers in (original, mutated):
        nxt, ring = commit_and_continue(buffers, paths, x[6:], score[6:], q[5:])
        assert torch.equal(ring, serial[2].state_cache.kv_cache)
        torch.testing.assert_close(nxt, ref[-2:], rtol=0.015, atol=0.015)
        continuations.append(nxt)
    torch.testing.assert_close(*continuations, rtol=0, atol=0)
    print("PASS packed SWA/CSA, C2 isolation, accepted continuation")


if __name__ == "__main__":
    main()
