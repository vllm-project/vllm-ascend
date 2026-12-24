# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify R(A(C), B(D)) at odd prefix 1, then continue from R/A/C."""

from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from smoke1_qli_qm5 import PAGE, i32, ops

from vllm_ascend import _C_ascend  # noqa: F401
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.mixed_quant_attention import qsmla, write_attention_cache
from vllm_ascend.ops.triton.compressor.compressor_triton import _cube_core_num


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
    ori, ol = sparse([[0] + [PAGE + j for j in p] for p in paths], 128)
    ci, cl = sparse([[PAGE + j for j in p[::2]] for p in paths], 512)
    starts = i32([0, n])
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
        block_table=i32([[1, 2]]),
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
    return output, pooled


def main():
    torch.manual_seed(7)
    x, score = torch.randn(2, 7, 512, device="npu", dtype=torch.float32).unbind()
    q = torch.randn(6, 64, 512, device="npu", dtype=torch.bfloat16)
    paths = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 4]]
    out, pool = verify(x[:6], score[:6], q[:5], paths)
    for path in paths[-2:]:
        rows = [0] + [i + 1 for i in path]
        ref, latent = verify(x[rows], score[rows], q[path], [list(range(j + 1)) for j in range(3)], True)
        torch.testing.assert_close(out[path], ref, rtol=0.015, atol=0.015)
        torch.testing.assert_close(pool[path][::2], latent[::2])
    x[[3, 5]] *= 100
    score[[3, 5]] += 100
    alt, _ = verify(x[:6], score[:6], q[:5], paths)
    torch.testing.assert_close(out[[0, 1, 3]], alt[[0, 1, 3]], atol=0, rtol=0)
    # Continue with the accepted source rows only, including the new query.
    keep = [0, 1, 2, 4, 6]
    linear = [list(range(i + 1)) for i in range(4)]
    ref, _ = verify(x[keep], score[keep], q[[0, 1, 3, 5]], linear, True)
    nxt, _ = verify(x, score, q, paths + [[0, 1, 3, 5]])
    torch.testing.assert_close(nxt[-1], ref[-1], rtol=0.015, atol=0.015)
    print("PASS packed SWA/CSA, C2 isolation, accepted continuation")


if __name__ == "__main__":
    main()
