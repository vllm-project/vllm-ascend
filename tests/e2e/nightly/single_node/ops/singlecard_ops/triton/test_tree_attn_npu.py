# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card NPU exactness and ACL-graph tests for Split-KV tree attention and paged KV commit."""

import pytest
import torch
import torch.nn.functional as F

torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("no NPU available", allow_module_level=True)

from vllm_ascend.ops.triton.spec_decode.tree_attn_merge import (  # noqa: E402
    build_tree_attn_mask,
    split_kv_tree_attn_fused,
)
from vllm_ascend.ops.triton.spec_decode.tree_kv_commit import tree_commit_kv_cache  # noqa: E402
from vllm_ascend.worker.v2.spec_decode.tree import (  # noqa: E402
    D_MAX,
    chain,
    comb_tree,
    top2_then_chains,
)

# Qwen3.8-27B full-attention geometry
NUM_HEADS = 24
NUM_KV_HEADS = 4
HEAD_DIM = 256
BLOCK_SIZE = 128
DEV = "npu"


def _make_paged_kv(batch: int, prefix_len: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    blocks_per_req = (prefix_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = batch * blocks_per_req + 4
    k_prefix = torch.randn(batch, prefix_len, NUM_KV_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    v_prefix = torch.randn(batch, prefix_len, NUM_KV_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16)
    k_cache = torch.zeros(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    v_cache = torch.zeros(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    block_table = torch.zeros(batch, blocks_per_req, dtype=torch.int32)
    next_blk = 1
    for b in range(batch):
        for blk_idx in range(blocks_per_req):
            phys = next_blk
            next_blk += 1
            block_table[b, blk_idx] = phys
            start = blk_idx * BLOCK_SIZE
            end = min(start + BLOCK_SIZE, prefix_len)
            k_cache[phys, : end - start] = k_prefix[b, start:end]
            v_cache[phys, : end - start] = v_prefix[b, start:end]
    return (
        k_prefix.to(DEV),
        v_prefix.to(DEV),
        k_cache.to(DEV),
        v_cache.to(DEV),
        block_table.to(DEV),
    )


def _reference_tree_attn(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    allow_local: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    gqa = NUM_HEADS // NUM_KV_HEADS
    k_all = torch.cat([k_prefix, k_new], dim=0).float().repeat_interleave(gqa, dim=1)  # [P+Q, H, D]
    v_all = torch.cat([v_prefix, v_new], dim=0).float().repeat_interleave(gqa, dim=1)
    q_f = q.float().transpose(0, 1)  # [H, Q, D]
    k_f = k_all.transpose(0, 1)  # [H, P+Q, D]
    v_f = v_all.transpose(0, 1)  # [H, P+Q, D]
    scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale
    prefix_allow = torch.ones(q.shape[0], k_prefix.shape[0], dtype=torch.bool, device=q.device)
    full_allow = torch.cat([prefix_allow, allow_local], dim=1)
    scores = scores.masked_fill(~full_allow[None, :, :], float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v_f).transpose(0, 1)


def _make_ragged_batch(parents: list[list[int]], prefix_len: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    batch = len(parents)
    lens = [len(p) for p in parents]
    tokens = sum(lens)
    qsl = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
    parent_flat = torch.tensor(sum(parents, []), dtype=torch.int32)
    mask_bool = build_tree_attn_mask(parent_flat, qsl)
    q = torch.randn(tokens, NUM_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16).to(DEV)
    k_new = torch.randn(tokens, NUM_KV_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16).to(DEV)
    v_new = torch.randn(tokens, NUM_KV_HEADS, HEAD_DIM, generator=g, dtype=torch.bfloat16).to(DEV)
    k_prefix, v_prefix, k_cache, v_cache, block_table = _make_paged_kv(batch, prefix_len, seed=seed)
    k_cache_3d = k_cache.view(k_cache.shape[0], k_cache.shape[1], -1)
    v_cache_3d = v_cache.view(v_cache.shape[0], v_cache.shape[1], -1)
    return (
        q,
        k_new,
        v_new,
        k_prefix,
        v_prefix,
        k_cache_3d,
        v_cache_3d,
        block_table,
        qsl[1:].tolist(),
        [prefix_len] * batch,
        qsl.to(DEV),
        mask_bool.to(torch.int8).to(DEV),
        mask_bool.to(DEV),
    )


@torch.inference_mode()
def test_split_kv_tree_attn_ragged_mixed_and_acl_graph():
    prefix_len = 512
    scale = HEAD_DIM**-0.5
    asym8 = [-1, 0, 1, 2, 3, 4, 0, 6]
    parents = [comb_tree(5, (3, 3, 2, 2)), chain(6), asym8, top2_then_chains(), chain(1)]
    (
        q,
        k_new,
        v_new,
        k_prefix,
        v_prefix,
        k_cache_3d,
        v_cache_3d,
        block_table,
        actual_seq_q,
        actual_seq_kv,
        qsl,
        mask_i8,
        mask_bool,
    ) = _make_ragged_batch(parents, prefix_len, seed=101)

    got = split_kv_tree_attn_fused(
        q,
        k_new,
        v_new,
        k_cache_3d,
        v_cache_3d,
        block_table,
        actual_seq_q,
        actual_seq_kv,
        qsl,
        mask_i8,
        BLOCK_SIZE,
        scale,
    )
    torch.npu.synchronize()

    bos = 0
    for b, p in enumerate(parents):
        n = len(p)
        allow_local = mask_bool[bos : bos + n, :n]
        ref = _reference_tree_attn(
            q[bos : bos + n],
            k_prefix[b],
            v_prefix[b],
            k_new[bos : bos + n],
            v_new[bos : bos + n],
            allow_local,
            scale,
        )
        max_err = (got[bos : bos + n].float() - ref).abs().max().item()
        assert max_err < 2.5e-2, f"req {b} (len {n}) max_err={max_err}"
        bos += n

    # Verify ACL graph capture/replay matches eager output bit-for-bit.
    out_graph = torch.empty_like(q)
    for _ in range(3):
        split_kv_tree_attn_fused(
            q,
            k_new,
            v_new,
            k_cache_3d,
            v_cache_3d,
            block_table,
            actual_seq_q,
            actual_seq_kv,
            qsl,
            mask_i8,
            BLOCK_SIZE,
            scale,
            out=out_graph,
        )
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        split_kv_tree_attn_fused(
            q,
            k_new,
            v_new,
            k_cache_3d,
            v_cache_3d,
            block_table,
            actual_seq_q,
            actual_seq_kv,
            qsl,
            mask_i8,
            BLOCK_SIZE,
            scale,
            out=out_graph,
        )
    torch.npu.synchronize()
    out_graph.zero_()
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(out_graph.cpu(), got.cpu())


@torch.inference_mode()
def test_tree_commit_kv_cache_cross_block_and_ragged():
    parents = [top2_then_chains(), chain(6), top2_then_chains()]
    batch = len(parents)
    lens = [len(p) for p in parents]
    qsl = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=DEV)
    tokens = sum(lens)

    # Req 0 crosses paged block boundary (pos 126..129); req 2 accepts 0 tokens (skipped).
    prefix_lens = torch.tensor([126, 5, 250], dtype=torch.int32, device=DEV)
    paths = [[0, 6, 7, 8], [0, 1], []]
    acc = torch.full((batch, D_MAX), -1, dtype=torch.int32, device=DEV)
    n_acc = torch.tensor([len(p) for p in paths], dtype=torch.int32, device=DEV)
    for b, p in enumerate(paths):
        if p:
            acc[b, : len(p)] = torch.tensor(p, dtype=torch.int32, device=DEV)

    block_table = torch.tensor([[3, 7, 11], [2, 9, 0], [5, 8, 12]], dtype=torch.int32, device=DEV)
    num_blocks = 16
    layers = 4
    k_srcs = [torch.randn(tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=DEV) for _ in range(layers)]
    v_srcs = [torch.randn(tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=DEV) for _ in range(layers)]
    k_caches = [
        torch.zeros(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=DEV)
        for _ in range(layers)
    ]
    v_caches = [
        torch.zeros(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=DEV)
        for _ in range(layers)
    ]
    tree_commit_kv_cache(
        k_srcs[0],
        k_caches[0],
        torch.tensor([t.data_ptr() for t in k_srcs], dtype=torch.int64, device=DEV),
        torch.tensor([t.data_ptr() for t in v_srcs], dtype=torch.int64, device=DEV),
        torch.tensor([t.data_ptr() for t in k_caches], dtype=torch.int64, device=DEV),
        torch.tensor([t.data_ptr() for t in v_caches], dtype=torch.int64, device=DEV),
        qsl,
        acc,
        n_acc,
        prefix_lens,
        block_table,
    )
    torch.npu.synchronize()

    qsl_cpu = qsl.cpu().tolist()
    bt_cpu = block_table.cpu().tolist()
    pl_cpu = prefix_lens.cpu().tolist()
    for layer_idx in range(layers):
        for b, p in enumerate(paths):
            for step, pos in enumerate(p):
                kv_pos = pl_cpu[b] + step
                phys_blk = bt_cpu[b][kv_pos // BLOCK_SIZE]
                off = kv_pos % BLOCK_SIZE
                assert torch.equal(k_caches[layer_idx][phys_blk, off].cpu(), k_srcs[layer_idx][qsl_cpu[b] + pos].cpu())
                assert torch.equal(v_caches[layer_idx][phys_blk, off].cpu(), v_srcs[layer_idx][qsl_cpu[b] + pos].cpu())
