# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single-card NPU exactness tests for GDN tree verify, conv1d, and commit Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("no NPU available", allow_module_level=True)

from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import gdn_recoverssm_commit  # noqa: E402
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify  # noqa: E402
from vllm_ascend.ops.triton.gdn.gdn_tree_commit import gdn_tree_commit  # noqa: E402
from vllm_ascend.ops.triton.gdn.gdn_tree_verify import gdn_tree_verify  # noqa: E402
from vllm_ascend.ops.triton.mamba.gdn_tree_conv1d import (  # noqa: E402
    gdn_tree_conv1d,
    tree_compact_conv_state,
)
from vllm_ascend.worker.v2.spec_decode.tree import (  # noqa: E402
    D_MAX,
    T_MAX,
    ancestor_table,
    chain,
    comb_tree,
    top2_then_chains,
)

HK, HV, K, V = 8, 16, 128, 128
CONV_W = 4
DEV = "npu"


def _qsl(parents: list[list[int]]) -> torch.Tensor:
    lens = [len(p) for p in parents]
    return torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)


def _make_gdn_batch(parents: list[list[int]], seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    lens = [len(p) for p in parents]
    tokens = sum(lens)
    rows = len(parents)
    inp = dict(
        A_log=torch.randn(HV, generator=g) * 0.5,
        a=torch.randn(tokens, HV, generator=g).bfloat16(),
        b=torch.randn(tokens, HV, generator=g).bfloat16(),
        dt_bias=torch.randn(HV, generator=g) * 0.1,
        q=torch.randn(1, tokens, HK, K, generator=g).bfloat16(),
        k=torch.randn(1, tokens, HK, K, generator=g).bfloat16(),
        v=torch.randn(1, tokens, HV, V, generator=g).bfloat16(),
    )
    checkpoint = torch.randn(rows + 1, HV, V, K, generator=g) * 0.1
    meta = dict(
        query_start_loc=_qsl(parents),
        state_indices=torch.arange(1, rows + 1, dtype=torch.int32),
        parent=torch.tensor(sum(parents, []), dtype=torch.int32),
    )
    return inp, checkpoint, meta


def _tree_conv1d_ref(
    x: torch.Tensor,
    hist: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    parent: torch.Tensor,
    qsl: torch.Tensor,
) -> torch.Tensor:
    width = weight.shape[0]
    ancestors, depth = ancestor_table(parent, qsl, max_depth=D_MAX)
    out = torch.empty_like(x)
    qsl_list = qsl.tolist()
    for b in range(len(qsl_list) - 1):
        bos, eos = qsl_list[b], qsl_list[b + 1]
        for i in range(eos - bos):
            tok = bos + i
            d_i = int(depth[tok])
            acc = bias.clone()
            for w in range(width):
                lag = (width - 1) - w
                if d_i >= lag:
                    val = x[bos + int(ancestors[tok, d_i - lag])]
                else:
                    val = hist[b, (width - 1) + (d_i - lag)]
                acc = acc + weight[w] * val
            out[tok] = F.silu(acc)
    return out


def _conv_hist_after_accept_ref(
    hist: torch.Tensor,
    x: torch.Tensor,
    accepted_pos: torch.Tensor,
    commit_lens: torch.Tensor,
    qsl: torch.Tensor,
) -> torch.Tensor:
    hist_len = hist.shape[1]
    out = torch.empty_like(hist)
    qsl_list = qsl.tolist()
    for b in range(hist.shape[0]):
        bos = qsl_list[b]
        commit_len = int(commit_lens[b])
        for h in range(hist_len):
            step = commit_len + h - hist_len
            if step < 0:
                out[b, h] = hist[b, hist_len + step]
            else:
                out[b, h] = x[bos + int(accepted_pos[b, step])]
    return out


@torch.inference_mode()
def test_gdn_tree_verify_chain_and_deep_branches_bit_exact():
    # 1. Plain chains match upstream RecoverSSM verify bit-for-bit.
    parents = [chain(6), chain(3), chain(1), chain(6)]
    inp, ck, meta = _make_gdn_batch(parents, seed=0)
    ck_t, ck_u = ck.to(DEV), ck.to(DEV)
    rep_t = torch.full((len(parents) + 1, HV, T_MAX, V + K + 1), float("nan"), device=DEV)
    rep_u = torch.full_like(rep_t, float("nan"))
    inp_d = {k: v.to(DEV) for k, v in inp.items()}
    qsl_d = meta["query_start_loc"].to(DEV)
    si_d = meta["state_indices"].to(DEV)

    out_t = gdn_tree_verify(
        **inp_d,
        checkpoint_state=ck_t,
        replay_cache=rep_t,
        query_start_loc=qsl_d,
        state_indices=si_d,
        parent=meta["parent"].to(DEV),
        spec_query_len=T_MAX,
    )
    out_u = gdn_recoverssm_verify(
        **inp_d,
        checkpoint_state=ck_u,
        replay_cache=rep_u,
        query_start_loc=qsl_d,
        state_indices=si_d,
        spec_query_len=T_MAX,
    )
    torch.npu.synchronize()
    assert torch.equal(out_t.cpu(), out_u.cpu())
    assert torch.equal(ck_t.cpu(), ck)
    for r, p in enumerate(parents):
        assert torch.equal(rep_t[r + 1, :, : len(p)].cpu(), rep_u[r + 1, :, : len(p)].cpu())

    # 2. Comb-16 + deep multi-level forks match running each root-to-node path via RecoverSSM bit-exact.
    deep_parents = [comb_tree(5, (3, 3, 2, 2)), [-1, 0, 1, 2, 2, 4, 1], top2_then_chains()]
    inp2, ck2, meta2 = _make_gdn_batch(deep_parents, seed=2)
    ck2_d = ck2.to(DEV)
    rep2_d = torch.full((len(deep_parents) + 1, HV, T_MAX, V + K + 1), float("nan"), device=DEV)
    inp2_d = {k: v.to(DEV) for k, v in inp2.items()}
    ancestors2, depth2 = ancestor_table(meta2["parent"], meta2["query_start_loc"], max_depth=D_MAX)
    out2 = gdn_tree_verify(
        **inp2_d,
        checkpoint_state=ck2_d,
        replay_cache=rep2_d,
        query_start_loc=meta2["query_start_loc"].to(DEV),
        state_indices=meta2["state_indices"].to(DEV),
        parent=meta2["parent"].to(DEV),
        spec_query_len=T_MAX,
        ancestors=ancestors2.to(DEV),
        depth=depth2.to(DEV),
        validate=False,
    )
    torch.npu.synchronize()
    bos = 0
    for r, p in enumerate(deep_parents):
        for t in range(len(p)):
            path = ancestors2[bos + t, : int(depth2[bos + t]) + 1].tolist()
            g_idx = [bos + j for j in path]
            sub = {
                k: (val[:, g_idx] if k in ("q", "k", "v") else val[g_idx]) if k in ("a", "b", "q", "k", "v") else val
                for k, val in inp2.items()
            }
            ck_one = torch.stack([ck2[0], ck2[r + 1]]).to(DEV)
            rep_one = torch.full((2, HV, T_MAX, V + K + 1), float("nan"), device=DEV)
            out_one = gdn_recoverssm_verify(
                **{k: val.to(DEV) for k, val in sub.items()},
                checkpoint_state=ck_one,
                replay_cache=rep_one,
                query_start_loc=torch.tensor([0, len(g_idx)], dtype=torch.int32, device=DEV),
                state_indices=torch.tensor([1], dtype=torch.int32, device=DEV),
                spec_query_len=T_MAX,
            )
            torch.npu.synchronize()
            assert torch.equal(out2[0, bos + t].cpu(), out_one[0, -1].cpu())
            assert torch.equal(rep2_d[r + 1, :, t].cpu(), rep_one[1, :, len(g_idx) - 1].cpu())
        bos += len(p)


@torch.inference_mode()
def test_gdn_tree_conv1d_and_commit_align_mode_exact():
    # Part A: Tree conv1d verify + in-place multi-layer compaction.
    parents = [top2_then_chains(), chain(6), [-1, 0, 1, 2, 2, 4, 1], chain(1)]
    batch = len(parents)
    qsl_cpu = _qsl(parents)
    tokens = int(qsl_cpu[-1])
    parent_cpu = torch.tensor(sum(parents, []), dtype=torch.int32)
    ancestors_cpu, depth_cpu = ancestor_table(parent_cpu, qsl_cpu, max_depth=D_MAX)

    g = torch.Generator().manual_seed(11)
    dim = 512
    x_cpu = torch.randn(tokens, dim, generator=g, dtype=torch.bfloat16)
    hist_cpu = torch.randn(batch, CONV_W - 1, dim, generator=g, dtype=torch.bfloat16)
    w_cpu = torch.randn(CONV_W, dim, generator=g, dtype=torch.bfloat16)
    b_cpu = torch.randn(dim, generator=g, dtype=torch.bfloat16)
    ref_out = _tree_conv1d_ref(x_cpu.float(), hist_cpu.float(), w_cpu.float(), b_cpu.float(), parent_cpu, qsl_cpu)

    state_len = (CONV_W - 1) + (T_MAX - 1)
    conv_state = torch.zeros(batch + 1, state_len, dim, dtype=torch.bfloat16, device=DEV)
    conv_state[1:, : CONV_W - 1] = hist_cpu.to(DEV)
    si = torch.arange(1, batch + 1, dtype=torch.int32, device=DEV)
    out_npu = gdn_tree_conv1d(
        x_cpu.to(DEV),
        conv_state,
        w_cpu.to(DEV),
        conv_state_indices=si,
        query_start_loc=qsl_cpu.to(DEV),
        max_query_len=T_MAX,
        bias=b_cpu.to(DEV),
        activation="silu",
        ancestors=ancestors_cpu.to(DEV),
        depth=depth_cpu.to(DEV),
        validate=False,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(out_npu.cpu().float(), ref_out, atol=2.5e-2, rtol=1.5e-2)

    paths = [[0, 6, 7, 8], [0, 1], [0, 1, 2, 4, 5], [0]]
    acc_cpu = torch.full((batch, D_MAX), -1, dtype=torch.int32)
    lens_cpu = torch.tensor([len(p) for p in paths], dtype=torch.int32)
    for r, p in enumerate(paths):
        acc_cpu[r, : len(p)] = torch.tensor(p, dtype=torch.int32)
    ref_hist = _conv_hist_after_accept_ref(hist_cpu, x_cpu, acc_cpu, lens_cpu, qsl_cpu)

    zeros = torch.zeros_like(si)
    tree_compact_conv_state(
        conv_state,
        torch.tensor([conv_state.data_ptr()], dtype=torch.int64, device=DEV),
        torch.tensor([conv_state.stride(0)], dtype=torch.int64, device=DEV),
        torch.tensor([conv_state.stride(2)], dtype=torch.int64, device=DEV),
        torch.tensor([conv_state.stride(1)], dtype=torch.int64, device=DEV),
        si,
        acc_cpu.to(DEV),
        lens_cpu.to(DEV),
        si.clone(),
        zeros,
        zeros,
        conv_history_len=CONV_W - 1,
        align_mode=False,
    )
    torch.npu.synchronize()
    assert torch.equal(conv_state[1:, : CONV_W - 1].cpu(), ref_hist)

    # Part B: Single-launch multi-layer GDN tree commit with align_mode=True and batch-indexed replay_indices.
    commit_parents = [top2_then_chains(), [-1, 0, 1, 2, 2, 4, 1], chain(6)]
    cb = len(commit_parents)
    inp, ck_base, meta = _make_gdn_batch(commit_parents, seed=77)
    ck_init = torch.cat([ck_base, ck_base[1:]], dim=0).to(DEV)  # extra blocks for boundary checkpoints
    ck_layers = [ck_init.clone(), ck_init.clone()]
    rep_layers = [torch.zeros(cb + 1, HV, T_MAX, V + K + 1, device=DEV) for _ in range(2)]
    inp_d = {k: val.to(DEV) for k, val in inp.items()}
    si_c = torch.arange(1, cb + 1, dtype=torch.int32, device=DEV)
    ancestors_c, depth_c = ancestor_table(meta["parent"], meta["query_start_loc"], max_depth=D_MAX)
    for layer_idx in range(2):
        gdn_tree_verify(
            **inp_d,
            checkpoint_state=ck_layers[layer_idx],
            replay_cache=rep_layers[layer_idx],
            query_start_loc=meta["query_start_loc"].to(DEV),
            state_indices=si_c,
            replay_indices=si_c,
            parent=meta["parent"].to(DEV),
            spec_query_len=T_MAX,
            ancestors=ancestors_c.to(DEV),
            depth=depth_c.to(DEV),
            validate=False,
        )

    c_paths = [[0, 6, 7, 8], [0, 1, 2, 4, 5], [0, 1, 2]]
    bnd_lens = [2, 3, 0]
    acc_d = torch.full((cb, D_MAX), -1, dtype=torch.int32, device=DEV)
    commit_lens_d = torch.tensor([len(p) for p in c_paths], dtype=torch.int32, device=DEV)
    for r, p in enumerate(c_paths):
        acc_d[r, : len(p)] = torch.tensor(p, dtype=torch.int32, device=DEV)
    bnd_idx = torch.tensor([cb + 1, cb + 2, 0], dtype=torch.int32, device=DEV)
    bnd_rec_lens = torch.tensor(bnd_lens, dtype=torch.int32, device=DEV)
    table = torch.tensor(
        [
            [[ck_layers[0].data_ptr(), ck_layers[1].data_ptr()], [ck_layers[0].stride(0), ck_layers[1].stride(0)]],
            [[rep_layers[0].data_ptr(), rep_layers[1].data_ptr()], [rep_layers[0].stride(0), rep_layers[1].stride(0)]],
        ],
        dtype=torch.int64,
        device=DEV,
    )
    gdn_tree_commit(
        ck_layers[0],
        rep_layers[0],
        table,
        si_c,
        acc_d,
        commit_lens_d,
        si_c.clone(),
        bnd_idx,
        bnd_rec_lens,
        spec_query_len=T_MAX,
        align_mode=True,
        replay_indices=si_c,
    )
    torch.npu.synchronize()

    bos = 0
    for r, (parent, path, blen) in enumerate(zip(commit_parents, c_paths, bnd_lens)):
        g_idx = [bos + j for j in path]
        sub = {
            k: (val[:, g_idx] if k in ("q", "k", "v") else val[g_idx]) if k in ("a", "b", "q", "k", "v") else val
            for k, val in inp.items()
        }
        ck_ref = ck_init.clone()
        rep_ref = torch.zeros(ck_ref.shape[0], HV, T_MAX, V + K + 1, device=DEV)
        si_one = torch.tensor([r + 1], dtype=torch.int32, device=DEV)
        gdn_recoverssm_verify(
            **{k: val.to(DEV) for k, val in sub.items()},
            checkpoint_state=ck_ref,
            replay_cache=rep_ref,
            query_start_loc=torch.tensor([0, len(path)], dtype=torch.int32, device=DEV),
            state_indices=si_one,
            spec_query_len=T_MAX,
        )
        tab_ref = torch.tensor(
            [[[ck_ref.data_ptr()], [ck_ref.stride(0)]], [[rep_ref.data_ptr()], [rep_ref.stride(0)]]],
            dtype=torch.int64,
            device=DEV,
        )
        gdn_recoverssm_commit(
            ck_ref,
            rep_ref,
            tab_ref,
            si_one,
            torch.tensor([len(path)], dtype=torch.int32, device=DEV),
            si_one.clone(),
            torch.tensor([cb + 1 + r if blen > 0 else 0], dtype=torch.int32, device=DEV),
            torch.tensor([blen], dtype=torch.int32, device=DEV),
            spec_query_len=T_MAX,
            align_mode=True,
        )
        torch.npu.synchronize()
        for layer_idx in range(2):
            assert torch.equal(ck_layers[layer_idx][r + 1].cpu(), ck_ref[r + 1].cpu())
            if blen > 0:
                assert torch.equal(ck_layers[layer_idx][cb + 1 + r].cpu(), ck_ref[cb + 1 + r].cpu())
        bos += len(parent)
