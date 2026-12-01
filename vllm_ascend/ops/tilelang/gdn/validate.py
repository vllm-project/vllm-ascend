# SPDX-License-Identifier: Apache-2.0
"""Single-device component validation for a prebuilt fused ChunkGDN bundle."""

import argparse
import json
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from .runtime import get_runtime


def inputs(lengths, layout="bnsd", seed=73):
    torch.manual_seed(seed)
    nt, ns = sum(lengths), len(lengths)
    if layout == "bnsd":
        parent = torch.randn(1, 40, nt, 128, device="npu", dtype=torch.bfloat16)
        q, k, v = (x.transpose(1, 2) for x in [parent[:, :8], parent[:, 8:16], parent[:, 16:]])
    else:
        parent = torch.randn(nt, 8192, device="npu", dtype=torch.bfloat16)
        q = parent[:, :1024].view(1, nt, 8, 128)
        k = parent[:, 1024:2048].view(1, nt, 8, 128)
        v = parent[:, 2048:5120].view(1, nt, 24, 128)
    g = -torch.rand(1, nt, 24, device="npu") * 0.05
    beta = torch.rand(1, nt, 24, device="npu", dtype=torch.bfloat16)
    state = torch.randn(ns, 24, 128, 128, device="npu") * 0.1
    zparent = torch.randn(nt, 8192, device="npu", dtype=torch.bfloat16)
    z = zparent[:, 5120:].view(nt, 24, 128)
    weight = torch.randn(128, device="npu", dtype=torch.bfloat16) * 0.1 + 1
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    return q, k, v, g, beta, state, z, weight, SimpleNamespace(cu_seqlens_host=tuple(cu), head_sharded_pcp=False)


def baseline(xs):
    from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd as fla

    q, k, v, g, b, s, z, w, m = xs
    cu = m.cu_seqlens_host
    keep = [i for i, (a, e) in enumerate(zip(cu, cu[1:])) if e > a]
    original_state = s
    if len(keep) != len(cu) - 1:
        index = torch.tensor(keep, dtype=torch.int64, device=s.device)
        s = s.index_select(0, index)
        cu = tuple([0] + [cu[i + 1] for i in keep])
    indices = tuple(
        x for seq, (a, e) in enumerate(zip(cu, cu[1:])) for c in range((e - a + 63) // 64) for x in (seq, c)
    )
    head = tuple(x.transpose(1, 2) for x in [q, k, v])
    tensors, layout = (
        (head, "BNSD") if all(x.is_contiguous() for x in head) else (tuple(x.contiguous() for x in [q, k, v]), "BSND")
    )
    result = fla(
        *tensors,
        g.contiguous(),
        b.contiguous(),
        initial_state=s,
        output_final_state=True,
        chunk_size=64,
        cu_seqlens=cu,
        chunk_indices=indices,
        scale=128**-0.5,
        layout=layout,
        use_exp2=False,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=True,
    )
    out, state = result[:2]
    if len(keep) != len(m.cu_seqlens_host) - 1:
        restored = original_state.clone()
        restored.index_copy_(0, index, state)
        state = restored
    return out, state


def norm(o, z, w):
    x = o.float()
    gate = z.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float() / (1 + torch.exp(-gate))).bfloat16()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    core, fused = (get_runtime(post, args.artifact_dir) for post in (False, True))
    rows = []
    for lengths, layout in [
        ([1], "token"),
        ([63, 64, 65], "token"),
        ([17, 0, 31, 33, 65], "token"),
        ([8192], "bnsd"),
        ([1024] * 8, "bnsd"),
        ([64] * 128, "token"),
    ]:
        xs = inputs(lengths, layout)
        q, k, v, g, b, s, z, w, m = xs
        before = s.clone()
        ref, rs = baseline(xs)
        out, state = core(q, k, v, g, b, s, 128**-0.5, m)
        out, state = out.clone(), state.clone()
        torch.testing.assert_close(out, ref, rtol=0.02, atol=0.01)
        torch.testing.assert_close(state, rs, rtol=0.02, atol=0.01)
        torch.testing.assert_close(s, before, rtol=0, atol=0)
        normalized, ns = fused(q, k, v, g, b, s, 128**-0.5, m, z=z, weight=w)
        torch.testing.assert_close(normalized, norm(out, z.unsqueeze(0), w), rtol=0.02, atol=0.01)
        torch.testing.assert_close(ns, state, rtol=0, atol=0)
        # Report complete-chain disagreement separately: near-zero values after
        # RMSNorm can amplify small core differences. Never relabel as passing.
        expected = norm(ref, z.unsqueeze(0), w)
        close = torch.isclose(normalized.float(), expected.float(), rtol=0.02, atol=0.01)
        rows.append(
            {
                "lengths": lengths,
                "layout": layout,
                "core_and_state_passed": True,
                "same_core_norm_passed": True,
                "full_FLA_chain_passed": bool(close.all()),
                "full_FLA_chain_mismatches": int((~close).sum()),
            }
        )
    torch.npu.synchronize()
    print(json.dumps({"scope": "component validation, not model accuracy", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
