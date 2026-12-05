# SPDX-License-Identifier: Apache-2.0
"""Single-device component validation for a prebuilt fused ChunkGDN bundle."""

import argparse
import json
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.tilelang.gdn.compiler import load_specification
from vllm_ascend.ops.tilelang.gdn.runtime import get_runtime


def inputs(lengths, layout="bnsd", seed=73, hv=24):
    torch.manual_seed(seed)
    nt, ns = sum(lengths), len(lengths)
    if layout == "bnsd":
        parent = torch.randn(1, 16 + hv, nt, 128, device="npu", dtype=torch.bfloat16)
        q, k, v = (x.transpose(1, 2) for x in [parent[:, :8], parent[:, 8:16], parent[:, 16:]])
    else:
        parent = torch.randn(nt, (16 + 2 * hv) * 128, device="npu", dtype=torch.bfloat16)
        q = parent[:, :1024].view(1, nt, 8, 128)
        k = parent[:, 1024:2048].view(1, nt, 8, 128)
        v = parent[:, 2048 : (16 + hv) * 128].view(1, nt, hv, 128)
    g = -torch.rand(1, nt, hv, device="npu") * 0.05
    beta = torch.rand(1, nt, hv, device="npu", dtype=torch.bfloat16)
    state = torch.randn(ns, hv, 128, 128, device="npu") * 0.1
    zparent = torch.randn(nt, (16 + 2 * hv) * 128, device="npu", dtype=torch.bfloat16)
    z = zparent[:, (16 + hv) * 128 :].view(nt, hv, 128)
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
    if not keep:
        return v.clone(), s.clone()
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


def norm(o, z, w, activation="sigmoid"):
    x = o.float()
    gate = z.float()
    gate = torch.nn.functional.silu(gate) if activation == "silu" else torch.sigmoid(gate)
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float() * gate).bfloat16()


def compare(actual, expected, state=False):
    # Locked by CONSENSUS.md. Full-chain gates are independent of component gates.
    rtol, atol, cap = (2**-10, 2**-16, 0.01) if state else (2**-6, 2**-6, 1.0)
    actual, expected = actual.float(), expected.float()
    finite = bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
    error = (actual - expected).abs()
    fraction = float((error <= atol + rtol * expected.abs()).float().mean()) if error.numel() else 1.0
    maximum = float(error.max()) if error.numel() else 0.0
    relative = error / expected.abs().clamp_min(torch.finfo(torch.float32).tiny)

    def worst_coordinate(values):
        if not values.numel():
            return None
        flat = int(values.reshape(-1).argmax())
        coordinate = []
        for size in reversed(values.shape):
            coordinate.append(flat % size)
            flat //= size
        return list(reversed(coordinate))

    return dict(
        max_abs_coordinate=worst_coordinate(error),
        max_relative=float(relative.max()) if relative.numel() else 0.0,
        max_relative_coordinate=worst_coordinate(relative),
        relative_denominator_floor=torch.finfo(torch.float32).tiny,
        passed=finite and fraction >= 0.99 and maximum <= cap,
        finite=finite,
        close_fraction=fraction,
        max_abs=maximum,
        rtol=rtol,
        atol=atol,
        max_abs_limit=cap,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    from pathlib import Path

    spec = load_specification(args.artifact_dir)
    torch.npu.set_device(args.device)
    core, fused = (get_runtime(post, args.artifact_dir) for post in (False, True))
    rows = []
    cases = [
        ([0, 0], "token"),
        ([1], "token"),
        ([63, 64, 65], "token"),
        ([17, 0, 31, 33, 65], "token"),
        ([8192], "bnsd"),
        ([1024] * 8, "bnsd"),
        ([64] * 128, "token"),
    ]
    if spec.max_tokens >= 16384:
        cases.extend([([16384], "token"), ([65] * 127 + [8129], "token")])
    try:
        for lengths, layout in cases:
            xs = inputs(lengths, layout, hv=spec.value_heads)
            q, k, v, g, b, s, z, w, m = xs
            # Include large positive/negative gates in the same full-chain check.
            if z.numel():
                z[0, 0, :6] = torch.tensor([-100, -20, -1, 1, 20, 100], device=z.device, dtype=z.dtype)
            before = s.clone()
            ref, rs = baseline(xs)
            out, state = core(q, k, v, g, b, s, 128**-0.5, m)
            out, state = out.clone(), state.clone()
            normalized, ns = fused(q, k, v, g, b, s, 128**-0.5, m, z=z, weight=w)
            row = dict(
                lengths=lengths,
                layout=layout,
                core=compare(out, ref),
                state=compare(state, rs, True),
                same_core_norm=compare(normalized, norm(out, z.unsqueeze(0), w, spec.activation)),
                full_chain=compare(normalized, norm(ref, z.unsqueeze(0), w, spec.activation)),
                norm_state_exact=bool(torch.equal(ns, state)),
                input_state_unchanged=bool(torch.equal(s, before)),
            )
            # Dense output has a protected trailing row; writes must respect valid tokens.
            nt = sum(lengths)
            dense = torch.full((nt + 1, spec.value_heads, 128), 7, dtype=v.dtype, device=v.device)
            fused(q, k, v, g, b, s, 128**-0.5, m, output=dense[:nt], z=z, weight=w)
            row["tail_unchanged"] = bool(torch.all(dense[-1] == 7))
            row["direct_output"] = compare(dense[:nt].unsqueeze(0), norm(ref, z.unsqueeze(0), w, spec.activation))
            rows.append(row)
            print(json.dumps(row), flush=True)
        # Continued state and concurrent streams use independent storage and waits.
        xs = inputs([65], "token", hv=spec.value_heads)
        q, k, v, g, b, s, z, w, m = xs
        _, reference_state = baseline(xs)
        _, actual_state = core(q, k, v, g, b, s, 128**-0.5, m)
        actual_state = actual_state.clone()
        ref2, rs2 = baseline((q, k, v, g, b, reference_state, z, w, m))
        out2, state2 = core(q, k, v, g, b, actual_state, 128**-0.5, m)
        rows.append(dict(case="continued_state", core=compare(out2, ref2), state=compare(state2, rs2, True)))
        parent = torch.npu.current_stream()
        outputs = []
        for stream in [torch.npu.Stream(), torch.npu.Stream()]:
            stream.wait_stream(parent)
            with torch.npu.stream(stream):
                result, state = fused(q, k, v, g, b, s, 128**-0.5, m, z=z, weight=w)
                outputs.append((result.clone(), state.clone()))
        torch.npu.synchronize()
        rows.append(
            dict(
                case="two_streams",
                output_exact=bool(torch.equal(outputs[0][0], outputs[1][0])),
                state_exact=bool(torch.equal(outputs[0][1], outputs[1][1])),
            )
        )
    finally:
        Path(args.output_json).write_text(json.dumps(dict(scope="G1, not model accuracy", rows=rows), indent=2))
    passed = all(
        value.get("passed", True) if isinstance(value, dict) else value
        for row in rows
        for key, value in row.items()
        if isinstance(value, (dict, bool))
    )
    if not passed:
        raise SystemExit("G1 numerical gate failed; inspect output JSON before service experiments")


if __name__ == "__main__":
    main()
