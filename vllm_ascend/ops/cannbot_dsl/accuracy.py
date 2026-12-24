# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cold-path byte parity gate, shared by offline and opt-in lazy builds."""

import torch
import torch_npu

from . import outputs

ROWS = (16, 7, 43, 1, 32, 64, 65)


def inputs(op, width, rows, seed, limit, eps, *, edges=False):
    # Keep lazy validation independent of the serving generator.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    norm = op == "rmsnorm_mxquant"
    x = torch.randn(rows, width if norm else 2 * width, generator=generator)
    if edges:
        for i, value in enumerate((0.0, 1e-10, limit - 0.03125, limit, limit + 0.0625, 448.0, 1e4)):
            x[:, 32 * i : 32 * i + 32] = value
            x[:, 32 * i : 32 * i + 32 : 2] = -value
            if not norm:
                x[:, width + 32 * i : width + 32 * i + 32] = value
                x[:, width + 32 * i : width + 32 * i + 32 : 4] = -value
        # Distinguish a zero group from small nonzero groups with scale byte zero.
        for i, value in enumerate((2.0**-121, 2.0**-130), start=7):
            block = slice(i * 32, (i + 1) * 32)
            x[:, block] = value
            if not norm:
                x[:, width + block.start : width + block.stop] = 1.0
        if rows > 1:
            x[0].zero_()
            x[1].fill_(1e-10)
    x = x.to(device="npu", dtype=torch.bfloat16)
    if norm:
        w = torch.randn(width, generator=generator).to(device="npu", dtype=torch.bfloat16)
        return x, w, float(eps)
    return x, float(limit), 1.0, 0.0


def stock(op, args):
    if op == "rmsnorm_mxquant":
        y, _ = torch_npu.npu_rms_norm(*args)
    else:
        x, limit, alpha, beta = args
        gate, up = x.chunk(2, dim=-1)
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
        y = gate * torch.sigmoid(alpha * gate) * (up + beta)
        if op == "clipped_swiglu_bf16":
            return (y,)
    q, scale = torch_npu.npu_dynamic_mx_quant(y, dst_type=torch.float8_e4m3fn, scale_alg=0)
    return (y, q, scale) if op == "rmsnorm_mxquant" else (q, scale)


def poison(out):
    for t in out:
        t.view(torch.uint8).fill_(0xFF)


def _bf16_rank(t):
    # Map signed BF16 encodings to consecutive numerical ranks around zero.
    # Signed zeros share a rank but still differ in the strict bit count.
    bits = t.view(torch.int16).int()
    return torch.where(bits < 0, -32768 - bits, bits)


def check(op, actual, expected, tag):
    if len(actual) != len(expected):
        raise AssertionError("output arity mismatch")
    mismatches = {}
    for got, ref in zip(actual, expected):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise AssertionError(f"{tag} {got.shape}/{got.dtype} != {ref.shape}/{ref.dtype}")
        if got.dtype == torch.bfloat16:
            mismatches["bf16_mismatch_cnt"] = (got.view(torch.int16) != ref.view(torch.int16)).sum().item()
            mismatches["bf16_max_abs"] = (got.float() - ref.float()).abs().max().item()
            mismatches["bf16_max_ulp"] = (_bf16_rank(got) - _bf16_rank(ref)).abs().max().item()
        else:
            label = "scale" if got.dtype == torch.uint8 else "fp8"
            mismatches[label + "_mismatch_cnt"] = (got.view(torch.uint8) != ref.view(torch.uint8)).sum().item()
    print(op, tag, *(f"{k}={v}" for k, v in mismatches.items()), flush=True)
    if any(mismatches.values()):
        raise AssertionError(f"strict parity failure: {op} {tag} {mismatches}")


def check_accuracy(fn, op, width, limit=7.0, eps=1e-6):
    for rows in ROWS:
        for edges in (False, True):
            args = inputs(op, width, rows, 103 + rows, limit, eps, edges=edges)
            out = outputs(op, args[0], width)
            poison(out)
            fn(*args, *out)
            check(op, out, stock(op, args), f"H={width} T={rows} edges={edges}")
        if rows == 16 and op != "rmsnorm_mxquant":
            # Exercise both runtime scalars beyond DSV4.1's alpha=1 and beta=0.
            args = args[:2] + (1.702, 1.0)
            poison(out)
            fn(*args, *out)
            check(op, out, stock(op, args), f"H={width} T={rows} alpha=1.702 beta=1")
