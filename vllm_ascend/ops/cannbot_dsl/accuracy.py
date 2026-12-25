# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cold-path accuracy gate, shared by offline and opt-in lazy builds."""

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
    failed = False
    norm = op in ("rmsnorm_mxquant", "kv_norm_partial_rope")
    bf16_diff = None
    for got, ref in zip(actual, expected):
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise AssertionError(f"{tag} {got.shape}/{got.dtype} != {ref.shape}/{ref.dtype}")
        if got.dtype == torch.bfloat16:
            bf16_diff = got.view(torch.int16) != ref.view(torch.int16)
            mismatches["bf16_mismatch_cnt"] = bf16_diff.sum().item()
            delta = got.float() - ref.float()
            mismatches["bf16_max_abs"] = delta.abs().max().item()
            # A nonfinite operand also makes the difference nonfinite, even for equal infinities.
            mismatches["bf16_nonfinite_cnt"] = (~torch.isfinite(delta)).sum().item()
            mismatches["bf16_max_ulp"] = (_bf16_rank(got) - _bf16_rank(ref)).abs().max().item()
            count = mismatches["bf16_mismatch_cnt"]
            failed |= mismatches["bf16_nonfinite_cnt"] != 0
            if norm:
                # One adjacent rounding step per 10,000 elements at most.
                failed |= mismatches["bf16_max_ulp"] > 1 or count * 10_000 > got.numel()
            else:
                failed |= count != 0
        else:
            label = "scale" if got.dtype == torch.uint8 else "fp8"
            codes = got.view(torch.uint8)
            diff = codes != ref.view(torch.uint8)
            mismatches[label + "_mismatch_cnt"] = diff.sum().item()
            # E8M0 reserves FF. E4M3FN reserves both 7F and FF and has no infinity.
            invalid = codes == 0xFF
            if label == "fp8":
                invalid = invalid | (codes == 0x7F)
            mismatches[label + "_nonfinite_cnt"] = invalid.sum().item()
            failed |= mismatches[label + "_nonfinite_cnt"] != 0
            if norm and label == "fp8" and bf16_diff is not None:
                # HC validates its residual separately and calls this same norm gate.
                # A count alone would accept a quantization error at an unrelated lane.
                if diff.shape != bf16_diff.shape:
                    raise AssertionError(f"{tag} BF16/FP8 shape mismatch")
                mismatches["fp8_without_bf16_tie_cnt"] = (diff & ~bf16_diff).sum().item()
                failed |= mismatches["fp8_without_bf16_tie_cnt"] != 0
            else:
                failed |= mismatches[label + "_mismatch_cnt"] != 0
    print(op, tag, *(f"{k}={v}" for k, v in mismatches.items()), flush=True)
    if failed:
        raise AssertionError(f"accuracy gate failure: {op} {tag} {mismatches}")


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
