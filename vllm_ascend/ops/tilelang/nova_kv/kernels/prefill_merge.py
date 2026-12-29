# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Ascend 950 online softmax merge for chunked prefill."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def build_merge(a_dtype, b_dtype, final):
    """Merge two partial attention results, keeping each D256 row on one AIV."""
    out_dtype = "bfloat16" if final else "float32"

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(A, LA, B, LB, OUT, LSE):
        rows = T.dynamic("rows")
        A: T.Tensor((rows, 256), a_dtype)  # type: ignore[no-redef]
        LA: T.Tensor((rows,), "float32")  # type: ignore[no-redef]
        B: T.Tensor((rows, 256), b_dtype)  # type: ignore[no-redef]
        LB: T.Tensor((rows,), "float32")  # type: ignore[no-redef]
        OUT: T.Tensor((rows, 256), out_dtype)  # type: ignore[no-redef]
        LSE: T.Tensor((rows,), "float32")  # type: ignore[no-redef]
        with T.Kernel(rows) as r:
            a = T.alloc_shared((256,), a_dtype)
            b = T.alloc_shared((256,), b_dtype)
            la = T.alloc_shared((8,), "float32")
            lb = T.alloc_shared((8,), "float32")
            out = T.alloc_shared((256,), out_dtype)
            lse = T.alloc_shared((8,), "float32")
            T.copy(A[r, 0:256], a)
            T.copy(B[r, 0:256], b)
            T.copy(LA[r : r + 1], la[0:1])
            T.copy(LB[r : r + 1], lb[0:1])
            with T.SimdVF():
                full = S.pset(32, "PAT_ALL")
                half = S.pset(16, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                zero = S.vdup(T.float32(0.0), "float32")
                neg_inf = S.vdup(-T.infinity("float32"), "float32")
                left = S.vld(la[0], "BRC_B32")
                right = S.vld(lb[0], "BRC_B32")
                # A missing tile may contain NaNs, including its payload. Mask
                # both the log-normalizer and values before weighting them.
                use_a = S.vcmp(left, neg_inf, full, op="gt")
                use_b = S.vcmp(right, neg_inf, full, op="gt")
                log_a = S.vsel(left, neg_inf, use_a)
                log_b = S.vsel(right, neg_inf, use_b)
                maximum = S.vmax(log_a, log_b, full)
                valid = S.vcmp(maximum, neg_inf, full, op="gt")
                shift = S.vsel(maximum, zero, valid)
                wa = S.vexp(S.vsub(log_a, shift, full), full, precision="ftz_true")
                wb = S.vexp(S.vsub(log_b, shift, full), full, precision="ftz_true")
                # Two empty tiles yield zero output and a log-normalizer of -inf.
                denom = S.vsel(S.vadd(wa, wb, full), S.vdup(T.float32(1.0), "float32"), valid)
                if not final:
                    log_sum = S.vadd(maximum, S.vln(denom, full, precision="ftz_true"), full)
                    S.vsts(lse[0], log_sum, one, "ONEPT_B32")
                for k in T.unroll(4, explicit=True):
                    if a_dtype == "bfloat16":
                        x = S.vcvt(S.vld(a[k * 64], "UNPK_B16"), "float32", half, part=0)
                    else:
                        x = S.vld(a[k * 64])
                    if b_dtype == "bfloat16":
                        y = S.vcvt(S.vld(b[k * 64], "UNPK_B16"), "float32", half, part=0)
                    else:
                        y = S.vld(b[k * 64])
                    av = S.vsel(x, zero, use_a)
                    bv = S.vsel(y, zero, use_b)
                    weighted = S.vadd(S.vmul(av, wa, full), S.vmul(bv, wb, full), full)
                    value = S.vdiv(weighted, denom, full, precision="ftz_true")
                    if final:
                        rounded = S.vcvt(value, "bfloat16", half, round="ROUND_R")
                        S.vsts(out[k * 64], rounded, full, "PK_B32")
                    else:
                        S.vsts(out[k * 64], value, full, "NORM_B32")
            T.copy(out, OUT[r, 0:256])
            if not final:
                T.copy(lse[0:1], LSE[r : r + 1])

    return main
