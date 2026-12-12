#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Fused static-W8A8 o_proj GEMM + SUM AllReduce over ACLSHMEM.

The kernel replaces the native quantized GEMM, the per-channel dequantisation
and the trailing TP AllReduce with:

    INT8 GEMM -> INT32 staging -> bias/dequant -> local BF16 rounding ->
    four-step butterfly AllReduce.

The activation is quantised by the caller with the native static quantiser; the
weight is prepacked into the L1 zN byte order ([K/32][N][32] per 256-column
tile), so the Cube issues one contiguous DMA per group. Only decode batches of
at most 32 tokens are fused; everything else keeps the native quantized path.
"""

import shmem  # noqa: F401 - loads ACLSHMEM before TileLang codegen
import tilelang
import tilelang.language as T

from vllm_ascend.ops.tilelang.w8a8_plan import FLAG_WORDS, plan_w8a8

_PASS = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: False,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@tilelang.jit(target="ascendc", platform="A3", pass_configs=_PASS)
def gemm_allreduce_w8a8_kernel(m, n, k, world_size, capacity, block_m, block_n, l1_k, l0_k):
    plan = plan_w8a8(m, n, k, world_size, capacity)
    groups = plan.groups
    steps = plan.steps
    elems = block_m * block_n
    flag_words = FLAG_WORDS
    flag_slots = plan.flags_shape[1]

    @T.prim_func
    def main(
        aq: T.Tensor((block_m, k), "int8"),
        weight: T.Tensor((n * k,), "int8"),
        deq_scale: T.Tensor((n,), "float32"),
        quant_bias: T.Tensor((n,), "int32"),
        output: T.Tensor(plan.out_shape, "bfloat16"),
        partials: T.Tensor(plan.partials_shape, "int32"),
        inbox: T.Tensor(plan.inbox_shape, "bfloat16"),
        flags: T.Tensor(plan.flags_shape, "int32"),
        rank: T.int32,
    ):
        with T.Kernel(groups, is_npu=True) as (gid, vid):
            with T.Scope("C"):
                a_l1 = T.alloc_L1((block_m, l1_k), "int8")
                w_l1 = T.alloc_L1((block_n, l1_k), "int8")
                c_l0 = T.alloc_L0C((block_m, block_n), "int32")

                # One GEMM tile per group, so the group id selects both the
                # weight and the output column tile.
                T.copy(aq[0, 0], a_l1)
                # Stock AscendC::DataCopy: T.call_extern cannot carry a
                # BufferLoad into the Ascend codegen, so the raw statement uses
                # the generated names. The TIR intentionally does not touch
                # `weight`; the raw call owns the copy.
                T._src_code(
                    "AscendC::DataCopy(w_l1, weight[(gid * %d)], %d);"
                    % (block_n * k, block_n * k)
                )
                T.set_flag("MTE2", "MTE1", 0)
                T.wait_flag("MTE2", "MTE1", 0)
                T.gemm_v0(
                    a_l1,
                    w_l1,
                    c_l0,
                    transpose_B=True,
                    init=True,
                    kL0Size=l0_k,
                )
                T.copy(c_l0, partials[gid, 0, 0, 0])
                T.set_cross_flag("FIX", 1)
                # Only the next use of L0C must wait for FIX.
                T.set_flag("FIX", "M", 6)
                T.wait_flag("FIX", "M", 6)

            with T.Scope("V"):
                if vid == 0:
                    c_i32 = T.alloc_ub((block_m, block_n), "int32")
                    c_f32 = T.alloc_ub((block_m, block_n), "float32")
                    buf = T.alloc_ub((block_m, block_n), "bfloat16")
                    acc = T.alloc_ub((block_m, block_n), "float32")
                    recv = T.alloc_ub((block_m, block_n), "bfloat16")
                    recv_f = T.alloc_ub((block_m, block_n), "float32")
                    scale_ub = T.alloc_ub((block_n,), "float32")
                    bias_ub = T.alloc_ub((block_n,), "int32")
                    signal = T.alloc_ub((flag_words,), "int32")
                    poll = T.alloc_ub((flag_words,), "int32")
                    phase = T.alloc_var("int32")
                    done = T.alloc_var("int32")

                    T.wait_cross_flag(1)

                    # Native static-W8A8 epilogue:
                    # (INT32 acc + INT32 quant_bias) -> FP32 -> *deq -> BF16.
                    T.copy(partials[gid, 0, 0, 0], c_i32)
                    T.copy(deq_scale[gid * block_n], scale_ub)
                    T.copy(quant_bias[gid * block_n], bias_ub)
                    for i, j in T.Parallel(block_m, block_n):
                        c_i32[i, j] += bias_ub[j]
                    T.tile.cast(c_f32, c_i32, "CAST_NONE", elems)
                    for i, j in T.Parallel(block_m, block_n):
                        c_f32[i, j] *= scale_ub[j]
                    T.tile.cast(buf, c_f32, "CAST_RINT", elems)

                    for kk in range(steps):
                        bit = 1 << kk
                        half = (rank // bit) % 2
                        peer = T.if_then_else(half == 0, rank + bit, rank - bit)
                        flag_off = (
                            (gid * flag_slots + kk) * world_size + rank
                        ) * flag_words

                        # Announce this step by flipping our own phase.
                        T.set_flag("S", "MTE2", 0)
                        T.wait_flag("S", "MTE2", 0)
                        T.copy(flags[gid, kk, rank, :], poll)
                        T.set_flag("MTE2", "S", 0)
                        T.wait_flag("MTE2", "S", 0)
                        phase = 1 - poll[0]
                        T.set_flag("S", "V", 0)
                        T.wait_flag("S", "V", 0)
                        T.tile.fill(signal, phase)
                        T.set_flag("V", "MTE3", 0)
                        T.wait_flag("V", "MTE3", 0)
                        T.copy(signal, flags[gid, kk, rank, :])

                        # Send the BF16 snapshot, then the phase.
                        base = (rank * groups + gid) * elems
                        T.shmem_ub_put_nbi(buf, inbox, elems, peer, base)
                        T._src_code("aclshmem_quiet();")
                        T.shmem_ub_put_nbi(signal, flags, flag_words, peer, flag_off)

                        done = 0
                        while done == 0:
                            T.set_flag("S", "MTE2", 0)
                            T.wait_flag("S", "MTE2", 0)
                            T.copy(flags[gid, kk, peer, :], poll)
                            T.set_flag("MTE2", "S", 0)
                            T.wait_flag("MTE2", "S", 0)
                            if poll[0] == phase:
                                done = 1

                        # Receive and accumulate with BF16 rounding per step.
                        T.copy(inbox[peer, gid, 0, 0:block_m, 0:block_n], recv)
                        T.set_flag("MTE2", "V", 0)
                        T.wait_flag("MTE2", "V", 0)
                        T.tile.cast(acc, buf, "CAST_NONE", elems)
                        T.tile.cast(recv_f, recv, "CAST_NONE", elems)
                        T.tile.add(acc, acc, recv_f)
                        T.tile.cast(buf, acc, "CAST_RINT", elems)

                    T.copy(buf, output[0, gid * block_n])

    return main


def build_fusion(m: int, n: int, k: int, world: int, aic: int) -> tuple:
    """Plan the workspace and compile the kernel for one decode bucket."""
    plan = plan_w8a8(m, n, k, world, aic)
    return plan, gemm_allreduce_w8a8_kernel(*plan.kernel_args())