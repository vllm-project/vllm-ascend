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
"""Geometry of the fused static-W8A8 o_proj GEMM + AllReduce kernel.

The planner is intentionally free of tilelang and shmem imports so it can be
unit-tested on a CPU-only host and used to reject ineligible models before
either runtime is loaded.
"""

import math
from dataclasses import dataclass

import torch

# Decode buckets: one kernel per bucket, padded to the smallest bucket that fits.
BUCKET_TOKENS = (16, 32)
SUPPORTED_M = BUCKET_TOKENS

# One AIV owns the whole 256-column tile; BN128 and the split-AIV variants were
# measured slower, so the geometry is fixed.
BLOCK_N = 256
L0_K = 64
FLAG_WORDS = 16

# On-chip budgets of one A3 (Ascend910C) die.
UB_BYTES = 192 * 1024  # per AIV
L0C_BYTES = 128 * 1024  # per AIC
L1_BYTES = 512 * 1024  # per AIC
MAX_L1_K = 1024

# UB bytes per element on the BF16 wire: c_i32(4) + c_f32(4) + send(2) +
# acc(4) + recv(2) + recv_f32(4).
UB_BYTES_PER_ELEM = 20


@dataclass(frozen=True)
class W8A8FusionPlan:
    """Compile-time shapes of one decode bucket."""

    m: int
    n: int
    k: int
    world: int
    aic: int
    block_m: int
    block_n: int
    l1_k: int
    l0_k: int
    groups: int
    units: int
    steps: int
    weight_numel: int
    partials_shape: tuple
    inbox_shape: tuple
    flags_shape: tuple
    out_shape: tuple

    def kernel_args(self) -> tuple:
        """Plain ints for the tilelang factory (stable cache key)."""
        return (
            self.m,
            self.n,
            self.k,
            self.world,
            self.aic,
            self.block_m,
            self.block_n,
            self.l1_k,
            self.l0_k,
        )


def plan_w8a8(m: int, n: int, k: int, world: int, aic: int) -> W8A8FusionPlan:
    """Derive the tile, staging and symmetric-workspace shapes for one bucket.

    The packed weight layout requires one whole K panel in L1 and exactly one
    GEMM tile per AIC, so an ineligible shape raises ``ValueError`` and the
    caller keeps the native quantized path.
    """
    if world < 2 or world & (world - 1):
        raise ValueError("the butterfly AllReduce needs a power-of-two world >= 2, got %d" % world)
    if m not in SUPPORTED_M:
        raise ValueError("W8A8 o_proj fusion supports m in %r, got %d" % (SUPPORTED_M, m))
    if n % BLOCK_N:
        raise ValueError("n=%d must be divisible by %d" % (n, BLOCK_N))
    if k % 32:
        raise ValueError("k=%d must be divisible by 32" % k)
    if k % L0_K:
        raise ValueError("k=%d must be divisible by %d" % (k, L0_K))

    block_m = m
    block_n = BLOCK_N
    groups = n // block_n
    if groups > aic:
        raise ValueError("n=%d needs %d column tiles but only %d AICs exist" % (n, groups, aic))

    l1_k = k
    if l1_k > MAX_L1_K or (block_m + block_n) * l1_k > L1_BYTES:
        raise ValueError("k=%d does not fit one L1 panel for a %dx%d tile" % (k, block_m, block_n))
    if block_m * block_n * 4 > L0C_BYTES:
        raise ValueError("a %dx%d INT32 tile exceeds L0C" % (block_m, block_n))
    ub = block_m * block_n * UB_BYTES_PER_ELEM + 8 * block_n + 2 * FLAG_WORDS * 4
    if ub > UB_BYTES:
        raise ValueError("a %dx%d tile needs %d UB bytes (budget %d)" % (block_m, block_n, ub, UB_BYTES))

    units = 1
    steps = int(math.log2(world))
    return W8A8FusionPlan(
        m=m,
        n=n,
        k=k,
        world=world,
        aic=aic,
        block_m=block_m,
        block_n=block_n,
        l1_k=l1_k,
        l0_k=L0_K,
        groups=groups,
        units=units,
        steps=steps,
        weight_numel=n * k,
        partials_shape=(groups, units, block_m, block_n),
        # One inbox slice per exchange unit: different ranks overlap in time, so
        # a shared slice would let a sender overwrite an unread payload.
        inbox_shape=(world, groups, units, block_m, block_n),
        flags_shape=(groups, units * steps, world, FLAG_WORDS),
        out_shape=(block_m, n),
    )


def layer_unsupported_reason(layer) -> str | None:
    """Return why ``layer`` cannot take the fused path, or ``None``."""
    if layer.custom_op is not None:
        return "another custom op already owns this projection"
    if not layer.reduce_results:
        return "reduce_results is False"
    if layer.bias is not None:
        return "a biased o_proj is not supported"
    for name in (
        "weight",
        "deq_scale",
        "quant_bias",
        "aclnn_input_scale",
        "aclnn_input_scale_reciprocal",
        "aclnn_input_offset",
    ):
        if not hasattr(layer, name):
            return f"missing {name} (not a static W8A8 projection)"
    if layer.weight.dim() != 2 or layer.weight.dtype != torch.int8:
        return "expected an int8 [K, N] weight"
    if tuple(layer.weight.shape) != (layer.input_size_per_partition, layer.output_size):
        return "unexpected [K, N] weight layout"
    return None


def select_buckets(max_tokens: int) -> tuple[int, ...]:
    """Buckets to compile for a scheduler capacity; always keep the smallest."""
    limit = max(int(max_tokens), BUCKET_TOKENS[0])
    return tuple(tokens for tokens in BUCKET_TOKENS if tokens <= limit)