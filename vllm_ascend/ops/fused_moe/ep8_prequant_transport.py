# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-capacity MXFP4 exchange for DP2×TP4 on two 950PR UB domains."""

import torch
import torch.distributed as dist
from vllm.triton_utils import tl, triton

DOMAIN_SIZE = 4
MIN_EP_SIZE = 8
MX_BLOCK_SIZE = 32
WIDTH_ALIGNMENT = 128
PACKET_ALIGNMENT_WORDS = 8
MAX_TOPK = 16


@triton.jit
def pack_domains(
    Q,
    Scale,
    IDs,
    Weights,
    Active,
    Send,
    JoinedQ,
    JoinedS,
    JoinedID,
    JoinedWeight,
    M: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    E: tl.constexpr,
    LOCAL: tl.constexpr,
    BW: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    TAIL: tl.constexpr,
):
    row = tl.program_id(0)
    dest = tl.program_id(1)
    col = tl.arange(0, BW)
    sc = tl.arange(0, BS)
    slot = tl.arange(0, BK)
    active = tl.load(Active + row).to(tl.int1)
    ids = tl.load(IDs + row * K + slot, slot < K, other=-1)
    owned = active & (slot < K) & (ids >= dest * E) & (ids < (dest + 1) * E)
    local_ids = tl.where(owned, ids - dest * E, E)
    weights = tl.load(Weights + row * K + slot, owned, other=0.0)
    has_route = tl.sum(owned.to(tl.int32), 0) > 0
    q = tl.load(Q + row * W + col, (col < W) & has_route, other=0)
    scale = tl.load(Scale + row * S + sc, (sc < S) & has_route, other=0)
    if dest == LOCAL:
        index = LOCAL * M + row
        tl.store(JoinedQ + index * W + col, q, col < W)
        tl.store(JoinedS + index * S + sc, scale, sc < S)
        tl.store(JoinedID + index * K + slot, local_ids, slot < K)
        tl.store(JoinedWeight + index * K + slot, weights, slot < K)
    else:
        # One packet segment per peer domain so any number of domains can be
        # exchanged without overwriting each other.
        slot = dest if dest < LOCAL else dest - 1
        packet = Send + slot * M * STRIDE + row * STRIDE
        tl.store(packet + col, q, col < W)
        tl.store(packet + W + sc, scale, sc < S)
        tl.store(packet + W + S + slot, local_ids, slot < K)
        tl.store(packet + W + S + K + slot, weights.to(tl.int32, bitcast=True), slot < K)
        if STRIDE != W + S + 2 * K:
            pad = tl.arange(0, TAIL)
            tl.store(packet + W + S + 2 * K + pad, 0, pad < STRIDE - W - S - 2 * K)


@triton.jit
def unpack_domains(
    Recv,
    JoinedQ,
    JoinedS,
    JoinedID,
    JoinedWeight,
    M: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    LOCAL: tl.constexpr,
    BW: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    # recv lays the peer domains out in ascending domain order, skipping the
    # empty own segment; joined lays segments out by source domain.
    dest = tl.where(slot < LOCAL, slot, slot + 1)
    packet = Recv + slot * M * STRIDE + row * STRIDE
    index = dest * M + row
    col = tl.arange(0, BW)
    sc = tl.arange(0, BS)
    slot = tl.arange(0, BK)
    q = tl.load(packet + col, col < W, other=0)
    scale = tl.load(packet + W + sc, sc < S, other=0)
    ids = tl.load(packet + W + S + slot, slot < K, other=0)
    weights = tl.load(packet + W + S + K + slot, slot < K, other=0)
    tl.store(JoinedQ + index * W + col, q, col < W)
    tl.store(JoinedS + index * S + sc, scale, sc < S)
    tl.store(JoinedID + index * K + slot, ids, slot < K)
    tl.store(JoinedWeight + index * K + slot, weights.to(tl.float32, bitcast=True), slot < K)


class EPDomainTransport:
    """Quantize once, exchange fixed packets, then sum domain contributions.

    Works for any EP group made of at least two contiguous DOMAIN_SIZE-rank
    UB domains (EP8: DP2×TP4 / DP1×TP8; EP16: DP8×TP2 / DP1×TP16). Source
    chunks remain in ascending domain order. Buffers belong to one
    dispatch/combine pair and must not be reused by concurrent prepares.
    """

    def __init__(self, groups, rows, width, topk, total_experts, device):
        if not (
            total_experts > 0
            and total_experts % groups.ep_size == 0
            and rows > 0
            and width > 0
            and width % WIDTH_ALIGNMENT == 0
            and 0 < topk <= MAX_TOPK
        ):
            raise ValueError("Expected positive rows/width, EP-divisible experts, MX-aligned width and top-k <= 16")
        if not (
            groups.ep_size % DOMAIN_SIZE == 0
            and groups.ep_size >= MIN_EP_SIZE
            and groups.domains == groups.ep_size // DOMAIN_SIZE
            and 0 <= groups.domain < groups.domains
            and 0 <= groups.lane < DOMAIN_SIZE
        ):
            raise ValueError(
                "Expected EP groups made of contiguous four-rank UB domains "
                "(at least two domains) and a valid lane"
            )
        self.groups = groups
        self.rows = rows
        self.width = width
        self.topk = topk
        self.domains = groups.domains
        self.experts = total_experts // self.domains
        self.words = width // 8
        self.scale_words = width // WIDTH_ALIGNMENT
        packet_words = self.words + self.scale_words + 2 * topk
        self.stride = triton.cdiv(packet_words, PACKET_ALIGNMENT_WORDS) * PACKET_ALIGNMENT_WORDS
        self.splits = [0 if domain == groups.domain else rows for domain in range(self.domains)]
        self.send = torch.empty(((self.domains - 1) * rows, self.stride), device=device, dtype=torch.int32)
        self.recv = torch.empty_like(self.send)
        self.joined = torch.empty((self.domains * rows, width // 2), device=device, dtype=torch.uint8)
        self.scales = torch.empty((self.domains * rows, width // MX_BLOCK_SIZE), device=device, dtype=torch.uint8)
        self.ids = torch.empty((self.domains * rows, topk), device=device, dtype=torch.int32)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32)
        self.all_active = torch.ones((rows,), device=device, dtype=torch.bool)

    def prepare(self, x, ids, weights, active=None):
        import torch_npu

        if x.shape != (self.rows, self.width) or x.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 input with the configured rows and width")
        if ids.shape != (self.rows, self.topk) or weights.shape != ids.shape:
            raise ValueError("Expected router IDs and weights with the configured rows and top-k")
        if active is None:
            active = self.all_active
        if active.shape != (self.rows,):
            raise ValueError("Expected one active flag per row")
        if any(tensor.device != self.send.device for tensor in (x, ids, weights, active)):
            raise ValueError("All transport inputs must be on the configured device")
        q, scale = torch_npu.npu_dynamic_mx_quant(
            x.contiguous(), dst_type=torch_npu.float4_e2m1fn_x2, round_mode="round"
        )
        # Reinterpret the original storage: FP4 nibbles and E8M0 scale bits
        # must not be numerically converted while crossing domains.
        q_words = q.view(torch.uint8).reshape(self.rows, self.width // 2).contiguous().view(torch.int32)
        scale_words = (
            scale.view(torch.uint8).reshape(self.rows, self.width // MX_BLOCK_SIZE).contiguous().view(torch.int32)
        )
        common = (self.rows, self.words, self.scale_words, self.topk, self.stride)
        blocks = tuple(triton.next_power_of_2(size) for size in (self.words, self.scale_words, self.topk))
        tail = triton.next_power_of_2(max(1, self.stride - self.words - self.scale_words - 2 * self.topk))
        joined = (self.joined.view(torch.int32), self.scales.view(torch.int32), self.ids, self.weights)
        pack_domains[(self.rows, DOMAINS)](
            q_words,
            scale_words,
            ids.int().contiguous(),
            weights.float().contiguous(),
            active.bool().contiguous(),
            self.send,
            *joined,
            *common,
            self.experts,
            self.groups.domain,
            *blocks,
            tail,
        )
        dist.all_to_all_single(
            self.recv,
            self.send,
            output_split_sizes=self.splits,
            input_split_sizes=self.splits,
            group=self.groups.link,
        )
        unpack_domains[(self.rows, self.domains - 1)](
            self.recv,
            *joined,
            *common,
            self.groups.domain,
            *blocks,
        )
        return self.joined, self.scales.view(torch.float8_e8m0fnu), self.ids, self.weights

    def finish(self, partial):
        if partial.shape != (self.domains * self.rows, self.width) or partial.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 partial results with two domains of configured rows")
        if partial.device != self.send.device:
            raise ValueError("Partial results must be on the configured device")
        output = torch.empty_like(partial[: self.rows])
        dist.reduce_scatter_tensor(output, partial.contiguous(), group=self.groups.link)
        return output
