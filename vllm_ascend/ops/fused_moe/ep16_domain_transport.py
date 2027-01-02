# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 950PR grouped-EP dispatch: lane PCIe exchange + in-domain MC2.

The 950PR EP world is built from four-rank UB domains: every EP group is a
contiguous block of physical ranks, so each ``DOMAIN_SIZE``-rank slice is one
UB domain and the ranks at the same lane across domains (``ep_rank % 4``) sit
on the host's fastest cross-domain links. Tokens on one rank can route to
experts owned by any rank of the EP world, and the exchange splits that
movement by distance:

1. Cross-domain (lane PCIe exchange): the source packs fixed-capacity BF16
   packets per destination UB domain — every rank receives ``rows`` packets
   from each same-lane peer carrying the raw rows plus the routing slots that
   target that domain's experts — and one ``all_to_all_single`` on the lane
   group (one rank per domain) lands each packet on its domain. The packet
   count per rank shrinks from ``EP - 1`` to ``DOMAINS - 1`` and every packet
   rides a same-lane link.
2. In-domain (fused MC2): the joined rows — every token routed to this
   domain, replicated on each domain member over its own lane — feed
   ``npu_moe_distribute_dispatch_v2`` over the four-rank domain communicator.
   The operator performs the intra-domain exchange, permutation and expert
   counting in one fused op and quantizes the BF16 rows to FP4
   (``quant_mode=4``) exactly like the flat MC2 dispatch contract, so the
   grouped matmuls consume the result unchanged. The quantization runs after
   the join instead of at the source: the wire carries uncompressed BF16,
   which is still less cross-rank traffic than a full-EP FP4 exchange while
   keeping every operator mode identical to the proven flat path.
   ``npu_moe_distribute_combine_v2`` reverses the dispatch after GMM2.
3. Return (lane reduce-scatter): the combine output of each domain member
   covers every token routed to this domain, weighted by that member's owned
   slots; one ``reduce_scatter_tensor`` on the lane group sums the domain
   members' contributions and returns each rank exactly its own token rows.

Absent routing slots clamp to the domain's zero expert (``zero_expert_num=1``)
with zero weight: the operators drop them instead of counting them into any
expert group, so the fixed-capacity packets stay graph-replayable without
host synchronization.
"""

from dataclasses import dataclass

import torch
import time
import torch.distributed as dist
import torch_npu
from datetime import timedelta
from vllm.distributed import get_ep_group
from vllm.logger import logger
from vllm.triton_utils import tl, triton

WARMUP_TIMEOUT = timedelta(seconds=60)

# 950PR physical domain size: four ranks share one UB domain. The EP world
# must be a multiple of this (the deployment invariant).
DOMAIN_SIZE = 4


@triton.jit
def pack_domains(
    Q,
    IDs,
    Weights,
    Active,
    Send,
    JoinedQ,
    JoinedID,
    JoinedWeight,
    M: tl.constexpr,
    W: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    E: tl.constexpr,
    LOCAL: tl.constexpr,
    BW: tl.constexpr,
    BK: tl.constexpr,
    TAIL: tl.constexpr,
):
    row = tl.program_id(0)
    dest = tl.program_id(1)
    col = tl.arange(0, BW)
    slot = tl.arange(0, BK)
    active = tl.load(Active + row).to(tl.int1)
    ids = tl.load(IDs + row * K + slot, slot < K, other=-1)
    owned = active & (slot < K) & (ids >= dest * E) & (ids < (dest + 1) * E)
    # Absent slots clamp to the destination domain's zero expert with zero
    # weight: the MC2 operators drop them instead of counting them into any
    # expert group.
    local_ids = tl.where(owned, ids - dest * E, E)
    weights = tl.load(Weights + row * K + slot, owned, other=0.0)
    has_route = tl.sum(owned.to(tl.int32), 0) > 0
    q = tl.load(Q + row * W + col, (col < W) & has_route, other=0)
    if dest == LOCAL:
        # Own-domain slots land directly in the canonical block at this
        # domain's source chunk; every other destination travels as a packet.
        index = LOCAL * M + row
        tl.store(JoinedQ + index * W + col, q, col < W)
        tl.store(JoinedID + index * K + slot, local_ids, slot < K)
        tl.store(JoinedWeight + index * K + slot, weights, slot < K)
    else:
        peer = dest - (dest > LOCAL).to(tl.int32)
        packet = Send + (peer * M + row) * STRIDE
        tl.store(packet + col, q, col < W)
        tl.store(packet + W + slot, local_ids, slot < K)
        tl.store(packet + W + K + slot, weights.to(tl.int32, bitcast=True), slot < K)
        if STRIDE != W + 2 * K:
            pad = tl.arange(0, TAIL)
            tl.store(packet + W + 2 * K + pad, 0, pad < STRIDE - W - 2 * K)


@triton.jit
def unpack_domains(
    Recv,
    JoinedQ,
    JoinedID,
    JoinedWeight,
    M: tl.constexpr,
    W: tl.constexpr,
    K: tl.constexpr,
    STRIDE: tl.constexpr,
    LOCAL: tl.constexpr,
    BW: tl.constexpr,
    BK: tl.constexpr,
):
    """De-interleave packet rows into the canonical joined block.

    Segment ``peer`` holds ``M`` packet rows from the source domain
    ``peer + (peer >= LOCAL)``; packet row ``i`` of a segment lands at that
    source's canonical chunk, ``source * M + i``.
    """
    row = tl.program_id(0)
    peer = tl.program_id(1)
    source = peer + (peer >= LOCAL).to(tl.int32)
    packet = Recv + (peer * M + row) * STRIDE
    index = source * M + row
    col = tl.arange(0, BW)
    slot = tl.arange(0, BK)
    q = tl.load(packet + col, col < W, other=0)
    ids = tl.load(packet + W + slot, slot < K, other=0)
    weights = tl.load(packet + W + K + slot, slot < K, other=0)
    tl.store(JoinedQ + index * W + col, q, col < W)
    tl.store(JoinedID + index * K + slot, ids, slot < K)
    tl.store(JoinedWeight + index * K + slot, weights.to(tl.float32, bitcast=True), slot < K)


def _create_and_warm_group(ranks, warm, label):
    """Create a subgroup and force its HCCL comm init, with lockstep retry.

    HCCL comm init on this stack fails probabilistically (EI0015: the
    bootstrap socket exchange between the group's members races, the more
    groups already initialized the worse it gets, and one failure poisons
    the inits that follow). Probing with a tiny all-reduce right after
    creation surfaces the failure here, where it is safe to retry.

    The probe runs async with a short timeout so a failed init cannot hold a
    healthy member past the vote. The failure flag is agreed with a
    default-group all-reduce — proven reliable on this stack, unlike hccl
    barrier — so all ranks destroy and rebuild the group in lockstep and
    stay eligible for the retry. This is only sound for groups whose init
    fails symmetrically (all members see the same failure): 2-rank groups
    fail asymmetrically, but every EP world that reaches this helper is
    built from whole domains and DP-proven 2-rank groups (lane groups at
    EP8) already work on this stack.
    """
    for attempt in range(5):
        logger.info("HCCL %s: attempt %d group created", label, attempt + 1)
        group = dist.new_group(ranks, backend="hccl")
        logger.info("HCCL %s: attempt %d probing", label, attempt + 1)
        failed = 0
        if dist.get_rank() in ranks:
            try:
                work = dist.all_reduce(warm, group=group, async_op=True)
                work.wait(timeout=WARMUP_TIMEOUT)
                torch_npu.npu.synchronize()
            except RuntimeError as exc:
                failed = 1
                logger.warning("HCCL warm-up of %s failed on attempt %d: %s", label, attempt + 1, str(exc)[:120])
        logger.info("HCCL %s: attempt %d probe done failed=%d", label, attempt + 1, failed)
        vote = torch.tensor([failed], dtype=torch.int32, device=torch.device("npu"))
        dist.all_reduce(vote)
        logger.info("HCCL %s: attempt %d vote=%d", label, attempt + 1, int(vote.item()))
        if int(vote.item()) == 0:
            if attempt:
                logger.info("HCCL group %s initialized after %d attempts", label, attempt + 1)
            return group
        # dist.new_group returns None on ranks outside the group; only
        # members hold a handle that can be destroyed.
        if group is not None:
            dist.destroy_process_group(group)
        # The HCCL communicator table frees entries asynchronously at the
        # driver level; rebuilding the same ranks too quickly deadlocks on
        # a stale comm id, so give the cleanup a moment.
        time.sleep(3)
        logger.info("HCCL %s: attempt %d destroyed, rebuilding", label, attempt + 1)
    raise RuntimeError(f"HCCL group {label} failed to initialize after 5 attempts")


@dataclass(frozen=True)
class DomainGroups:
    """Island (UB domain) and lane (same-lane cross-domain) communicators.

    ``island`` carries the fused MC2 dispatch/combine inside one UB domain;
    ``link`` carries the cross-domain packet exchange and the final
    reduce-scatter. ``team`` is the island's HCCL comm name consumed by the
    ``group_ep``/``group_tp`` MC2 options.
    """

    ep_size: int
    domains: int
    domain: int
    lane: int
    island: dist.ProcessGroup
    link: dist.ProcessGroup
    team: str

    @classmethod
    def create(cls):
        # The EP group (DP*PCP*TP ranks) is a contiguous block of physical
        # ranks, so its members coincide with whole UB domains even when the
        # global world holds several EP groups (PP stages).
        ep = get_ep_group()
        ep_ranks = list(ep.ranks)
        ep_size = len(ep_ranks)
        if ep_size % DOMAIN_SIZE:
            raise ValueError(
                f"Domain EP requires an EP world that is a multiple of {DOMAIN_SIZE} "
                f"contiguous physical ranks on one host, got {ep_size}"
            )
        contiguous = all(ep_ranks[start + offset + 1] - ep_ranks[start + offset] == 1 for start in range(0, ep_size, DOMAIN_SIZE) for offset in range(DOMAIN_SIZE - 1))
        if not contiguous:
            raise RuntimeError(
                f"Domain EP requires {DOMAIN_SIZE}-contiguous physical rank quartets, got ranks {ep_ranks}"
            )
        domains = ep_size // DOMAIN_SIZE
        rank = ep_ranks.index(dist.get_rank())
        domain, lane = divmod(rank, DOMAIN_SIZE)
        if ep_size == DOMAIN_SIZE:
            # Single-domain EP: the island is the framework EP group itself
            # and no lane exchange exists. No new communicators are created;
            # the dispatcher falls back to the flat MC2 path, which runs the
            # same in-domain exchange over this group.
            island = ep.device_group
            team = island._get_backend(torch.device("npu")).get_hccl_comm_name(lane)
            return cls(ep_size, domains, domain, lane, island, None, team)
        warm = torch.zeros(1, dtype=torch.float32, device=torch.device("npu"))
        # dist.new_group is a world-wide collective: every rank must create
        # every group in one globally consistent order. With PP > 1 each
        # pipeline stage owns its own EP group as a contiguous, EP-size-
        # aligned block of world ranks, so enumerate the island and lane
        # groups of ALL stages, not just the local one — per-stage rank
        # lists fed into the same collective step would desync and hang.
        world_size = dist.get_world_size()
        if world_size % ep_size:
            raise ValueError(
                f"Domain EP requires a world of {world_size} ranks that is a whole "
                f"number of EP groups of {ep_size} ranks each"
            )
        stage = ep_ranks[0] // ep_size
        if ep_ranks != list(range(stage * ep_size, (stage + 1) * ep_size)):
            raise RuntimeError(
                "Domain EP assumes each PP stage owns a contiguous, EP-size-aligned "
                f"block of world ranks; EP ranks {ep_ranks} do not form one"
            )
        island = None
        for stage_index in range(world_size // ep_size):
            block = range(stage_index * ep_size, (stage_index + 1) * ep_size)
            for index in range(domains):
                group = _create_and_warm_group(
                    list(block[index * DOMAIN_SIZE : (index + 1) * DOMAIN_SIZE]),
                    warm,
                    f"ep-island-{stage_index}-{index}",
                )
                if stage_index == stage and index == domain:
                    island = group
        link = None
        for stage_index in range(world_size // ep_size):
            block = range(stage_index * ep_size, (stage_index + 1) * ep_size)
            for index in range(DOMAIN_SIZE):
                group = _create_and_warm_group(
                    list(block[index::DOMAIN_SIZE]),
                    warm,
                    f"ep-lane-{stage_index}-{index}",
                )
                if stage_index == stage and index == lane:
                    link = group
        # The MC2 operators take the island communicator by HCCL comm name;
        # the name is keyed by the rank's position inside that group.
        team = island._get_backend(torch.device("npu")).get_hccl_comm_name(lane)
        return cls(ep_size, domains, domain, lane, island, link, team)

    def mc2_options(self, experts, global_bs):
        """MC2 operator options for the island (in-domain) exchange.

        ``experts`` is the domain's expert count; each island member owns a
        further ``experts // DOMAIN_SIZE`` of them. ``global_bs`` is the real
        island-wide token capacity (``DOMAIN_SIZE`` members × the per-member
        joined rows): the island-scoped operators deadlock in device-side
        spin under the ``global_bs=0`` uniform mode on this stack, so the
        exchange always runs in the non-uniform capacity mode.
        """
        return dict(
            group_ep=self.team,
            group_tp=self.team,
            ep_world_size=DOMAIN_SIZE,
            ep_rank_id=self.lane,
            tp_world_size=1,
            tp_rank_id=0,
            expert_shard_type=0,
            shared_expert_rank_num=0,
            global_bs=global_bs,
            moe_expert_num=experts,
            comm_alg="",
        )


class DomainTransport:
    """Fixed-capacity BF16 token packets per destination UB domain.

    A packet holds ``width`` BF16 elements (``width/2`` int32 words) plus the
    routing slot words; the wire capacity stays fixed so graph replay works
    for arbitrary router output without host synchronization. The exchange
    returns the joined block (every token routed to this domain, laid out by
    source domain) whose rows feed the in-domain MC2 dispatch directly.
    """

    def __init__(self, groups, rows, width, topk, experts, device):
        if groups.domains < 2:
            raise ValueError("The domain transport requires at least two UB domains")
        if not (experts % groups.ep_size == 0 and rows > 0 and width % 128 == 0 and 0 < topk <= 16):
            raise ValueError("Expected positive rows, EP-divisible experts, MX-aligned width and top-k <= 16")
        self.groups = groups
        self.rows = rows
        self.width = width
        self.topk = topk
        self.experts = experts
        # The MC2 operators run over the island: their expert space holds the
        # domain's experts plus the one zero expert that absorbs absent slots.
        self.domain_experts = experts // groups.domains
        # BF16 packs two elements per int32 word.
        self.q_words = width // 2
        packet_words = self.q_words + 2 * topk
        self.stride = triton.cdiv(packet_words, 8) * 8
        self.joined_rows = groups.domains * rows
        # Zero-size own segment: the flat send/recv buffers hold only the
        # packet blocks of the other domains.
        self.splits = [0 if d == groups.domain else rows for d in range(groups.domains)]
        self.send = torch.empty(((groups.domains - 1) * rows, self.stride), device=device, dtype=torch.int32)
        self.recv = torch.empty_like(self.send)
        self.joined = torch.empty((self.joined_rows, width), device=device, dtype=torch.bfloat16)
        self.ids = torch.empty((self.joined_rows, topk), device=device, dtype=torch.int32)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32)
        self.all_active = torch.ones((rows,), device=device, dtype=torch.bool)
        self.output = torch.empty((rows, width), device=device, dtype=torch.bfloat16)

    def prepare(self, x, ids, weights, active=None):
        """Pack, exchange over the lane group and join per source domain.

        Returns ``(joined, ids, weights)``: the BF16 rows routed to this
        domain with domain-local expert ids (the zero expert absorbs absent
        slots) and the routing weights, ready for the in-domain MC2
        dispatch.
        """
        if active is None:
            active = self.all_active
        q_words = self.q_words
        topk = self.topk
        common = (self.rows, q_words, topk, self.stride)
        blocks = tuple(triton.next_power_of_2(max(1, size)) for size in (q_words, topk))
        tail = triton.next_power_of_2(max(1, self.stride - q_words - 2 * topk))
        joined = (self.joined.view(torch.int32), self.ids, self.weights)
        domains = self.groups.domains
        pack_domains[(self.rows, domains)](
            x.contiguous().view(torch.int32),
            ids.int().contiguous(),
            weights.float().contiguous(),
            active,
            self.send,
            *joined,
            *common,
            self.domain_experts,
            self.groups.domain,
            *blocks,
            tail,
        )
        # One all-to-all on the lane group lands every packet on its domain.
        dist.all_to_all_single(self.recv, self.send, self.splits, self.splits, group=self.groups.link)
        unpack_domains[(self.rows, domains - 1)](
            self.recv,
            *joined,
            *common,
            self.groups.domain,
            *blocks,
        )
        return self.joined, self.ids, self.weights

    def finish(self, partial):
        """Sum the domain members' contributions over the lane group.

        Each member's combine output covers this domain's joined rows,
        weighted by its own slots; the reduce-scatter returns each rank the
        chunk at its domain's position — exactly its own token rows.
        """
        dist.reduce_scatter_tensor(self.output, partial, group=self.groups.link)
        return self.output
