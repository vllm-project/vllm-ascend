# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Zero-copy redundant-slot Direct-HIXL EPLB wave planner and formal verifier.

Zero torch / NPU dependencies (pure Python + NumPy) so it can run identically on
CPU control planes, STAIR planner subprocesses, and EP workers across
EP in {4, 8, 16, 32, 64} and multi-node SuperPods (intra-node PEER2PEER +
inter-node CLOS).

Core Invariants Enforced at EVERY Wave w:
  1. Liveness / Full Coverage: After quiescing Q(w) (setting Q(w) to -1 in the
     routing table), every logical expert e in [0, E) retains >= 1 live replica.
  2. Disjoint Read/Write: Every source slot src(p) lies outside Q(w) and holds
     expert_id in the pre-wave live state (Src(w) intersect Q(w) == empty).
  3. Zero Staging Buffer / Zero move_from_buffer: Every transfer writes directly
     into its live destination slot in Q(w) via HIXL TransferOp.READ (remote) or
     background-stream D2D copy (same-rank).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

SENTINEL_POISON = -1


class ZeroCopyInfeasibleError(ValueError):
    """Raised when a placement cannot be migrated without a redundant slot."""


class ActiveSlotOverwriteError(RuntimeError):
    """Raised when a direct-slot transfer targets a slot still referenced in live routing tables."""


@dataclass(frozen=True, slots=True)
class FabricArbiterPolicy:
    """4-Fabric AttentionWindowFabricArbiter admission & QoS policy for EPLB (Fabric 4, P3).

    Aligns with kv_layerwise_pool AttentionWindowFabricArbiter:
      QoS hierarchy: MegaMoE TC0 > P->D qos=4 > Pool qos=2 > EPLB qos=1.
      Admission: MOE_QUIESCE == 0, P1/P2 queue depths <= watermark, and
      max_transfers_per_rank_per_wave in {1, 2} (6.375 or 12.75 MiB/rank/wave).
    """

    qos_priority: int = 1
    max_transfers_per_rank_per_wave: int = 2
    enforce_symmetric_rank_cap: bool = True
    require_moe_quiesce_zero: bool = True
    max_p1_queue_depth: int = 0
    max_p2_queue_depth: int = 0
    chunk_bytes_cap: int = 2 * 1024 * 1024

    def __post_init__(self) -> None:
        if not (0 <= self.qos_priority <= 7):
            raise ValueError("qos_priority must be in [0, 7]")
        if self.max_transfers_per_rank_per_wave < 1:
            raise ValueError("max_transfers_per_rank_per_wave must be >= 1")
        if self.max_p1_queue_depth < 0 or self.max_p2_queue_depth < 0:
            raise ValueError("queue watermarks must be >= 0")
        if not (1 <= self.chunk_bytes_cap <= 4 * 1024 * 1024):
            raise ValueError("chunk_bytes_cap must be in [1, 4 MiB]")

    def is_wave_admitted(
        self,
        *,
        moe_quiesce: int,
        p1_queue_depth: int = 0,
        p2_queue_depth: int = 0,
    ) -> bool:
        """Pure admission predicate matching AttentionWindowFabricArbiter (P3 EPLB)."""
        if self.require_moe_quiesce_zero and moe_quiesce != 0:
            return False
        if p1_queue_depth > self.max_p1_queue_depth:
            return False
        if p2_queue_depth > self.max_p2_queue_depth:
            return False
        return True


@dataclass(frozen=True, slots=True)
class SlotTransfer:
    dst_rank: int
    dst_slot: int
    src_rank: int
    src_slot: int
    expert_id: int
    is_local: bool
    is_cross_node: bool
    is_temp_bounce: bool


@dataclass(frozen=True, slots=True)
class MigrationWave:
    wave_idx: int
    quiesced_slots: tuple[tuple[int, int], ...]
    pre_wave_placement: tuple[tuple[int, ...], ...]
    quiesced_placement: tuple[tuple[int, ...], ...]  # -1 on every slot in Q(w)
    transfers: tuple[SlotTransfer, ...]
    active_placement: tuple[tuple[int, ...], ...]
    local_copy_count: int
    remote_rdma_count: int
    intra_node_rdma_count: int
    cross_node_rdma_count: int
    unique_rdma_bytes: int


@dataclass(frozen=True, slots=True)
class ZeroCopyMigrationPlan:
    layer_idx: int
    num_ranks: int
    slots_per_rank: int
    num_logical_experts: int
    num_redundant_experts: int
    initial_placement: tuple[tuple[int, ...], ...]
    target_placement: tuple[tuple[int, ...], ...]
    effective_target_placement: tuple[tuple[int, ...], ...]
    waves: tuple[MigrationWave, ...]
    total_waves: int
    total_remote_transfers: int
    total_intra_node_transfers: int
    total_cross_node_transfers: int
    total_local_copies: int
    total_temp_bounces: int
    changed_slots: int
    rdma_amplification: float
    relabeled_slots: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class VerificationReport:
    passed: bool
    errors: tuple[str, ...]
    waves_checked: int
    transfers_checked: int
    zero_staging_buffer: bool

    @property
    def ok(self) -> bool:
        return self.passed


def default_rank_node_ids(num_ranks: int, ranks_per_node: int = 8) -> tuple[int, ...]:
    """Ascend 950DT default topology: 8 NPUs/node (EP4/EP8 -> 1 node; EP16/32/64 -> 2/4/8 nodes)."""
    if num_ranks < 1 or ranks_per_node < 1:
        raise ValueError("num_ranks and ranks_per_node must be >= 1")
    return tuple(r // ranks_per_node for r in range(num_ranks))


def _as_placement(value: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    try:
        rows = tuple(tuple(int(x) for x in row) for row in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("placement must be a rectangular sequence of integers") from exc
    if not rows or not rows[0]:
        raise ValueError("placement must contain at least one rank and one slot")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("placement must be rectangular")
    return rows


def _validate_placements(
    cur: tuple[tuple[int, ...], ...],
    tgt: tuple[tuple[int, ...], ...],
    num_logical_experts: int,
) -> int:
    if len(cur) != len(tgt) or len(cur[0]) != len(tgt[0]):
        raise ValueError("current and target placement shapes differ")
    if num_logical_experts < 1:
        raise ValueError("num_logical_experts must be >= 1")
    total_slots = len(cur) * len(cur[0])
    if total_slots < num_logical_experts:
        raise ValueError("placement has fewer slots than logical experts")
    for name, placement in (("current", cur), ("target", tgt)):
        counts = [0] * num_logical_experts
        for row in placement:
            for expert in row:
                if expert < 0 or expert >= num_logical_experts:
                    raise ValueError(f"{name} placement contains expert {expert} outside [0, {num_logical_experts})")
                counts[expert] += 1
        missing = [e for e, c in enumerate(counts) if c == 0]
        if missing:
            raise ValueError(f"{name} placement does not cover experts {missing[:8]}")
    return total_slots - num_logical_experts


def _relabel_target(
    cur: tuple[tuple[int, ...], ...],
    tgt: tuple[tuple[int, ...], ...],
    num_logical_experts: int,
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, ...], ...]]:
    """Optimal rank-local slot relabeling to minimize waves and RDMA transfers.

    1. Pin every expert present in M_old(r) intersect M_new(r) in its existing
       slot on rank r (0 copies, 0 RDMA).
    2. For remaining incoming experts on rank r, align singleton targets (experts
       whose current count == 1 and that must move off another rank) onto local
       slots that currently hold redundant experts (count >= 2) so they land in
       Wave 0 directly with ZERO temporary bounces and immediately unlock
       downstream singleton chains!
    """
    cur_counts = [0] * num_logical_experts
    for row in cur:
        for e in row:
            cur_counts[e] += 1

    out: list[list[int]] = []
    relabeled: list[tuple[int, int, int]] = []
    for r, (crow, trow) in enumerate(zip(cur, tgt)):
        width = len(crow)
        row: list[int | None] = [None] * width
        # Collect target multiset remaining after exact-slot matches.
        t_bag: dict[int, int] = {}
        for s in range(width):
            if crow[s] == trow[s]:
                row[s] = trow[s]
            else:
                t_bag[trow[s]] = t_bag.get(trow[s], 0) + 1

        # Pass 1: pin any remaining expert in M_old(r) intersect M_new(r) into its current slot.
        free_slots: list[int] = []
        for s in range(width):
            if row[s] is not None:
                continue
            ce = crow[s]
            if t_bag.get(ce, 0) > 0:
                row[s] = ce
                t_bag[ce] -= 1
                relabeled.append((r, s, ce))
            else:
                free_slots.append(s)

        # Pass 2: align incoming singleton experts onto currently-redundant local slots first.
        incoming: list[int] = []
        for e, cnt in sorted(t_bag.items()):
            incoming.extend([e] * cnt)
        # Prioritize incoming experts that are currently singletons (count == 1) -> unlock chains!
        incoming.sort(key=lambda e: (cur_counts[e] > 1, e))
        # Prioritize free slots that are currently redundant (count > 1) -> fillable in Wave 0!
        free_slots.sort(key=lambda s: (cur_counts[crow[s]] <= 1, s))

        for s, e in zip(free_slots, incoming):
            row[s] = e
            if e != trow[s]:
                relabeled.append((r, s, e))
        out.append([int(x) for x in row])  # type: ignore[arg-type]
    return tuple(relabeled), tuple(tuple(row) for row in out)


def plan_zero_copy_migration(
    cur_placement: Sequence[Sequence[int]],
    tgt_placement: Sequence[Sequence[int]],
    num_logical_experts: int,
    *,
    allow_rank_slot_relabel: bool = True,
    max_transfers_per_rank_per_wave: int | None = None,
    cross_node_transfers_per_wave: int | None = None,
    arbiter_policy: FabricArbiterPolicy | None = None,
    rank_node_ids: Sequence[int] | None = None,
    ranks_per_node: int = 8,
    prefer_same_node: bool = True,
    expert_bytes: int = 6_684_672,
    layer_idx: int = 0,
) -> ZeroCopyMigrationPlan:
    """Compute a lock-free zero-staging-buffer multi-wave direct-HIXL migration plan.

    Uses O(1) incremental slot indexing and K-parallel cycle breaking:
    - Phase A (Direct Fills): Fills as many quiesceable mismatched slots as
      possible in parallel, prioritizing destinations whose target expert is a
      mismatched singleton (cascading chain unlock with 1.0x RDMA bytes).
    - Phase B (K-Parallel Cycle Breaking): Uses ALL remaining quiesceable spare
      slots in the same wave to simultaneously break up to K disjoint singleton
      permutation cycles in parallel (turning O(N) sequential waves into
      O(N / K) waves!).
    - Source Selection: Always chooses a live (non-quiesced) replica, preferring
      same-rank local -> same-node PEER2PEER -> least-loaded inter-node CLOS.
    """
    cur = _as_placement(cur_placement)
    tgt = _as_placement(tgt_placement)
    num_redundant = _validate_placements(cur, tgt, num_logical_experts)
    num_ranks = len(cur)
    slots_per_rank = len(cur[0])

    if expert_bytes <= 0:
        raise ValueError("expert_bytes must be positive")
    enforce_symmetric_rank_cap = False
    if arbiter_policy is not None:
        enforce_symmetric_rank_cap = arbiter_policy.enforce_symmetric_rank_cap
        if max_transfers_per_rank_per_wave is None:
            max_transfers_per_rank_per_wave = arbiter_policy.max_transfers_per_rank_per_wave
        else:
            max_transfers_per_rank_per_wave = min(
                max_transfers_per_rank_per_wave, arbiter_policy.max_transfers_per_rank_per_wave
            )
    if max_transfers_per_rank_per_wave is not None and max_transfers_per_rank_per_wave < 1:
        raise ValueError("max_transfers_per_rank_per_wave must be >= 1")
    if cross_node_transfers_per_wave is not None and cross_node_transfers_per_wave < 1:
        raise ValueError("cross_node_transfers_per_wave must be >= 1")

    if rank_node_ids is None:
        node_ids = default_rank_node_ids(num_ranks, ranks_per_node=ranks_per_node)
    else:
        node_ids = tuple(int(x) for x in rank_node_ids)
        if len(node_ids) != num_ranks:
            raise ValueError("rank_node_ids length must equal num_ranks")

    if cur == tgt:
        return ZeroCopyMigrationPlan(
            layer_idx=layer_idx,
            num_ranks=num_ranks,
            slots_per_rank=slots_per_rank,
            num_logical_experts=num_logical_experts,
            num_redundant_experts=num_redundant,
            initial_placement=cur,
            target_placement=tgt,
            effective_target_placement=tgt,
            waves=(),
            total_waves=0,
            total_remote_transfers=0,
            total_intra_node_transfers=0,
            total_cross_node_transfers=0,
            total_local_copies=0,
            total_temp_bounces=0,
            changed_slots=0,
            rdma_amplification=1.0,
            relabeled_slots=(),
        )

    if num_redundant == 0:
        raise ZeroCopyInfeasibleError(
            "K == 0: zero-copy migration requires at least one redundant slot when placements differ"
        )

    relabeled, effective = (
        _relabel_target(cur, tgt, num_logical_experts)
        if allow_rank_slot_relabel
        else ((), tgt)
    )

    # Incremental state structures (O(1) per slot update!)
    placement = [list(row) for row in cur]
    target = [list(row) for row in effective]
    counts = [0] * num_logical_experts
    positions: list[set[tuple[int, int]]] = [set() for _ in range(num_logical_experts)]
    mismatches: set[tuple[int, int]] = set()
    redundant_experts: set[int] = set()

    for r in range(num_ranks):
        for s in range(slots_per_rank):
            e = placement[r][s]
            counts[e] += 1
            positions[e].add((r, s))
            if e != target[r][s]:
                mismatches.add((r, s))
    for e, c in enumerate(counts):
        if c > 1:
            redundant_experts.add(e)

    # Tracks temporary bounce slots currently holding a borrowed singleton expert
    # so we don't oscillate them back to their original redundant expert prematurely
    # before their borrowed singleton has been consumed!
    # Map: spare_slot -> set of victim slots unlocked by this bounce
    active_bounces: dict[tuple[int, int], tuple[int, int]] = {}

    waves: list[MigrationWave] = []
    total_remote = 0
    total_intra = 0
    total_cross = 0
    total_local = 0
    total_bounces = 0
    wave_idx = 0
    max_waves_guard = num_ranks * slots_per_rank * 4 + 32

    while mismatches:
        # Clean up completed bounces (where the unlocked victim now holds its target).
        for sp in list(active_bounces):
            if active_bounces[sp] not in mismatches:
                del active_bounces[sp]

        chosen: list[tuple[int, int, int, int, int, bool]] = []  # (dr, ds, sr, ss, expert, is_bounce)
        qset: set[tuple[int, int]] = set()
        reserved_sources: set[tuple[int, int]] = set()
        selected_old_counts: dict[int, int] = {}
        dst_rank_load: dict[int, int] = {}
        src_rank_load: dict[int, int] = {}
        cross_node_used = 0

        def can_quiesce(slot: tuple[int, int]) -> bool:
            if slot in qset or slot in reserved_sources:
                return False
            old_e = placement[slot[0]][slot[1]]
            return (counts[old_e] - selected_old_counts.get(old_e, 0)) > 1

        def pick_best_source(expert: int, dst_rank: int) -> tuple[int, int] | None:
            dst_node = node_ids[dst_rank]
            best: tuple[int, int] | None = None
            best_key: tuple[int, int, int, int, int] | None = None
            for sr, ss in positions[expert]:
                if (sr, ss) in qset:
                    continue
                is_remote = int(sr != dst_rank)
                is_cross = int(node_ids[sr] != dst_node)
                if (
                    cross_node_transfers_per_wave is not None
                    and is_remote
                    and is_cross
                    and cross_node_used >= cross_node_transfers_per_wave
                ):
                    continue
                if (
                    enforce_symmetric_rank_cap
                    and max_transfers_per_rank_per_wave is not None
                    and is_remote
                    and src_rank_load.get(sr, 0) >= max_transfers_per_rank_per_wave
                ):
                    continue
                key = (
                    is_remote,
                    is_cross if prefer_same_node else 0,
                    src_rank_load.get(sr, 0),
                    sr,
                    ss,
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best = (sr, ss)
            return best

        def commit_choice(dr: int, ds: int, sr: int, ss: int, expert: int, is_bounce: bool) -> None:
            nonlocal cross_node_used
            old_e = placement[dr][ds]
            chosen.append((dr, ds, sr, ss, expert, is_bounce))
            qset.add((dr, ds))
            reserved_sources.add((sr, ss))
            selected_old_counts[old_e] = selected_old_counts.get(old_e, 0) + 1
            if sr != dr:
                dst_rank_load[dr] = dst_rank_load.get(dr, 0) + 1
                src_rank_load[sr] = src_rank_load.get(sr, 0) + 1
                if node_ids[sr] != node_ids[dr]:
                    cross_node_used += 1

        # ------------------------------------------------------------------
        # Phase A: Direct Fills of Quiesceable Mismatched Slots
        # Prioritize:
        #   0) Slots that were just unlocked by a bounce (or hold singletons
        #      now duplicated), so bounce chains drain immediately!
        #   1) Mismatched slots whose target expert is currently a singleton
        #      sitting at a mismatched slot (unlocks downstream chain!).
        #   2) Ordinary mismatched slots that are NOT holding an active bounce.
        #   3) Active bounce slots ONLY after all other direct work is done.
        # ------------------------------------------------------------------
        ready_mismatches: list[tuple[int, int, int, int]] = []
        unlocked_victims = set(active_bounces.values())
        for r, s in mismatches:
            old_e = placement[r][s]
            if counts[old_e] <= 1:
                continue
            tgt_e = target[r][s]
            if (r, s) in active_bounces:
                prio = 3
            elif (r, s) in unlocked_victims:
                prio = 0
            elif counts[tgt_e] == 1 and next(iter(positions[tgt_e])) in mismatches:
                prio = 1
            else:
                prio = 2
            ready_mismatches.append((prio, r, s, tgt_e))
        ready_mismatches.sort()

        replicated_this_wave: set[int] = set()
        for prio, r, s, tgt_e in ready_mismatches:
            if prio == 3:
                # Hold active bounce slot until its unlocked victim finishes, unless
                # we have no other direct fills AND the bounce is stale.
                continue
            if not can_quiesce((r, s)):
                continue
            if (
                max_transfers_per_rank_per_wave is not None
                and dst_rank_load.get(r, 0) >= max_transfers_per_rank_per_wave
            ):
                # Allow local copy even at remote transfer cap? Respect cap conservatively on remote.
                src_local = next(((sr, ss) for sr, ss in positions[tgt_e] if sr == r and (sr, ss) not in qset), None)
                if src_local is None:
                    continue
                commit_choice(r, s, src_local[0], src_local[1], tgt_e, False)
                replicated_this_wave.add(tgt_e)
                continue
            src = pick_best_source(tgt_e, r)
            if src is None:
                continue
            commit_choice(r, s, src[0], src[1], tgt_e, False)
            replicated_this_wave.add(tgt_e)

        # ------------------------------------------------------------------
        # Phase B: K-Parallel Singleton Cycle Breaking (in the SAME wave!)
        # Find ALL remaining quiesceable spare slots (mismatched or matched)
        # and pair them simultaneously with DISTINCT un-unlocked singleton
        # cycles! Because each spare replicates one singleton expert e_v,
        # ALL of those cycle heads become quiesceable simultaneously on the
        # very next wave!
        # ------------------------------------------------------------------
        # Collect un-quiesceable singleton mismatches not already being replicated.
        singleton_victims: list[tuple[int, int]] = []
        for r, s in mismatches:
            e = placement[r][s]
            if counts[e] == 1 and e not in replicated_this_wave and (r, s) not in qset:
                singleton_victims.append((r, s))

        if singleton_victims:
            # Decompose singleton_victims into disjoint dependency components / cycles
            # so we pick at most ONE seed victim per disjoint cycle per wave!
            # Edge: slot u -> slot v means u wants singleton expert currently at v.
            victim_set = set(singleton_victims)
            # Only seed cycles that have NO in-progress entry from a ready slot
            # (i.e. pure closed cycles or disconnected heads).
            # Build outgoing map: u -> slot currently holding target[u] (if in victim_set).
            out_edge: dict[tuple[int, int], tuple[int, int]] = {}
            in_deg: dict[tuple[int, int], int] = {u: 0 for u in victim_set}
            for u in victim_set:
                te = target[u[0]][u[1]]
                if counts[te] == 1:
                    v = next(iter(positions[te]))
                    if v in victim_set and v != u:
                        out_edge[u] = v
                        in_deg[v] += 1

            # Pick one representative per closed cycle (nodes remaining after peeling in_deg==0,
            # or if none, any victim not fed by an already-unlocked slot).
            visited: set[tuple[int, int]] = set()
            cycle_seeds: list[tuple[int, int]] = []
            # Walk deterministically in sorted order.
            for u in sorted(victim_set):
                if u in visited:
                    continue
                path: dict[tuple[int, int], int] = {}
                cur_node: tuple[int, int] | None = u
                idx = 0
                while cur_node is not None and cur_node not in visited and cur_node not in path:
                    path[cur_node] = idx
                    idx += 1
                    cur_node = out_edge.get(cur_node)
                if cur_node is not None and cur_node in path:
                    # Closed cycle found! Pick the deterministic minimum slot in the cycle
                    # (preferring one whose predecessor wants it on a rank with a spare!).
                    cycle_nodes = [n for n, pos_i in path.items() if pos_i >= path[cur_node]]
                    cycle_seeds.append(min(cycle_nodes))
                visited.update(path.keys())

            if not cycle_seeds and not chosen:
                # Fallback: if no pure closed cycle found (e.g. cap-blocked chain), pick first victim.
                cycle_seeds = sorted(victim_set)

            if cycle_seeds:
                # Gather all currently available quiesceable spare slots:
                # Prefer (1) mismatched spare slots not holding an active bounce,
                #        (2) matched redundant spare slots (count > 1).
                spare_candidates: list[tuple[int, int, int]] = []
                for e in sorted(redundant_experts):
                    avail = counts[e] - selected_old_counts.get(e, 0) - 1
                    if avail <= 0:
                        continue
                    for sr, ss in sorted(positions[e]):
                        if (sr, ss) in qset or (sr, ss) in reserved_sources or (sr, ss) in active_bounces:
                            continue
                        is_matched = int((sr, ss) not in mismatches)
                        spare_candidates.append((is_matched, sr, ss))
                spare_candidates.sort()

                # Also check if a bounced spare can be immediately re-bounced? No, only unused spares.
                seed_idx = 0
                for _, sp_r, sp_s in spare_candidates:
                    if seed_idx >= len(cycle_seeds):
                        break
                    if not can_quiesce((sp_r, sp_s)):
                        continue
                    if (
                        max_transfers_per_rank_per_wave is not None
                        and dst_rank_load.get(sp_r, 0) >= max_transfers_per_rank_per_wave
                    ):
                        # Only allow local bounce on sp_r if cap hit.
                        local_seed_i = next(
                            (i for i in range(seed_idx, len(cycle_seeds)) if cycle_seeds[i][0] == sp_r),
                            None,
                        )
                        if local_seed_i is None:
                            continue
                        cycle_seeds[seed_idx], cycle_seeds[local_seed_i] = (
                            cycle_seeds[local_seed_i],
                            cycle_seeds[seed_idx],
                        )
                    # Prefer matching a cycle seed on the same rank/node as the spare to minimize RDMA!
                    best_i = seed_idx
                    best_dist = (
                        int(cycle_seeds[seed_idx][0] != sp_r),
                        int(node_ids[cycle_seeds[seed_idx][0]] != node_ids[sp_r]) if prefer_same_node else 0,
                    )
                    if best_dist != (0, 0):
                        for j in range(seed_idx + 1, min(len(cycle_seeds), seed_idx + 32)):
                            cand = cycle_seeds[j]
                            d = (
                                int(cand[0] != sp_r),
                                int(node_ids[cand[0]] != node_ids[sp_r]) if prefer_same_node else 0,
                            )
                            if d < best_dist:
                                best_dist = d
                                best_i = j
                                if d == (0, 0):
                                    break
                        if best_i != seed_idx:
                            cycle_seeds[seed_idx], cycle_seeds[best_i] = (
                                cycle_seeds[best_i],
                                cycle_seeds[seed_idx],
                            )

                    vr, vs = cycle_seeds[seed_idx]
                    # Enforce symmetric egress cap & cross-node cap on remote cycle seeds
                    if (
                        enforce_symmetric_rank_cap
                        and max_transfers_per_rank_per_wave is not None
                        and vr != sp_r
                        and src_rank_load.get(vr, 0) >= max_transfers_per_rank_per_wave
                    ):
                        alt_i = next(
                            (
                                j
                                for j in range(seed_idx + 1, len(cycle_seeds))
                                if cycle_seeds[j][0] == sp_r
                                or src_rank_load.get(cycle_seeds[j][0], 0) < max_transfers_per_rank_per_wave
                            ),
                            None,
                        )
                        if alt_i is None:
                            continue
                        cycle_seeds[seed_idx], cycle_seeds[alt_i] = (
                            cycle_seeds[alt_i],
                            cycle_seeds[seed_idx],
                        )
                        vr, vs = cycle_seeds[seed_idx]
                    # Check cross-node cap if remote cross-node
                    if (
                        cross_node_transfers_per_wave is not None
                        and vr != sp_r
                        and node_ids[vr] != node_ids[sp_r]
                        and cross_node_used >= cross_node_transfers_per_wave
                    ):
                        continue
                    if (vr, vs) in qset:
                        seed_idx += 1
                        continue
                    v_expert = placement[vr][vs]
                    commit_choice(sp_r, sp_s, vr, vs, v_expert, True)
                    active_bounces[(sp_r, sp_s)] = (vr, vs)
                    replicated_this_wave.add(v_expert)
                    seed_idx += 1

        # Phase C: Restore any remaining active-bounce slots if no other transfers fired.
        if not chosen:
            for prio, r, s, tgt_e in ready_mismatches:
                if not can_quiesce((r, s)):
                    continue
                if (
                    max_transfers_per_rank_per_wave is not None
                    and dst_rank_load.get(r, 0) >= max_transfers_per_rank_per_wave
                ):
                    src_local = next(
                        ((sr, ss) for sr, ss in positions[tgt_e] if sr == r and (sr, ss) not in qset),
                        None,
                    )
                    if src_local is None:
                        continue
                    commit_choice(r, s, src_local[0], src_local[1], tgt_e, False)
                    active_bounces.pop((r, s), None)
                    continue
                src = pick_best_source(tgt_e, r)
                if src is None:
                    continue
                commit_choice(r, s, src[0], src[1], tgt_e, False)
                active_bounces.pop((r, s), None)

        if not chosen:
            # Final fallback if cross_node_transfers_per_wave blocked the sole remaining transfer
            raise ZeroCopyInfeasibleError(
                f"planner stalled at wave {wave_idx} with {len(mismatches)} mismatches remaining"
            )

        # Build immutable wave record & apply updates atomically!
        pre_wave = tuple(tuple(row) for row in placement)
        quiesced_grid = [row[:] for row in placement]
        for dr, ds, *_ in chosen:
            quiesced_grid[dr][ds] = SENTINEL_POISON
        quiesced_placement = tuple(tuple(row) for row in quiesced_grid)

        transfers: list[SlotTransfer] = []
        local_cnt = 0
        remote_cnt = 0
        intra_cnt = 0
        cross_cnt = 0
        bounce_cnt = 0
        for dr, ds, sr, ss, expert, is_bounce in chosen:
            assert (sr, ss) not in qset, "source intersects quiesced set"
            assert pre_wave[sr][ss] == expert, "source expert mismatch"
            is_local = dr == sr
            is_cross = (not is_local) and (node_ids[sr] != node_ids[dr])
            transfers.append(
                SlotTransfer(
                    dst_rank=dr,
                    dst_slot=ds,
                    src_rank=sr,
                    src_slot=ss,
                    expert_id=expert,
                    is_local=is_local,
                    is_cross_node=is_cross,
                    is_temp_bounce=is_bounce,
                )
            )
            if is_local:
                local_cnt += 1
            else:
                remote_cnt += 1
                if is_cross:
                    cross_cnt += 1
                else:
                    intra_cnt += 1
            if is_bounce:
                bounce_cnt += 1

        # Apply all transfers incrementally to O(1) indices.
        for t in transfers:
            dr, ds = t.dst_rank, t.dst_slot
            old_e = placement[dr][ds]
            new_e = t.expert_id
            if old_e != new_e:
                positions[old_e].remove((dr, ds))
                counts[old_e] -= 1
                if counts[old_e] <= 1:
                    redundant_experts.discard(old_e)
                placement[dr][ds] = new_e
                positions[new_e].add((dr, ds))
                counts[new_e] += 1
                if counts[new_e] > 1:
                    redundant_experts.add(new_e)
            if placement[dr][ds] == target[dr][ds]:
                mismatches.discard((dr, ds))
            else:
                mismatches.add((dr, ds))

        active_placement = tuple(tuple(row) for row in placement)
        qslots = tuple((t.dst_rank, t.dst_slot) for t in transfers)
        waves.append(
            MigrationWave(
                wave_idx=wave_idx,
                quiesced_slots=qslots,
                pre_wave_placement=pre_wave,
                quiesced_placement=quiesced_placement,
                transfers=tuple(transfers),
                active_placement=active_placement,
                local_copy_count=local_cnt,
                remote_rdma_count=remote_cnt,
                intra_node_rdma_count=intra_cnt,
                cross_node_rdma_count=cross_cnt,
                unique_rdma_bytes=remote_cnt * expert_bytes,
            )
        )
        total_local += local_cnt
        total_remote += remote_cnt
        total_intra += intra_cnt
        total_cross += cross_cnt
        total_bounces += bounce_cnt
        wave_idx += 1
        if wave_idx > max_waves_guard:
            raise ZeroCopyInfeasibleError(f"planner exceeded wave bound {max_waves_guard}")

    changed = sum(
        cur[r][s] != effective[r][s]
        for r in range(num_ranks)
        for s in range(slots_per_rank)
    )
    amp = (total_remote / changed) if changed else 1.0
    return ZeroCopyMigrationPlan(
        layer_idx=layer_idx,
        num_ranks=num_ranks,
        slots_per_rank=slots_per_rank,
        num_logical_experts=num_logical_experts,
        num_redundant_experts=num_redundant,
        initial_placement=cur,
        target_placement=tgt,
        effective_target_placement=effective,
        waves=tuple(waves),
        total_waves=len(waves),
        total_remote_transfers=total_remote,
        total_intra_node_transfers=total_intra,
        total_cross_node_transfers=total_cross,
        total_local_copies=total_local,
        total_temp_bounces=total_bounces,
        changed_slots=changed,
        rdma_amplification=float(amp),
        relabeled_slots=relabeled,
    )


def plan_multilayer_zero_copy(
    current_placements: Sequence[Sequence[Sequence[int]]],
    target_placements: Sequence[Sequence[Sequence[int]]],
    num_logical_experts: int,
    **kwargs: object,
) -> tuple[tuple[tuple[ZeroCopyMigrationPlan, ...], ...], tuple[ZeroCopyMigrationPlan, ...]]:
    """Build synchronized cross-layer waves across all MoE layers (no shared staging buffer)."""
    if len(current_placements) != len(target_placements):
        raise ValueError("layer count differs")
    plans = [
        plan_zero_copy_migration(cur, tgt, num_logical_experts, layer_idx=i, **kwargs)  # type: ignore[arg-type]
        for i, (cur, tgt) in enumerate(zip(current_placements, target_placements))
    ]
    max_waves = max((p.total_waves for p in plans), default=0)
    schedule: list[list[ZeroCopyMigrationPlan]] = [[] for _ in range(max_waves)]
    for plan in plans:
        for wave in plan.waves:
            schedule[wave.wave_idx].append(plan)
    return tuple(tuple(batch) for batch in schedule), tuple(plans)


def compute_active_slot_refcounts(
    placement: Sequence[Sequence[int]],
    num_logical_experts: int,
) -> tuple[tuple[int, ...], ...]:
    """Return exact per-slot active refcount (0 iff SENTINEL_POISON, 1 iff live) & verify liveness."""
    rows = _as_placement(placement)
    live_counts = [0] * num_logical_experts
    refcounts: list[tuple[int, ...]] = []
    for row in rows:
        rc_row: list[int] = []
        for eid in row:
            if eid == SENTINEL_POISON:
                rc_row.append(0)
            elif 0 <= eid < num_logical_experts:
                live_counts[eid] += 1
                rc_row.append(1)
            else:
                raise ValueError(f"invalid expert id {eid} outside [-1, {num_logical_experts})")
        refcounts.append(tuple(rc_row))
    missing = [e for e, c in enumerate(live_counts) if c == 0]
    if missing:
        raise ValueError(f"placement leaves logical experts without any live replica: {missing[:8]}")
    return tuple(refcounts)


def compute_compact_routing_tables(
    placement: Sequence[Sequence[int]],
    num_logical_experts: int,
    *,
    max_replicas: int | None = None,
) -> tuple[list[list[int]], list[int]]:
    """Exact CPU mirror of vLLM compute_logical_maps + Ascend compact_replica_table.

    Slots equal to ``SENTINEL_POISON (-1)`` are excluded so detached slots have
    ``active_refcount == 0`` in the resulting ``compact_replica_table``. Unused
    trailing columns are padded with ``-1`` (never ``0``).
    """
    rows = _as_placement(placement)
    slots_per_rank = len(rows[0])
    buckets: list[list[int]] = [[] for _ in range(num_logical_experts)]
    for r, row in enumerate(rows):
        base = r * slots_per_rank
        for s, eid in enumerate(row):
            if eid == SENTINEL_POISON:
                continue
            if not (0 <= eid < num_logical_experts):
                raise ValueError(f"expert id {eid} out of range [0, {num_logical_experts})")
            buckets[eid].append(base + s)
    counts = [len(b) for b in buckets]
    missing = [e for e, c in enumerate(counts) if c == 0]
    if missing:
        raise ValueError(f"compact table missing live replicas for logical experts {missing[:8]}")
    observed_max = max(counts)
    cap = observed_max if max_replicas is None else int(max_replicas)
    if observed_max > cap:
        raise ValueError(f"compact table replica count {observed_max} exceeds capacity {cap}")
    table = [b + [SENTINEL_POISON] * (cap - len(b)) for b in buckets]
    return table, counts


def active_refcounts_from_compact_table(
    compact_table: Sequence[Sequence[int]],
    compact_counts: Sequence[int],
    num_ranks: int,
    slots_per_rank: int,
) -> list[int]:
    """Count live references to every physical slot p in [0, num_ranks * slots_per_rank)."""
    total_phys = num_ranks * slots_per_rank
    refcounts = [0] * total_phys
    if len(compact_table) != len(compact_counts):
        raise ValueError("compact_table and compact_counts length mismatch")
    for row, cnt in zip(compact_table, compact_counts):
        c = int(cnt)
        if c <= 0 or c > len(row):
            raise ValueError(f"invalid replica count {c} for compact row width {len(row)}")
        for j in range(c):
            phys = int(row[j])
            if not (0 <= phys < total_phys):
                raise ValueError(f"compact_replica_table references invalid physical slot {phys}")
            refcounts[phys] += 1
    return refcounts


def assert_wave_targets_detached(
    wave: MigrationWave,
    live_compact_table: Sequence[Sequence[int]],
    live_compact_counts: Sequence[int],
    num_ranks: int,
    slots_per_rank: int,
) -> None:
    """Enforce read-only-until-detached invariant against the currently-live compact_replica_table.

    Hard-raises ``ActiveSlotOverwriteError`` if ANY incoming HIXL/local destination slot
    still has ``active_refcount > 0`` in ``live_compact_table``, or if any source slot
    is no longer live (``active_refcount == 0``).
    """
    refcounts = active_refcounts_from_compact_table(
        live_compact_table, live_compact_counts, num_ranks, slots_per_rank
    )
    active_dsts: list[tuple[int, int, int]] = []
    for r, s in wave.quiesced_slots:
        phys = int(r) * slots_per_rank + int(s)
        if refcounts[phys] != 0:
            active_dsts.append((int(r), int(s), refcounts[phys]))
    for tr in wave.transfers:
        dst_phys = tr.dst_rank * slots_per_rank + tr.dst_slot
        if refcounts[dst_phys] != 0:
            active_dsts.append((tr.dst_rank, tr.dst_slot, refcounts[dst_phys]))
    if active_dsts:
        raise ActiveSlotOverwriteError(
            f"Wave {wave.wave_idx} attempted to write into live active slot(s) with active_refcount > 0 "
            f"in compact_replica_table: {active_dsts[:6]}. Commit wave.quiesced_placement and wait for "
            f"the global compute-stream quiesce fence BEFORE issuing HIXL READ / local copy."
        )
    for tr in wave.transfers:
        src_phys = tr.src_rank * slots_per_rank + tr.src_slot
        if refcounts[src_phys] <= 0:
            raise ActiveSlotOverwriteError(
                f"Wave {wave.wave_idx} source slot ({tr.src_rank}, {tr.src_slot}) has active_refcount == 0"
            )


def verify_zero_copy_plan(
    plan: ZeroCopyMigrationPlan,
    cur_placement: Sequence[Sequence[int]],
    tgt_placement: Sequence[Sequence[int]],
    num_logical_experts: int,
    *,
    check_exact_slot_order: bool = False,
    max_transfers_per_rank_per_wave: int | None = None,
    enforce_symmetric_rank_cap: bool = False,
) -> VerificationReport:
    """Independent poison + live compact_replica_table refcount simulator verifying ALL invariants."""
    errors: list[str] = []
    try:
        cur = _as_placement(cur_placement)
        tgt = _as_placement(tgt_placement)
        _validate_placements(cur, tgt, num_logical_experts)
    except Exception as exc:
        return VerificationReport(False, (str(exc),), 0, 0, True)

    if plan.initial_placement != cur:
        errors.append("initial placement mismatch")
    num_ranks = len(cur)
    slots_per_rank = len(cur[0])
    # Synthetic immutable fingerprints: slot holds expert_id or SENTINEL_POISON.
    weights = [list(row) for row in cur]
    live_compact_tbl, live_compact_cnt = compute_compact_routing_tables(cur, num_logical_experts)
    checked = 0

    for expected_idx, wave in enumerate(plan.waves):
        if wave.wave_idx != expected_idx:
            errors.append(f"wave index {wave.wave_idx} != {expected_idx}")
        pre_tuple = tuple(tuple(row) for row in weights)
        if pre_tuple != wave.pre_wave_placement:
            errors.append(f"wave {expected_idx}: pre_wave_placement mismatch")

        qset = set(wave.quiesced_slots)
        if len(qset) != len(wave.quiesced_slots):
            errors.append(f"wave {expected_idx}: duplicate quiesced slot")

        # Step 1 (Quiesce Commit FIRST): Detach Q(w) in compact_replica_table BEFORE any write!
        for r, s in qset:
            if not (0 <= r < num_ranks and 0 <= s < slots_per_rank):
                errors.append(f"wave {expected_idx}: invalid quiesced slot {(r, s)}")
            else:
                weights[r][s] = SENTINEL_POISON

        quiesced_tuple = tuple(tuple(row) for row in weights)
        if quiesced_tuple != wave.quiesced_placement:
            errors.append(f"wave {expected_idx}: quiesced_placement mismatch")

        # Commit quiesced compact_replica_table and strictly enforce active_refcount == 0 on Q(w)!
        try:
            live_compact_tbl, live_compact_cnt = compute_compact_routing_tables(
                quiesced_tuple, num_logical_experts
            )
            assert_wave_targets_detached(
                wave, live_compact_tbl, live_compact_cnt, num_ranks, slots_per_rank
            )
        except Exception as exc:
            errors.append(f"wave {expected_idx}: detach/liveness violation: {exc}")

        # Invariant 1 (Liveness during Step 1->Step 2): EVERY logical expert 0..E-1
        # MUST still have >= 1 live non-poisoned replica!
        live_counts = [0] * num_logical_experts
        for row in weights:
            for val in row:
                if val >= 0:
                    live_counts[val] += 1
        missing_live = [e for e, c in enumerate(live_counts) if c == 0]
        if missing_live:
            errors.append(f"wave {expected_idx}: quiescing dropped last live replica for {missing_live[:8]}")

        # Step 2 (Direct-to-Live-Slot RDMA/D2D): Snapshot live weights (poisoned on Q(w))
        # and verify EVERY source reads a LIVE (non-poisoned) matching fingerprint!
        live_snapshot = [row[:] for row in weights]
        written: set[tuple[int, int]] = set()
        dst_remote_counts: dict[int, int] = {}
        src_remote_counts: dict[int, int] = {}
        for t in wave.transfers:
            checked += 1
            dst = (t.dst_rank, t.dst_slot)
            src = (t.src_rank, t.src_slot)
            if dst not in qset:
                errors.append(f"wave {expected_idx}: write outside quiesced set {dst}")
            if dst in written:
                errors.append(f"wave {expected_idx}: destination written twice {dst}")
            written.add(dst)
            if src in qset:
                errors.append(f"wave {expected_idx}: source intersects Q(w) {src}")
            if not (0 <= src[0] < num_ranks and 0 <= src[1] < slots_per_rank):
                errors.append(f"wave {expected_idx}: invalid source {src}")
                continue
            src_val = live_snapshot[src[0]][src[1]]
            if src_val == SENTINEL_POISON:
                errors.append(f"wave {expected_idx}: source {src} was poisoned/quiesced")
            elif src_val != t.expert_id:
                errors.append(
                    f"wave {expected_idx}: source fingerprint {src_val} != expected {t.expert_id} at {src}"
                )
            if not t.is_local:
                dst_remote_counts[t.dst_rank] = dst_remote_counts.get(t.dst_rank, 0) + 1
                src_remote_counts[t.src_rank] = src_remote_counts.get(t.src_rank, 0) + 1
            weights[dst[0]][dst[1]] = src_val

        if max_transfers_per_rank_per_wave is not None:
            for r_id, cnt in dst_remote_counts.items():
                if cnt > max_transfers_per_rank_per_wave:
                    errors.append(
                        f"wave {expected_idx}: rank {r_id} remote ingress {cnt} > cap {max_transfers_per_rank_per_wave}"
                    )
            if enforce_symmetric_rank_cap:
                for r_id, cnt in src_remote_counts.items():
                    if cnt > max_transfers_per_rank_per_wave:
                        errors.append(
                            f"wave {expected_idx}: rank {r_id} remote egress {cnt} > "
                            f"cap {max_transfers_per_rank_per_wave}"
                        )

        if written != qset:
            errors.append(f"wave {expected_idx}: unfilled quiesced slots {qset - written}")

        # Step 3 (Activate Commit): Commit active compact_replica_table & verify post-wave state.
        active_tuple = tuple(tuple(row) for row in weights)
        if active_tuple != wave.active_placement:
            errors.append(f"wave {expected_idx}: active_placement mismatch")
        try:
            live_compact_tbl, live_compact_cnt = compute_compact_routing_tables(
                active_tuple, num_logical_experts
            )
        except Exception as exc:
            errors.append(f"wave {expected_idx}: activate compact table failed: {exc}")

    final = tuple(tuple(row) for row in weights)
    if final != plan.effective_target_placement:
        errors.append("final placement does not match effective_target_placement")
    if check_exact_slot_order and final != tgt:
        errors.append("final placement does not match exact target slot order")
    elif not check_exact_slot_order:
        for r in range(num_ranks):
            if sorted(final[r]) != sorted(tgt[r]):
                errors.append(f"rank {r} expert multiset differs from target")

    return VerificationReport(not errors, tuple(errors), len(plan.waves), checked, True)


def placement_from_flat(flat: Iterable[int], ranks: int) -> tuple[tuple[int, ...], ...]:
    values = tuple(int(x) for x in flat)
    if ranks < 1 or len(values) % ranks:
        raise ValueError("flat placement length must be divisible by ranks")
    width = len(values) // ranks
    return tuple(values[r * width : (r + 1) * width] for r in range(ranks))
