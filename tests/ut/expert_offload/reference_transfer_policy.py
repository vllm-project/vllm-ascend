"""Python reference for verifying native admission and eviction decisions."""

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

from vllm_ascend.expert_offload.host_transfer_policy import planner_cost_units

FREQUENCY_DECAY = 0.99


@dataclass(frozen=True)
class HostTransferPlan:
    mapping: tuple[int, ...]
    loads: tuple[tuple[int, int], ...]  # (slot, logical expert)
    cpu_ids: tuple[tuple[int, ...], ...]
    cpu_weights: tuple[tuple[float, ...], ...]


class HostTransferPolicy:
    """Model the expected per-layer state for native planner parity tests."""

    def __init__(self, *, experts, slots, config, lrc=None, layer_idx=0, costs=None):
        self.experts, self.slots = experts, slots
        self.config, self.lrc, self.layer_idx = config, lrc, layer_idx
        self.scores = [0.0] * experts
        if costs is None:
            first = round(config.balance_cpu_expert_us * 1000)
            costs = SimpleNamespace(first_route_ns=first, extra_route_ns=first,
                                    copy_expert_ns=round(config.balance_copy_us * 1000))
        self.cpu_unit, self.cpu_extra_unit, self.copy_unit, self.npu_fixed_unit = planner_cost_units(config, costs)

    def plan(self, ids, weights, mapping):
        if len(mapping) != self.experts or len(ids) != len(weights):
            raise ValueError("Host route/mapping shape mismatch")
        owners = {}
        for eid, slot in enumerate(mapping):
            if slot < -1 or slot >= self.slots or (slot >= 0 and slot in owners):
                raise ValueError("Invalid or duplicate resident slot")
            if slot >= 0:
                owners[slot] = eid
        rows, score_rows = [], []
        for row, scores in zip(ids, weights):
            if len(row) != len(scores):
                raise ValueError("Host route/weight width mismatch")
            rows.append([int(e) if 0 <= int(e) < self.experts and w != 0 else -1 for e, w in zip(row, scores)])
            score_rows.append([float(w) if e >= 0 else 0.0 for e, w in zip(rows[-1], scores)])
        counts = Counter(e for row in rows for e in row if e >= 0)
        protected = set(counts)
        self.scores = [s * FREQUENCY_DECAY + counts[e] for e, s in enumerate(self.scores)]
        if self.lrc is not None:
            self.lrc.observe(self.layer_idx, rows, router_scores=score_rows)
        missing = [e for e in counts if mapping[e] < 0]
        free = [s for s in range(self.slots) if s not in owners]
        cold = [e for e in owners.values() if e not in protected]
        if self.lrc is not None:
            cold = self.lrc.choose_victims(self.layer_idx, owners, protected, len(cold))
        else:
            cold.sort(key=lambda e: (self.scores[e], e))
        targets = free + [mapping[e] for e in cold]
        missing.sort(key=lambda e: (-counts[e], -self.scores[e], e))
        cpu_unit, copy_unit = self.cpu_unit, self.copy_unit
        # First use and additional tokens have different CPU costs. With
        # uniform copy cost, descending multiplicity still maximizes savings
        # for each candidate number of uploads.
        cpu_costs = [cpu_unit + (counts[e] - 1) * self.cpu_extra_unit for e in missing]
        remaining_cpu = sum(cpu_costs)
        # One whole-layer NPU compute estimate, including the k=0 baseline.
        best_cost = max(remaining_cpu, self.npu_fixed_unit)
        n = 0
        limit = min(len(missing), len(targets), self.config.balance_max_transfers)
        for copied, saved_cpu in enumerate(cpu_costs[:limit], start=1):
            remaining_cpu -= saved_cpu
            cost = max(remaining_cpu, copied * copy_unit + self.npu_fixed_unit)
            # Equal makespan keeps the smaller transfer count.
            if cost < best_cost:
                best_cost, n = cost, copied
        loads = []
        updated = list(mapping)
        for eid, slot in zip(missing[:n], targets):
            victim = owners.get(slot)
            if victim is not None:
                updated[victim] = -1
            updated[eid] = slot
            loads.append((slot, eid))
        cpu_ids, cpu_weights = [], []
        for row, scores in zip(rows, score_rows):
            mask = [e >= 0 and updated[e] < 0 for e in row]
            cpu_ids.append(tuple(e if owned else -1 for e, owned in zip(row, mask)))
            cpu_weights.append(tuple(w if owned else 0.0 for w, owned in zip(scores, mask)))
        return HostTransferPlan(tuple(updated), tuple(loads), tuple(cpu_ids), tuple(cpu_weights))
