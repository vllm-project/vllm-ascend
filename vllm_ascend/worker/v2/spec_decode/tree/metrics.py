# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device acceptance totals and independent host-side graph counters."""

from dataclasses import dataclass, field


@dataclass
class _Phase:
    captures: int = 0
    replays: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    fallbacks: int = 0
    workspaces: dict = field(default_factory=dict)


class TreeGraphStats:
    """Track actual graph work without consulting any device values."""

    def __init__(self):
        self._phases = {name: _Phase() for name in ("target", "post", "query", "draft")}

    def record_capture(self, phase, count=1):
        self._phases[phase].captures += count

    def record_lookup(self, phase, hit):
        if hit:
            self._phases[phase].cache_hits += 1
        else:
            self._phases[phase].cache_misses += 1

    def record_replay(self, phase):
        self._phases[phase].replays += 1

    def record_fallback(self, phase):
        self._phases[phase].fallbacks += 1

    def set_workspace_bytes(self, phase, key, nbytes):
        if nbytes < 0:
            raise ValueError("Negative tree workspace size")
        self._phases[phase].workspaces[key] = nbytes

    def release_workspaces(self):
        for stats in self._phases.values():
            stats.workspaces.clear()

    def snapshot(self):
        return {
            name: dict(
                captures=stats.captures,
                replays=stats.replays,
                cache_hits=stats.cache_hits,
                cache_misses=stats.cache_misses,
                fallbacks=stats.fallbacks,
                workspace_gears=len(stats.workspaces),
                workspace_bytes=sum(stats.workspaces.values()),
            )
            for name, stats in self._phases.items()
        }


class TreeMetrics:
    def __init__(self, device):
        import torch

        self.totals = torch.zeros(3, dtype=torch.long, device=device)

    def record(self, batch, acceptance):
        import torch

        tree = batch.tree_layout.num_nodes
        counts = torch.stack((tree > 0, tree, acceptance.num_accepted))
        # Widen before accumulation. A single request needs no reduction.
        self.totals.add_(counts[:, 0] if tree.numel() == 1 else counts.sum(dim=1, dtype=torch.int64))
