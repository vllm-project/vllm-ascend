#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Route override: scripted hotspot workloads for load-balancer measurements.

Debug/measurement tool, disabled by default. When ``VLLM_ASCEND_ROUTE_OVERRIDE``
points to a JSON config, every MoE layer rewrites a configured share of tokens'
first top-k slot to a scripted hot expert, rotating through one hot expert per
placement card every ``period_steps`` forward steps. This builds workloads with
concentrated, rotating expert heat that a window-based rebalancer (EPLB) cannot
track, and is used to measure where the LPLB per-step split starts to pay for
its own overhead (2026-11-26; see lplb-work NOTES_benefit_ceiling).

Config schema (hot-reloaded on mtime change, checked at most once per second)::

    {
        "share": 0.2,  # fraction of tokens whose slot 0 is rewritten
        "period_steps": 8,  # hot expert rotation period in forward steps (0 = never)
        "seed": 1234,  # identical on every rank -> one coherent pattern
        "hot_experts": [[17, 33, 5, 48, 26, 60, 9, 41], ...],  # per layer: one hot expert per card
    }

Semantics: a token is rewritten only when the hot expert is not already in its
top-k (keeps ids unique). Top-k weights are left untouched, so per-card load
follows the ids. The random stream is derived from ``(seed, layer, phase)`` —
not from RNG history — so the LPLB on/off arms of an ABA window see the exact
same forced pattern regardless of schedule drift.
"""

import json
import os
import re
import time

import torch
from vllm.logger import logger

from vllm_ascend import envs

STAT_INTERVAL_S = 1.0
SEED_MIX = 1_000_003
LAYER_RE = re.compile(r"layers\.(\d+)\.")

# Measurement state, one entry per MoE layer plus the config cache. Mutable
# module state is justified here: the hook runs in the dispatch hot path where
# threading a context object through is not an option, and it stays bounded by
# the number of MoE layers. (Cleared by reset_state() in unit tests.)
_state: dict = {
    "path": None,
    "mtime": -1.0,
    "checked_at": 0.0,
    "cfg": None,
    "phase": {},
    "applied": set(),
}


def reset_state() -> None:
    """Forget cached config and per-layer phase counters (unit tests only)."""
    _state.update(path=None, mtime=-1.0, checked_at=0.0, cfg=None, phase={}, applied=set())


def _load() -> dict | None:
    """Return the parsed config, or None when unset/invalid/disabled.

    The mtime check is throttled to one ``stat`` per STAT_INTERVAL_S: on NFS a
    stat can block for seconds, and the planner gate hit the same problem in
    the MoE hot path before (2026-11-10 trace attribution).
    """
    path = envs.VLLM_ASCEND_ROUTE_OVERRIDE or os.getenv("VLLM_ASCEND_ROUTE_OVERRIDE", "")
    if not path:
        return None
    now = time.monotonic()
    if path == _state["path"] and now - _state["checked_at"] < STAT_INTERVAL_S:
        return _state["cfg"]
    _state["path"], _state["checked_at"] = path, now
    try:
        mtime = os.stat(path).st_mtime
        if mtime != _state["mtime"]:
            with open(path) as f:
                cfg = json.load(f)
            cfg["share"] = float(cfg.get("share", 0.0))
            cfg["period_steps"] = int(cfg.get("period_steps", 0))
            cfg["seed"] = int(cfg.get("seed", 0))
            cfg["hot_experts"] = [[int(e) for e in row] for row in cfg.get("hot_experts", [])]
            cfg["_active"] = bool(cfg["hot_experts"]) and cfg["share"] > 0.0
            _state["cfg"], _state["mtime"] = cfg, mtime
            logger.info(
                "route-override: config loaded share=%s period_steps=%s rows=%d active=%s (%s)",
                cfg["share"],
                cfg["period_steps"],
                len(cfg["hot_experts"]),
                cfg["_active"],
                path,
            )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        _state["cfg"], _state["mtime"] = None, -1.0
    return _state["cfg"]


def active() -> bool:
    """Whether the override is configured; costs one dict lookup when disabled."""
    cfg = _load()
    return bool(cfg and cfg.get("_active"))


def override_layer_index(layer_name: str) -> int:
    """MoE layer index from a module name like ``model.layers.3.mlp``; -1 if absent."""
    m = LAYER_RE.search(layer_name or "")
    return int(m.group(1)) if m else -1


def next_phase(layer_name: str) -> int:
    """Per-layer forward-step counter: each layer is called once per step
    (decode steps included), so the counter is the step index within the run."""
    phase = _state["phase"].get(layer_name, 0)
    _state["phase"][layer_name] = phase + 1
    return phase


def hot_expert_for(cfg: dict, layer_idx: int, phase: int) -> int:
    """Hot expert for this layer and step: rotate through the row every
    ``period_steps`` steps so the hotspot hops between placement cards."""
    row = cfg["hot_experts"][layer_idx % len(cfg["hot_experts"])]
    period = cfg["period_steps"]
    k = 0 if period <= 0 else (phase // period) % len(row)
    return row[k]


def apply(topk_ids: torch.Tensor, layer_name: str) -> torch.Tensor:
    """Rewrite slot 0 of a configured share of tokens to the layer's hot expert.

    Runs entirely on device without host sync. Returns a new tensor; the input
    is left untouched so downstream consumers (route probe) see the forced ids.
    """
    cfg = _load()
    if not cfg or not cfg.get("_active"):
        return topk_ids
    layer_idx = override_layer_index(layer_name)
    if layer_idx < 0:
        return topk_ids
    phase = next_phase(layer_name)
    hot = hot_expert_for(cfg, layer_idx, phase)
    if hot < 0:
        return topk_ids
    ids = topk_ids.reshape(-1, topk_ids.shape[-1])
    if ids.shape[0] == 0:
        return topk_ids
    gen = torch.Generator()
    gen.manual_seed((cfg["seed"] * SEED_MIX + layer_idx * 97 + phase) & 0x7FFF_FFFF_FFFF)
    u = torch.rand(ids.shape[0], generator=gen).to(device=ids.device, non_blocking=True)
    hot_t = torch.tensor(hot, dtype=ids.dtype, device=ids.device)
    if layer_idx not in _state["applied"]:  # 首次生效即报——仪器静默失效无法排查
        _state["applied"].add(layer_idx)
        logger.info(
            "route-override: first apply layer=%d hot=%d share=%.2f tokens=%d",
            layer_idx,
            hot,
            float(cfg["share"]),
            int(ids.shape[0]),
        )
    sel = ~(ids == hot_t).any(dim=1) & (u < cfg["share"])
    out = ids.clone()  # 输入不动（route probe 还要看原 id）
    out[sel, 0] = hot_t  # 只改 slot-0；整行替换会产生重复 id
    return out.reshape(topk_ids.shape)
