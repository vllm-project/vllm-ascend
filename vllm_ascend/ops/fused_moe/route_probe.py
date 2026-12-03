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
"""路由诊断探针（仅调试用，默认关闭）。

设置 VLLM_ASCEND_ROUTE_PROBE_DIR 后，在 expert selection 处把 gate 输入 hidden states、
router logits、topk 输出各取前若干 token 存到该目录（每层每步一个 .pt），供与参照实现
逐层比对。未设置环境变量时只付一次 os.getenv。

设置 VLLM_ASCEND_ROUTE_PROBE_SLOT_CHECK=1 后，每个 rank 在各 MoE 层的首次真实前向（启动期的
dummy run 不算）打印一行逐槽权重统计（是否全有限、和、绝对值最大值）、各槽应装的逻辑专家号
及本 rank 的逻辑->物理路由表，用于核对每个物理槽是否真的装上了它应当装载的专家（同一逻辑
专家的各实例统计应完全一致）。统计要把整块权重转成 float32 搬到主机，仅用于调试。
"""

import os

import torch
from vllm.logger import logger

from vllm_ascend import envs


class _State:
    inited = False
    dir: str | None = None
    n_tokens = 64
    max_steps = 2
    layers: frozenset = frozenset()
    seen: dict = {}
    warned = False
    slot_check = False
    slot_seen: set = set()
    slot_warned = False


_STATE = _State()


def _init_once() -> None:
    _STATE.inited = True
    _STATE.slot_check = bool(envs.VLLM_ASCEND_ROUTE_PROBE_SLOT_CHECK)
    out_dir = envs.VLLM_ASCEND_ROUTE_PROBE_DIR
    if not out_dir:
        return
    _STATE.dir = out_dir
    _STATE.n_tokens = envs.VLLM_ASCEND_ROUTE_PROBE_TOKENS
    _STATE.max_steps = envs.VLLM_ASCEND_ROUTE_PROBE_STEPS
    _STATE.layers = frozenset(int(x) for x in envs.VLLM_ASCEND_ROUTE_PROBE_LAYERS.split(",") if x.strip())
    os.makedirs(out_dir, exist_ok=True)
    logger.info(
        "[route-probe] enabled: dir=%s tokens=%s steps_per_layer=%s layers=%s",
        out_dir,
        _STATE.n_tokens,
        _STATE.max_steps,
        sorted(_STATE.layers),
    )


def _layer_index(layer_name: str) -> int:
    """'model.layers.5.mlp.experts' -> 5；解析失败返回 -1（不记录）。"""
    try:
        return int(layer_name.split("layers.")[1].split(".")[0])
    except (IndexError, ValueError, AttributeError):
        return -1


def _is_rank0() -> bool:
    try:
        import torch.distributed as dist

        return not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        return False


def _topk_set_stats(topk_ids: torch.Tensor) -> dict:
    """整段 token 的 top-k 集合统计（设备上算）：不同集合数、众数集合及其 token 数。

    每行排序后按 7 bit 打包成一个 int64（k<=9 有效），只用于去重计数。
    """
    ids = topk_ids.detach().to(torch.int64)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    ids = ids.sort(dim=1).values  # 集合语义：同一组专家的不同顺序算同一个集合
    k = ids.shape[1]
    if ids.shape[0] == 0:  # EP 下该 rank 分到 0 个 token
        return {"n_tokens": 0, "n_distinct": 0, "modal_ids": [], "modal_count": 0}
    packed = torch.zeros(ids.shape[0], dtype=torch.int64, device=ids.device)
    for col in range(k):
        packed = packed * 128 + ids[:, col].clamp_min(-1).clamp_max(126)
    uniq, counts = torch.unique(packed, return_counts=True)
    modal = int(uniq[counts.argmax()])
    modal_ids = [(modal >> (7 * (k - 1 - j))) & 127 for j in range(k)]
    return {
        "n_tokens": int(ids.shape[0]),
        "n_distinct": int(uniq.numel()),
        "modal_ids": modal_ids,
        "modal_count": int(counts.max()),
    }


def route_probe_record(
    layer_name: str,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    input_ids: torch.Tensor | None = None,
) -> None:
    """Diagnostic only: must never break the forward (all errors are swallowed)."""
    try:
        _record(layer_name, hidden_states, router_logits, topk_weights, topk_ids, input_ids)
    except Exception as e:  # noqa: BLE001
        if not _STATE.warned:
            _STATE.warned = True
            logger.warning("[route-probe] disabled after an error: %r", e)
        _STATE.dir = None


def _record(
    layer_name: str,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    input_ids: torch.Tensor | None,
) -> None:
    if not _STATE.inited:
        _init_once()
    out_dir = _STATE.dir
    if out_dir is None:
        return
    layer = _layer_index(layer_name)
    if layer < 0 or layer not in _STATE.layers:
        return
    k = _STATE.seen.get(layer, 0)
    if k >= _STATE.max_steps:
        return
    _STATE.seen[layer] = k + 1
    if not _is_rank0():
        return
    n = _STATE.n_tokens
    rec = {
        "layer": layer,
        "layer_name": layer_name,
        "call": k,
        "n_total": int(hidden_states.shape[0]),
        "hidden_states": hidden_states[:n].detach().to(torch.bfloat16).cpu(),
    }
    if router_logits is not None:
        rec["router_logits"] = router_logits[:n].detach().cpu()
    if topk_weights is not None:
        rec["topk_weights"] = topk_weights[:n].detach().float().cpu()
    if topk_ids is not None:
        rec["topk_ids"] = topk_ids[:n].detach().cpu()
    if input_ids is not None:
        rec["input_ids"] = input_ids[:n].detach().cpu()
    stats = None
    if topk_ids is not None:
        stats = _topk_set_stats(topk_ids)
        rec["topk_set_stats"] = stats
    torch.save(rec, os.path.join(out_dir, f"layer{layer:02d}_call{k}.pt"))
    try:
        _log_summary(rec, layer, k)
    except Exception as e:  # noqa: BLE001  日志失败不能让探针停用
        logger.warning("[route-probe] summary log skipped: %r", e)


def _logical_to_physical(experts) -> object:
    """log2phy 原样转成可打印的嵌套 list；形态未知时返回占位符。"""
    log2phy = getattr(experts, "log2phy", None)
    if log2phy is None:
        return None
    try:
        return [x.tolist() if hasattr(x, "tolist") else x for x in log2phy]
    except TypeError:
        return log2phy.tolist() if hasattr(log2phy, "tolist") else "?"


def _slot_logical(experts, first_physical: int) -> list:
    """本 rank 各槽（按下标）应当装载的逻辑专家号。

    EPLB 下取自 global_expert_map[ep_rank]（逻辑专家 -> 本地槽，-1 表示不在本 rank）；
    没有 EPLB 时按线性布局（物理专家 = 槽内容）。
    """
    num_local = experts.moe_config.num_local_experts
    grid = getattr(experts, "global_expert_map", None)
    if grid is not None:
        row = grid.detach()[experts.moe_config.ep_rank].reshape(-1).cpu().tolist()
        placed = sorted((slot, logical) for logical, slot in enumerate(row) if slot >= 0)
        if [slot for slot, _ in placed] == list(range(num_local)):
            return [logical for _, logical in placed]
    return list(range(first_physical, first_physical + num_local))


def _slot_check(experts, layer_name: str) -> None:
    if not _STATE.inited:
        _init_once()
    if not _STATE.slot_check:
        return
    layer = _layer_index(layer_name)
    if layer < 0 or layer in _STATE.slot_seen:
        return
    _STATE.slot_seen.add(layer)
    moe_config = experts.moe_config
    first_physical = moe_config.ep_rank * moe_config.num_local_experts
    columns = []
    for name in ("w13_weight", "w2_weight"):
        weight = getattr(experts, name, None)
        if weight is None or weight.dim() < 2:
            continue
        flat = weight.detach().reshape(weight.shape[0], -1).float()
        finite = torch.isfinite(flat).all(dim=1).cpu().tolist()
        total = flat.sum(dim=1).cpu().tolist()
        amax = flat.abs().amax(dim=1).cpu().tolist()
        columns.append(
            f"{name} finite={[int(x) for x in finite]}"
            f" sum={[f'{x:.6g}' for x in total]}"
            f" amax={[f'{x:.6g}' for x in amax]}"
        )
    if not columns:
        return
    logger.info(
        "[route-probe] slot-check layer=%s ep_rank=%s first_physical=%s slot_logical=%s logical_to_physical=%s | %s",
        layer,
        moe_config.ep_rank,
        first_physical,
        _slot_logical(experts, first_physical),
        _logical_to_physical(experts),
        " | ".join(columns),
    )


def route_probe_slot_check(experts, layer_name: str) -> None:
    """Diagnostic only: log per-slot weight statistics once per layer; never breaks the forward."""
    try:
        _slot_check(experts, layer_name)
    except Exception as e:  # noqa: BLE001
        if not _STATE.slot_warned:
            _STATE.slot_warned = True
            logger.warning("[route-probe] slot check disabled after an error: %r", e)
        _STATE.slot_check = False


def _scalar(t: torch.Tensor, fn, empty=float("nan")):
    """空张量安全的归约；logits 若含 nan 则 min/max 也为 nan，可直接看出。"""
    return fn(t).item() if t.numel() else empty


def _log_summary(rec: dict, layer: int, k: int) -> None:
    hs = rec["hidden_states"].float()
    lg = rec["router_logits"].float() if "router_logits" in rec else None
    stats = rec.get("topk_set_stats")
    logger.info(
        "[route-probe] layer=%s call=%s n_total=%s | hidden mean=%.4g std=%.4g nan=%s inf=%s"
        " | logits[min=%.4g max=%.4g nan=%s] | sets distinct=%s modal=%s x%s/%s"
        " | topk_ids[:2]=%s",
        layer,
        k,
        rec["n_total"],
        _scalar(hs, torch.mean),
        _scalar(hs, torch.std),
        int(torch.isnan(hs).sum()),
        int(torch.isinf(hs).sum()),
        _scalar(lg, torch.min) if lg is not None else float("nan"),
        _scalar(lg, torch.max) if lg is not None else float("nan"),
        int(torch.isnan(lg).sum()) if lg is not None else -1,
        stats["n_distinct"] if stats else -1,
        stats["modal_ids"] if stats else None,
        stats["modal_count"] if stats else -1,
        stats["n_tokens"] if stats else -1,
        rec["topk_ids"][:2].tolist() if "topk_ids" in rec else None,
    )
