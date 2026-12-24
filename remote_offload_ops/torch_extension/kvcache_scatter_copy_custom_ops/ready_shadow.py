# SPDX-License-Identifier: Apache-2.0
"""真实模型的ready回包对拍及失败重放；不建链、不重新生成Q/K或校准输入。

snapshot只保存CPU Tensor和普通字段。模型轨迹、参考选择及前后状态由框架采集；
这里仅把同一份LIDU搬运plan封装成生产v3回包，调用真实CopySFA。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

TOPK, QUERIES, TAIL, ROW_BYTES, BLOCK = 2048, 4, 256, 656, 128


def prepare_reply(sample: dict) -> dict:
    """CPU纯数据转换。首版BS1；拒绝缺失/多余搬运项，不猜测未知路由。"""
    before = sample["mirror_before"].reshape(-1)
    budget = int(sample["budget"])
    tokens = sample["topk"].reshape(QUERIES, TOPK).long().sort(dim=-1).values
    if torch.any(tokens < 0) or torch.any(tokens >= before.numel()):
        raise ValueError("ready shadow requires 2048 valid logical tokens per query")
    if torch.any(tokens[:, 1:] == tokens[:, :-1]):
        raise ValueError("duplicate logical token inside query")
    sources = sample["copy_sources"].long().reshape(-1)
    destinations = sample["copy_destinations"].long().reshape(-1)
    misses = torch.unique(tokens[before[tokens] < 0], sorted=True)
    if not torch.equal(sources.sort().values, misses):
        raise ValueError("LIDU copy plan differs from misses in pre-LIDU residency")
    if destinations.numel() != sources.numel() or destinations.unique().numel() != sources.numel():
        raise ValueError("LIDU destinations must be one-to-one")
    if torch.any(destinations < 0) or torch.any(destinations >= budget):
        raise ValueError("LIDU destination is outside sparse residency budget")
    if tuple(sample["payload"].shape) != (sources.numel(), ROW_BYTES):
        raise ValueError("payload must contain one raw 656B row per copy source")
    owners = torch.full((budget,), -1, dtype=torch.int32)
    resident_tokens = torch.where(before >= 0)[0]
    resident_slots = before[resident_tokens].long()
    if torch.any(resident_slots >= budget) or resident_slots.unique().numel() != resident_slots.numel():
        raise ValueError("pre-LIDU residency is not a sparse token-to-slot mapping")
    owners[resident_slots] = resident_tokens.int()
    records = torch.stack((sources, destinations, owners[destinations]), dim=1).int()
    # victim与本轮所选token不能相交：不能用修改后的mirror掩盖错误选择。
    if torch.isin(records[:, 2].long(), tokens).any():
        raise ValueError("LIDU evicted a token selected in this call")
    resolved = before[tokens]
    prepared = torch.full((QUERIES, 1, TOPK + TAIL), -1, dtype=torch.int32)
    prepared[:, 0, :TOPK] = torch.where(resolved >= 0, resolved, -tokens.int() - 1)
    tail = sample["tail_slots"].reshape(QUERIES, TAIL).int()
    invalid = tail < 0
    if torch.any(invalid[:, :-1] & ~invalid[:, 1:]):
        raise ValueError("tail must be a valid prefix followed by -1 padding")
    if torch.any((tail >= 0) & ((tail < budget) | (tail >= budget + TAIL))):
        raise ValueError("tail slots must refer to the framework's 256-slot ring")
    prepared[:, 0, TOPK:] = tail
    ordinal = {int(t): i for i, t in enumerate(sources)}
    seen, routes, bounds = set(), [], [0]
    for query in tokens.tolist():
        for token in query:
            if token in ordinal:
                routes.append(ordinal[token] | (0 if token in seen else 0x80000000))
                seen.add(token)
        bounds.append(len(routes))
    return dict(owners=owners.reshape(1, 1, budget), records=records, prepared=prepared,
                offsets=torch.tensor([0, len(sources)], dtype=torch.int32),
                query_offsets=torch.tensor([bounds], dtype=torch.int32),
                routes=torch.tensor(routes, dtype=torch.int64).int())


def validate_ready(sample: dict, device: str, *, inject: str = "none") -> dict:
    """独立HBM副本上执行，返回数据/状态/数值指标。此函数有Host同步，不能测推理性能。"""
    from . import custom_ops_lib as native

    if sample.get("version") != 1:
        raise ValueError("unsupported ready snapshot version")
    reply = prepare_reply(sample)
    data = sample["packed_before"].clone().to(device)
    mirror = sample["mirror_before"].clone().reshape(1, -1).to(device)
    query = sample["query"].to(device)
    if query.shape[0] != QUERIES or query.shape[1] not in (32, 64) or query.shape[2] != 576:
        raise ValueError("ready shadow supports BS1, MTP3, H32/64 only")
    table = torch.arange(data.shape[0], dtype=torch.int32, device=device).reshape(1, -1)
    out = torch.empty((*query.shape[:2], 512), dtype=torch.bfloat16, device=device)
    maximum = torch.empty(1, dtype=torch.float32, device=device)
    total = torch.empty_like(maximum)
    status = torch.empty((1, 4), dtype=torch.int64, device=device)
    payload = sample["payload"].clone()
    if inject != "none" and not payload.numel():
        raise ValueError("fault injection requires a snapshot with nonzero misses")
    if inject == "payload" and payload.numel():
        payload[0, 0] ^= 1
    if inject == "route" and reply["routes"].numel():
        reply["routes"][0] = 0x7fffffff  # 明确非法ordinal，应由kernel status定位。
    native.copy_sfa_mock_create(reply["owners"], mirror.shape[1], device, False)
    try:
        native.copy_sfa_mock_seed(1, reply["offsets"], reply["records"], payload,
                                  reply["query_offsets"], reply["routes"], True, 0)
        torch.ops.nanovllm_dsa.copy_sfa_mtp_c8_out(
            query, data.view(torch.float8_e4m3fn), reply["prepared"].to(device), table,
            torch.tensor([4], dtype=torch.int32, device=device),
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([1], dtype=torch.int64, device=device),
            torch.tensor([[1, 0]], dtype=torch.int64, device=device), mirror, sample["scale"],
            out, maximum, total, status)
        actual, expected = out.cpu().float(), sample["reference"].float()
        delta = (actual - expected).abs()
        bad = ~torch.isclose(actual, expected, atol=0.08, rtol=0.03)
        state = status.cpu().tolist()[0]
        kv_bad = int((data.cpu() != sample["packed_after"]).sum())
        mirror_bad = int((mirror.cpu().reshape(-1) != sample["mirror_after"].reshape(-1)).sum())
        passed = state[0] == 1 and state[1] == 0 and state[2] == len(payload)
        passed = passed and not (kv_bad or mirror_bad or int(bad.sum()))
        return dict(source="ready", path="remote", passed=bool(passed), heads=query.shape[1],
                    misses=len(payload), kv_byte_mismatches=kv_bad, mirror_mismatches=mirror_bad,
                    attention_mismatches=int(bad.sum()), max_abs=float(delta.max()),
                    relative_l2=float(torch.linalg.vector_norm(delta) /
                                      torch.linalg.vector_norm(expected).clamp_min(1e-12)), status=state)
    finally:
        native.copy_sfa_mock_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--inject", choices=("none", "payload", "route"), default="none")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.npu.set_compile_mode(jit_compile=False)
    sample = torch.load(args.snapshot, map_location="cpu", weights_only=True)
    result = validate_ready(sample, args.device, inject=args.inject)
    print("COPY_SFA_SHADOW_REPLAY " + json.dumps(result), flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
