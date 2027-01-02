#!/usr/bin/env python3
"""解析 Pool 命令带宽、KVOp/s、阶段时延及端口均衡，或 G0/G1 重叠。"""
import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean, median, pstdev

TIMES = ("first_seen_us", "accepted_us", "completion_post_us", "completion_cqe_us")
TRAFFIC = ("requests", "io_count", "payload_bytes", "metadata_bytes", "completion_bytes", "reply_bytes", "write_wqes")
DETAIL = tuple(f"{phase}_{stat}_us" for phase in (
    "classify_submit", "classify_main_merge", "classify_sibling_wait", "classify_final",
    "sibling_start_delay", "sibling_merge") for stat in ("mean", "max"))
WORKSPACE = tuple(f"index_{phase}_{stat}_us" for phase in (
    "load", "prefetch_prior", "writeback") for stat in ("mean", "max")) + ("index_workspace_hits",)
CLASSIFY = ("classify_union_mean_us", "classify_union_max_us")
STAGES = ("accepted_to_final_post_us", "final_post_to_cqe_us")
# byte/us / 1000 = 十进制 GB/s；token/us = 百万 KVOp/s。
RATE_SPECS = {
    "payload_reply_GBps": ("payload_bytes", "reply_us", 1000.0),
    "payload_total_GBps": ("payload_bytes", "total_us", 1000.0),
    "kv_reply_Mops": ("io_count", "reply_us", 1.0),
    "kv_total_Mops": ("io_count", "total_us", 1.0),
}
LATENCIES = ("total_us", "reply_us", "queue_us") + STAGES + CLASSIFY + DETAIL + WORKSPACE
FIELDS = ("session", "layer", "g0_generation", "g1_generation",
          "g0_queue_us", "g1_queue_us", "arrival_gap_us", "start_gap_us",
          "g0_reply_us", "g1_reply_us", "overlap_us", "overlap_pct",
          "pair_span_us", "idle_gap_us", "post_overlap_us",
          "g0_classify_union_mean_us", "g0_classify_union_max_us",
          "g1_classify_union_mean_us", "g1_classify_union_max_us",
          "g1_seen_before_g0_post", "g1_started_before_g0_cqe") + tuple(
              f"g{group}_{key}" for group in (0,1) for key in DETAIL + TRAFFIC + WORKSPACE)
COMMAND_FIELDS = ("source", "session", "generation", "layer", "group") + TIMES + (
    "queue_us", "reply_us", "total_us") + TRAFFIC + CLASSIFY + WORKSPACE + DETAIL + STAGES + tuple(RATE_SPECS) + (
    "command_kind",)
COMMAND_DISPLAY_FIELDS = ("source", "session", "generation", "layer", "group", "total_us", "reply_us",
                          "queue_us") + TRAFFIC + STAGES + tuple(RATE_SPECS) + CLASSIFY + ("command_kind",)
SEQUENCE_METRICS = ("reply_us", "total_us", "io_count", "payload_reply_GBps") + CLASSIFY
SEQUENCE_FIELDS = ("forward_epoch", "layer", "command_kind", "metric", "expected_ports", "observed_ports",
                   "valid_ports", "complete", "mean", "stddev", "cv_pct", "max_over_mean", "min", "max",
                   "spread", "max_minus_mean", "min_source", "max_source", "missing_sources",
                   "max_source_io_count", "max_source_payload_reply_GBps", "max_source_reply_us",
                   "arrival_skew_us", "completion_skew_us", "last_completion_source")


def payload_kinds_from_config(config):
    """hbm_full_remote_shared：CSV layer 是 payload 层，不是发起选择的 full 层。"""
    if not isinstance(config, dict):
        raise ValueError("模型 config 必须是 JSON 对象")
    text = config if "indexer_types" in config else config.get("text_config", {})
    if not isinstance(text, dict):
        raise ValueError("模型 text_config 必须是 JSON 对象")
    roles = text.get("indexer_types")
    if not isinstance(roles, list) or not roles or any(role not in ("full", "shared") for role in roles):
        raise ValueError("模型 config 需要非空 indexer_types 列表，元素只能为 full/shared")
    if roles[0] != "full":
        raise ValueError("首个 shared 必须有前置 full 层")
    layers = text.get("num_hidden_layers", len(roles))
    if type(layers) is not int or layers != len(roles):
        raise ValueError("num_hidden_layers 必须与 indexer_types 长度相同")
    return {layer: "DU_AND_GATHER" if roles[layer-1] == "full" else "GATHER_ONLY"
            for layer, role in enumerate(roles) if role == "shared"}


def parse_du_layers(value):
    try:
        layers = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--du-layers 需要逗号分隔的非负层号，例如 3,7,11") from exc
    if not layers or any(layer < 0 for layer in layers) or len(set(layers)) != len(layers):
        raise argparse.ArgumentTypeError("--du-layers 层号必须非负且不重复")
    return set(layers)


def label_command_kinds(rows, *, layer_kinds=None, du_layers=None):
    """旧 CSV 无操作码，必须由外部拓扑确定；不凭计时缺失或零值猜操作。"""
    if layer_kinds is not None and du_layers is not None:
        raise ValueError("模型拓扑与显式 DU 层号不能同时指定")
    for row in rows:
        if du_layers is not None:
            row["command_kind"] = "DU_AND_GATHER" if row["layer"] in du_layers else "GATHER_ONLY"
        else:
            row["command_kind"] = (layer_kinds or {}).get(row["layer"], "UNKNOWN")


def traffic_fields(raw):
    # 旧CSV无计数时留空；尤其不能将未知miss误报为零miss。
    return {key: int(raw[key]) if raw.get(key) not in (None, "") else None for key in TRAFFIC}


def analyze_commands(rows, warmup_steps=0):
    """每条网络命令一行，不要求 G1；queue 含 Start 校验/发布，不是纯调度等待。"""
    commands = {}
    for raw in rows:
        row = {key: int(raw[key]) for key in ("session", "generation", "layer", "group")}
        row.update({key: float(raw[key]) if raw.get(key) not in (None, "") else None for key in TIMES})
        row.update(traffic_fields(raw))
        row.update({key: float(raw[key]) if raw.get(key) not in (None, "") else None
                    for key in CLASSIFY + DETAIL + WORKSPACE})
        key = row["session"], row["layer"], row["group"], row["generation"]
        if any(row[name] is not None and (not isfinite(row[name]) or row[name] < 0)
               for name in TRAFFIC + CLASSIFY + DETAIL + WORKSPACE):
            raise ValueError(f"计数或阶段计时为负数/非有限值: {key}")
        if key in commands:
            raise ValueError(f"重复 session/layer/group/generation: {key}")
        commands[key] = row
    result, skipped, incomplete = [], 0, 0
    rounds = defaultdict(int)
    for key, row in sorted(commands.items()):
        rounds[key[:3]] += 1
        if rounds[key[:3]] <= warmup_steps:
            skipped += 1
            continue
        times = [row[t] for t in TIMES]
        if any(t is None for t in times):
            incomplete += 1
            continue
        if not all(isfinite(t) for t in times) or times != sorted(times):
            raise ValueError(f"时间戳非单调或无效: {key}")
        seen, accepted, post, cqe = times
        row.update(queue_us=accepted-seen, reply_us=cqe-accepted, total_us=cqe-seen,
                   accepted_to_final_post_us=post-accepted, final_post_to_cqe_us=cqe-post)
        for name, (quantity, duration, scale) in RATE_SPECS.items():
            row[name] = (row[quantity] / (row[duration] * scale)
                         if row[quantity] is not None and row[duration] > 0 else None)
        result.append(row)
    return result, skipped, incomplete


def distribution(values):
    """线性插值分位数；空样本不是零时延/零带宽。"""
    values = sorted(values)
    def percentile(q):
        pos = (len(values)-1)*q
        lo = int(pos)
        return values[lo] + (values[min(lo+1, len(values)-1)]-values[lo])*(pos-lo)
    return dict(samples=len(values), mean=fmean(values) if values else None,
                **{f"p{q}": percentile(q/100) if values else None for q in (50, 95, 99)},
                max=values[-1] if values else None)


def command_summary(rows):
    summary = dict(commands=len(rows), traffic={}, rates={}, latency={}, classify={})
    for key in TRAFFIC:
        values = [row[key] for row in rows if row[key] is not None]
        summary["traffic"][key] = dict(samples=len(values),
            total=sum(values) if values or not rows else None)
    summary["zero_payload_commands"] = sum(row["payload_bytes"] == 0 for row in rows)
    for key in LATENCIES:
        summary["latency"][key] = distribution(row[key] for row in rows if row[key] is not None)
    for key in CLASSIFY:
        values = [row[key] for row in rows if row[key] is not None]
        summary["classify"][key] = dict(recorded=len(values), missing=len(rows)-len(values),
            zero=values.count(0), positive=distribution(value for value in values if value > 0))
    for key, (quantity, duration, scale) in RATE_SPECS.items():
        valid = [row for row in rows if row[key] is not None]
        rate = distribution(row[key] for row in valid)
        rate.update(service_weighted=(sum(row[quantity] for row in valid) /
                    (sum(row[duration] for row in valid) * scale) if valid else None),
                    unknown_commands=sum(row[quantity] is None for row in rows),
                    zero_duration_commands=sum(row[quantity] is not None and row[duration] == 0 for row in rows))
        summary["rates"][key] = rate
    return summary


def fmt(value):
    if value is None:
        return "NA"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def complete_total(summary, key):
    """部分计数缺失时不能把已知子集误当作端口完整负载。"""
    traffic = summary["traffic"][key]
    return traffic["total"] if traffic["samples"] == summary["commands"] else None


def port_balance(summaries):
    metrics = {
        "commands": lambda s: s["commands"],
        "io_count_total": lambda s: complete_total(s, "io_count"),
        "payload_bytes_total": lambda s: complete_total(s, "payload_bytes"),
        **{key: lambda s, key=key: s["rates"][key]["service_weighted"] for key in RATE_SPECS},
        "reply_p95_us": lambda s: s["latency"]["reply_us"]["p95"],
        "total_p95_us": lambda s: s["latency"]["total_us"]["p95"],
        "classify_union_mean_p50_us": lambda s: s["classify"]["classify_union_mean_us"]["positive"]["p50"],
        "classify_union_max_p95_us": lambda s: s["classify"]["classify_union_max_us"]["positive"]["p95"],
    }
    result = {}
    for key, get in metrics.items():
        values = [(source, get(summary)) for source, summary in summaries]
        valid = [(source, value) for source, value in values if value is not None]
        average = fmean(value for _, value in valid) if valid else None
        low = min(valid, key=lambda item: item[1]) if valid else (None, None)
        high = max(valid, key=lambda item: item[1]) if valid else (None, None)
        comparable = len(valid) >= 2 and average > 0
        result[key] = dict(valid_ports=len(valid), missing_ports=len(values)-len(valid), mean=average,
            cv_pct=100*pstdev(value for _, value in valid)/average if comparable else None,
            max_over_mean=high[1]/average if comparable else None,
            min=low[1], min_source=low[0], max=high[1], max_source=high[0])
    return result


def print_port_comparison(summaries, kind="ALL"):
    print(f"KVGET_PORT_SERVICE_TABLE rates=service_weighted_GBps_and_MKVOp_per_s NOT_machine_throughput kind={kind}")
    print("source\tcommands\tio_count_total\tpayload_bytes_total\tpayload_known\tio_known\tzero_payload\t" +
          "\t".join(RATE_SPECS))
    for source, summary in summaries:
        values = (source, summary["commands"], complete_total(summary, "io_count"),
                  complete_total(summary, "payload_bytes"), summary["traffic"]["payload_bytes"]["samples"],
                  summary["traffic"]["io_count"]["samples"], summary["zero_payload_commands"],
                  *(summary["rates"][key]["service_weighted"] for key in RATE_SPECS))
        print("\t".join(fmt(value) for value in values))
    print(f"KVGET_PORT_LATENCY_TABLE unit=us classify=positive_recorded_samples_NOT_whole_DU kind={kind}")
    print("source\ttotal_p50\ttotal_p95\ttotal_p99\treply_p50\treply_p95\treply_p99\t"
          "classify_mean_positive_n\tclassify_mean_positive_p50\tclassify_mean_positive_p95\t"
          "classify_max_positive_n\tclassify_max_positive_p50\tclassify_max_positive_p95")
    for source, summary in summaries:
        values = (source, *(summary["latency"][key][f"p{q}"] for key in ("total_us", "reply_us") for q in (50, 95, 99)),
                  *(summary["classify"][key]["positive"][stat] for key in CLASSIFY for stat in ("samples", "p50", "p95")))
        print("\t".join(fmt(value) for value in values))
    for key, stats in port_balance(summaries).items():
        print(f"KVGET_PORT_BALANCE metric={key} " + " ".join(f"{name}={fmt(value)}" for name, value in stats.items()) +
              f" scope=whole_run_NOT_step_layer kind={kind}")
    print("KVGET_NOTES GBps=decimal_payload_GB/s Mops=million_KV_token_IO/s; "
          "均衡CV为变异系数(总体标准差/均值)，不是covariance；不足2端口或均值为0时NA。\n"
          "服务带宽不是并发整体吞吐；queue可能包含自动shared内部排队；"
          "accepted_to_final_post包含流水中的传输，final_post_to_cqe含CQ观察延迟，不是纯CPU/纯网络分解。")


def print_command_summary(rows, label, kind="ALL"):
    summary = command_summary(rows)
    print(f"KVGET_LATENCY source={label} commands={len(rows)} kind={kind}")
    for key, stats in summary["latency"].items():
        if stats["samples"]:
            print(f"{key} " + " ".join(f"{name}={fmt(value)}" for name, value in stats.items()))
    counted = [row for row in rows if all(row[key] is not None for key in TRAFFIC)]
    totals = " ".join(f"{key}_total={fmt(sum(row[key] for row in counted) if counted or not rows else None)}"
                      for key in TRAFFIC)
    print(f"KVGET_TRAFFIC source={label} counted_commands={len(counted)} "
          f"unknown_commands={len(rows)-len(counted)} {totals} kind={kind}")
    for key, stats in summary["rates"].items():
        print(f"KVGET_RATE source={label} metric={key} " + " ".join(f"{name}={fmt(value)}" for name, value in stats.items()) +
              f" kind={kind}")
    for key, stats in summary["classify"].items():
        positive = stats["positive"]
        print(f"KVGET_DU source={label} metric={key} recorded={stats['recorded']} missing={stats['missing']} "
              f"zero={stats['zero']} positive={positive['samples']} " +
              " ".join(f"positive_{name}={fmt(positive[name])}" for name in ("mean", "p50", "p95", "p99", "max")) +
              f" kind={kind}")
    return summary


def infer_network_groups(raw_rows, num_layers, forced=None):
    """校验真实框架的 generation 编码，不用文件行号或完整命令序号填补缺失轮次。"""
    if len({int(row["session"]) for row in raw_rows}) > 1:
        raise ValueError("逐次均衡要求每个文件只有一个session；请先按session拆分不同运行/重连")
    if not raw_rows:
        return forced
    candidates = []
    for groups in (1, 2) if forced is None else (forced,):
        period = ((num_layers * groups + 7) // 8) * 8
        if all(0 <= int(row["layer"]) < num_layers and 0 <= int(row["group"]) < groups and
               int(row["generation"]) > 0 and
               (int(row["generation"])-1) % period == int(row["layer"])*groups+int(row["group"])
               for row in raw_rows):
            candidates.append(groups)
    if not candidates:
        raise ValueError("generation与层数/network groups不匹配；不能按当前remote_shared编码还原forward epoch")
    if len(candidates) != 1:
        raise ValueError("无法唯一推断network groups，请显式指定--network-groups 1或2")
    return candidates[0]


def sequence_balance(rows, sources, layouts, num_layers, same_host_clock=False):
    """先按同一forward epoch/layer比较端口；G0/G1合为端口层级区间，不加并行时长。"""
    cohorts = defaultdict(dict)
    port_layers = defaultdict(list)
    for row in rows:
        groups = layouts[row["source"]]
        period = ((num_layers * groups + 7) // 8) * 8
        epoch = (row["generation"]-1) // period
        port_layers[epoch, row["layer"], row["source"]].append(row)
    for (epoch, layer, source), commands in port_layers.items():
        key = epoch, layer, commands[0]["command_kind"]
        cohort = cohorts[key]  # 即使所有端口都缺G1，也保留这个不完整cohort。
        groups = layouts[source]
        if len(commands) != groups or {r["group"] for r in commands} != set(range(groups)):
            continue
        seen = min(r["first_seen_us"] for r in commands)
        accepted = min(r["accepted_us"] for r in commands)
        cqe = max(r["completion_cqe_us"] for r in commands)
        combined = dict(reply_us=cqe-accepted, total_us=cqe-seen)
        for quantity in ("io_count", "payload_bytes"):
            combined[quantity] = (sum(r[quantity] for r in commands)
                                  if all(r[quantity] is not None for r in commands) else None)
        combined["payload_reply_GBps"] = (combined["payload_bytes"] / (combined["reply_us"]*1000)
            if combined["payload_bytes"] is not None and combined["reply_us"] > 0 else None)
        combined["classify_union_max_us"] = (max(r["classify_union_max_us"] for r in commands)
            if all(r["classify_union_max_us"] is not None for r in commands) else None)
        if len(commands) == 1:
            combined["classify_union_mean_us"] = commands[0]["classify_union_mean_us"]
        else:
            known = all(r["classify_union_mean_us"] is not None and r["requests"] is not None for r in commands)
            requests = sum(r["requests"] for r in commands) if known else 0
            combined["classify_union_mean_us"] = (sum(r["classify_union_mean_us"]*r["requests"] for r in commands) /
                                                  requests if requests else None)
        # session为该Pool进程steady_clock起点ns；不将大整数绝对时间先转float。
        session = commands[0]["session"]
        combined["seen_ns"] = session + round(seen*1000)
        combined["cqe_ns"] = session + round(cqe*1000)
        cohort[source] = combined
    result = []
    for (epoch, layer, kind), cohort in sorted(cohorts.items()):
        for metric in SEQUENCE_METRICS:
            if metric in CLASSIFY and kind == "GATHER_ONLY":
                continue
            values = [(source, r[metric]) for source, r in sorted(cohort.items()) if r[metric] is not None]
            low = min(values, key=lambda item: item[1]) if values else (None, None)
            high = max(values, key=lambda item: item[1]) if values else (None, None)
            average = fmean(value for _, value in values) if values else None
            stddev = pstdev(value for _, value in values) if len(values) >= 2 else None
            comparable = len(values) >= 2 and average > 0
            maximum = cohort.get(high[0], {})
            valid_sources = {source for source, _ in values}
            clock_known = same_host_clock and len(cohort) == len(sources) and len(cohort) >= 2
            result.append(dict(forward_epoch=epoch, layer=layer, command_kind=kind, metric=metric,
                expected_ports=len(sources), observed_ports=len(cohort), valid_ports=len(values),
                complete=int(len(values) == len(sources) and len(values) >= 2),
                mean=average, stddev=stddev, cv_pct=100*stddev/average if comparable else None,
                max_over_mean=high[1]/average if comparable else None, min=low[1], max=high[1],
                spread=high[1]-low[1] if values else None,
                max_minus_mean=high[1]-average if values else None, min_source=low[0], max_source=high[0],
                missing_sources="|".join(source for source in sources if source not in valid_sources),
                max_source_io_count=maximum.get("io_count"),
                max_source_payload_reply_GBps=maximum.get("payload_reply_GBps"),
                max_source_reply_us=maximum.get("reply_us"),
                arrival_skew_us=(max(r["seen_ns"] for r in cohort.values())-
                                 min(r["seen_ns"] for r in cohort.values()))/1000 if clock_known else None,
                completion_skew_us=(max(r["cqe_ns"] for r in cohort.values())-
                                    min(r["cqe_ns"] for r in cohort.values()))/1000 if clock_known else None,
                last_completion_source=max(cohort, key=lambda s: cohort[s]["cqe_ns"]) if clock_known else None))
    return result


def print_sequence_balance(rows):
    print("KVGET_SEQUENCE_NOTES scope=forward_epoch_layer "
          "G0_G1=earliest_start_to_latest_CQE_NOT_sum; "
          "仅全端口且指标齐全的cohort纳入汇总；max_minus_mean不是已证实的MoE阻塞或可实现收益。")
    for kind in sorted({row["command_kind"] for row in rows}):
        for metric in SEQUENCE_METRICS:
            subset = [row for row in rows if row["command_kind"] == kind and row["metric"] == metric]
            if not subset:
                continue
            complete = [row for row in subset if row["complete"]]
            for stat in ("cv_pct", "spread", "max_minus_mean", "max_over_mean", "max",
                         "arrival_skew_us", "completion_skew_us"):
                stats = distribution(row[stat] for row in complete if row[stat] is not None)
                print(f"KVGET_SEQUENCE_BALANCE kind={kind} metric={metric} statistic={stat} "
                      f"cohorts={len(subset)} complete={len(complete)} incomplete={len(subset)-len(complete)} " +
                      " ".join(f"{key}={fmt(value)}" for key, value in stats.items()))
            if metric in ("reply_us", "total_us", "classify_union_max_us"):
                for rank_by in ("cv_pct", "max_minus_mean"):
                    ranked = sorted((row for row in complete if row[rank_by] is not None),
                                    key=lambda row: row[rank_by], reverse=True)[:5]
                    for row in ranked:
                        print(f"KVGET_SEQUENCE_SLOW rank_by={rank_by} " +
                              " ".join(f"{key}={fmt(value)}" for key, value in row.items()))
    if not rows:
        print("KVGET_SEQUENCE_WARNING 没有保留的逐层cohort，检查warmup及输入窗口。")
    elif not any(row["complete"] for row in rows):
        print("KVGET_SEQUENCE_WARNING 没有全端口且指标齐全的cohort；不能据部分端口判断整体逐次均衡。")


def analyze(rows, warmup_steps=0):
    pairs = defaultdict(dict)
    for raw in rows:
        row = {key: int(raw[key]) for key in ("session", "generation", "layer", "group")}
        if row["group"] not in (0, 1):
            raise ValueError("仅支持 G0/G1")
        row.update({key: float(raw[key]) if raw[key] != "" else None for key in TIMES})
        for key in CLASSIFY + DETAIL + WORKSPACE:
            row[key] = float(raw[key]) if raw.get(key) else None
        row.update(traffic_fields(raw))
        # 当前客户端 g1.generation == g0.generation + 1；不能按日志相邻行配对。
        key = row["session"], row["layer"], row["generation"] - row["group"]
        if row["group"] in pairs[key]:
            raise ValueError(f"重复 session/layer/generation/group: {key}")
        pairs[key][row["group"]] = row
    result, skipped, incomplete = [], 0, 0
    rounds = defaultdict(int)
    for (session, layer, pair), groups in sorted(pairs.items()):
        key = session, layer
        rounds[key] += 1
        if rounds[key] <= warmup_steps:
            skipped += 1
            continue
        if set(groups) != {0, 1} or any(groups[g][t] is None for g in groups for t in TIMES):
            incomplete += 1
            continue
        a, b = groups[0], groups[1]
        for row in (a, b):
            times = [row[t] for t in TIMES]
            if times != sorted(times):
                raise ValueError(f"时间戳非单调: session={session} layer={layer} pair={pair}")
        start0, start1 = a["accepted_us"], b["accepted_us"]
        end0, end1 = a["completion_cqe_us"], b["completion_cqe_us"]
        dur0, dur1 = end0-start0, end1-start1
        overlap = max(0.0, min(end0, end1)-max(start0, start1))
        span = max(end0, end1)-min(start0, start1)
        result.append(dict(
            session=session, layer=layer, g0_generation=a["generation"], g1_generation=b["generation"],
            g0_queue_us=start0-a["first_seen_us"], g1_queue_us=start1-b["first_seen_us"],
            arrival_gap_us=b["first_seen_us"]-a["first_seen_us"], start_gap_us=start1-start0,
            g0_reply_us=dur0, g1_reply_us=dur1, overlap_us=overlap,
            overlap_pct=100*overlap/min(dur0, dur1) if min(dur0, dur1)>0 else 0.0,
            pair_span_us=span, idle_gap_us=max(0.0, span-(dur0+dur1-overlap)),
            post_overlap_us=max(0.0, min(a["completion_post_us"], b["completion_post_us"])-max(start0, start1)),
            g0_classify_union_mean_us=a["classify_union_mean_us"],
            g0_classify_union_max_us=a["classify_union_max_us"],
            g1_classify_union_mean_us=b["classify_union_mean_us"],
            g1_classify_union_max_us=b["classify_union_max_us"],
            g1_seen_before_g0_post=int(b["first_seen_us"]<a["completion_post_us"]),
            g1_started_before_g0_cqe=int(start1<end0),
        ))
        for group, row in enumerate((a,b)):
            result[-1].update({f"g{group}_{key}": row[key] for key in DETAIL + TRAFFIC + WORKSPACE})
    return result, skipped, incomplete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="Pool --du-overlap-csv 输出；逐命令模式支持多个端口文件")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-command", action="store_true", help="逐命令时延/GBps/MKVOp/s及端口均衡，支持只有G0；不增加Pool打点")
    parser.add_argument("--print-all", action="store_true", help="配合--per-command打印全部完整命令，不只显示最慢10条")
    parser.add_argument("--warmup-steps", type=int, help="跳过前N轮；逐命令默认1，按文件/session/layer/group；重叠默认0，按session/layer")
    kinds = parser.add_mutually_exclusive_group()
    kinds.add_argument("--model-config", type=Path, help="hbm_full_remote_shared 的模型config.json；每组首个shared为DU_AND_GATHER，后续为GATHER_ONLY")
    kinds.add_argument("--du-layers", type=parse_du_layers, help="显式指定CSV中DU_AND_GATHER的payload层号（不是full源层），例如3,7,11；其它层视为GATHER_ONLY")
    parser.add_argument("--sequence-balance", action="store_true", help="同一次运行、共同forward epoch的端口，先算每个epoch/layer的跨端口离散度，再聚合")
    parser.add_argument("--num-layers", type=int, help="逐次分析的target层数；有--model-config时自动读取")
    parser.add_argument("--network-groups", type=int, choices=(1, 2), help="连接固定network groups；通常自动校验推断，歧义时显式指定")
    parser.add_argument("--sequence-output", type=Path, help="逐epoch/layer离散度CSV；默认在--output文件名后加_sequence")
    parser.add_argument("--same-host-clock", action="store_true", help="确认全部CSV来自同一主机/时钟域，额外比较Pool观察的到达/完成时间偏斜")
    args = parser.parse_args()
    if args.warmup_steps is None:
        args.warmup_steps = 1 if args.per_command else 0
    if args.warmup_steps < 0:
        parser.error("--warmup-steps 必须非负")
    if args.print_all and not args.per_command:
        parser.error("--print-all 需要 --per-command")
    if not args.per_command and len(args.input) != 1:
        parser.error("多个输入文件需要 --per-command")
    if not args.per_command and (args.model_config is not None or args.du_layers is not None):
        parser.error("--model-config/--du-layers 需要 --per-command")
    if args.sequence_balance and (not args.per_command or len(args.input) < 2):
        parser.error("--sequence-balance 需要 --per-command 和至少两个端口文件")
    if not args.sequence_balance and (args.num_layers is not None or args.network_groups is not None or
                                      args.sequence_output is not None or args.same_host_clock):
        parser.error("--num-layers/--network-groups/--sequence-output/--same-host-clock 需要 --sequence-balance")
    if len({path.resolve() for path in args.input}) != len(args.input):
        parser.error("不能重复输入同一个文件")
    args.output = args.output or Path("du_get_latency.csv" if args.per_command else "du_overlap_summary.csv")
    protected = {path.resolve() for path in args.input}
    layer_kinds = None
    model_layers = None
    if args.model_config is not None:
        protected.add(args.model_config.resolve())
        try:
            with args.model_config.open() as f:
                config = json.load(f)
                layer_kinds = payload_kinds_from_config(config)
                text = config if "indexer_types" in config else config["text_config"]
                model_layers = len(text["indexer_types"])
        except (OSError, ValueError) as exc:
            parser.error(f"不能读取模型层拓扑: {exc}")
    if args.output.resolve() in protected:
        parser.error("输出不能覆盖原始时间线或模型config")
    if args.sequence_balance:
        if args.num_layers is not None and (args.num_layers <= 0 or
                                            model_layers is not None and args.num_layers != model_layers):
            parser.error("--num-layers 必须为正数且与模型config一致")
        args.num_layers = args.num_layers or model_layers
        if args.num_layers is None:
            parser.error("逐次分析需要 --model-config 或 --num-layers，不从已观察的最大layer猜总层数")
        args.sequence_output = args.sequence_output or args.output.with_name(args.output.stem+"_sequence.csv")
        if args.sequence_output.resolve() in protected | {args.output.resolve()}:
            parser.error("逐次输出不能覆盖输入、模型config或逐命令输出")
        print("KVGET_SEQUENCE_ALIGNMENT assumption=one_run_common_forward_epoch "
              "generation=epoch*align8(layers*network_groups)+layer*network_groups+group+1 "
              f"same_host_clock={int(args.same_host_clock)}; 不按连接序号或保留命令行号配对。")
    if args.per_command:
        mode = "model_config" if layer_kinds is not None else "du_layers" if args.du_layers is not None else "none"
        print(f"KVGET_CLASSIFICATION source={mode} warmup_steps={args.warmup_steps} "
              "CSV_layer=payload_layer NOT_full_source_layer")
        if mode == "none":
            print("KVGET_WARNING 未提供层拓扑，command_kind=UNKNOWN；不将Classify零值或缺失当作纯Gather。")
        print("KVGET_FOCUS GATHER_ONLY: reply_us与服务速率含gather/回包，不是纯memcpy；"
              "DU_AND_GATHER: Classify计时不是完整DU；不做总时延减Gather的估计。")
    result, skipped, incomplete = [], 0, 0
    summaries = []
    layouts = {}
    for path in args.input:
        with path.open(newline="") as f:
            raw_rows = list(csv.DictReader(f)) if args.sequence_balance else csv.DictReader(f)
            if args.sequence_balance:
                try:
                    layouts[str(path)] = infer_network_groups(raw_rows, args.num_layers, args.network_groups)
                except ValueError as exc:
                    parser.error(f"{path}: {exc}")
                print(f"KVGET_SEQUENCE_LAYOUT source={path} layers={args.num_layers} "
                      f"network_groups={fmt(layouts[str(path)])}")
            rows, s, n = (analyze_commands if args.per_command else analyze)(raw_rows, args.warmup_steps)
        if args.per_command:
            label_command_kinds(rows, layer_kinds=layer_kinds, du_layers=args.du_layers)
            for row in rows:
                row["source"] = str(path)
            summaries.append((str(path), print_command_summary(rows, str(path))))
            print(f"KVGET_INPUT source={path} commands={len(rows)} warmup_skipped={s} incomplete={n}")
        result.extend(rows); skipped += s; incomplete += n
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMMAND_FIELDS if args.per_command else FIELDS)
        writer.writeheader()
        for row in result:
            writer.writerow({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in row.items()})
    if args.per_command:
        print(f"KVGET_LATENCY_SAVED commands={len(result)} warmup_skipped={skipped} incomplete={incomplete} output={args.output}")
        if len(args.input)>1:
            print_command_summary(result, "ALL")
        print_port_comparison(summaries)
        if layer_kinds is not None or args.du_layers is not None:
            for kind in ("DU_AND_GATHER", "GATHER_ONLY", "UNKNOWN"):
                subset = [row for row in result if row["command_kind"] == kind]
                if kind == "UNKNOWN" and not subset:
                    continue
                if kind == "UNKNOWN":
                    print("KVGET_WARNING 存在模型shared拓扑之外的layer；单列UNKNOWN，不混入Gather/DU统计。")
                print_command_summary(subset, "ALL", kind)
                print_port_comparison([(str(path), command_summary([
                    row for row in subset if row["source"] == str(path)])) for path in args.input], kind)
        if args.sequence_balance:
            sequences = sequence_balance(result, [str(path) for path in args.input], layouts,
                                         args.num_layers, args.same_host_clock)
            with args.sequence_output.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=SEQUENCE_FIELDS)
                writer.writeheader()
                for row in sequences:
                    writer.writerow({key: fmt(value) if value is not None else "" for key, value in row.items()})
            print_sequence_balance(sequences)
            print(f"KVGET_SEQUENCE_SAVED rows={len(sequences)} output={args.sequence_output}")
        if args.print_all:
            displayed = sorted(result, key=lambda row: (row["source"], row["session"], row["first_seen_us"], row["generation"]))
        else:
            displayed = sorted(result, key=lambda row: row["total_us"], reverse=True)[:10]
        for row in displayed:
            fields = []
            for key in COMMAND_DISPLAY_FIELDS:
                fields.append(f"{key}={fmt(row[key])}")
            print(("KVGET_COMMAND " if args.print_all else "KVGET_SLOW ") + " ".join(fields))
        return
    print(f"DU_OVERLAP pairs={len(result)} warmup_skipped={skipped} incomplete_pairs={incomplete} output={args.output}")
    if result:
        for key in ("g0_reply_us", "g1_reply_us", "arrival_gap_us", "start_gap_us",
                    "g0_queue_us", "g1_queue_us", "overlap_us", "overlap_pct", "pair_span_us", "idle_gap_us",
                    "g0_classify_union_mean_us", "g0_classify_union_max_us",
                    "g1_classify_union_mean_us", "g1_classify_union_max_us") + tuple(
                        f"g{g}_{key}" for g in (0,1) for key in DETAIL + WORKSPACE):
            values = [row[key] for row in result if row[key] is not None]
            if values:
                print(f"{key} p50={median(values):.3f}")
    else:
        print("没有完整 G0/G1 配对；确认 BS32、Pool 已停止/重连落盘，以及 warmup 设置。")


if __name__ == "__main__":
    main()
