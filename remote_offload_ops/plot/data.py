"""C2/C3 离线数据层：只用标准库，不导入绘图库，不改写采集目录。"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics

HERE = Path(__file__).resolve().parent
UNKNOWN = "unknown"
FILES = {"C2": "sfa_results.csv", "C3": "cpu_session_results.csv"}
C2_METRICS = ("scatter_mean_us", "scatter_native_mean_us", "resident_mean_us",
              "resident_native_mean_us", "scatter_minus_native_mean_us",
              "resident_minus_native_mean_us", "scatter_minus_resident_mean_us")
C3_METRICS = ("prepare_batch_mean_us", "gather_batch_mean_us", "commit_batch_mean_us",
              "batch_total_mean_us")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        if fields:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)


def number(value):
    if value is None or value == "":
        raise ValueError("缺少数值")
    n = float(value)
    if not math.isfinite(n):
        raise ValueError(f"非有限数值: {value}")
    return n


def integer(value):
    n = number(value)
    if not n.is_integer():
        raise ValueError(f"非整数: {value}")
    return int(n)


def scalar(value):
    if value is None or value == "":
        return UNKNOWN
    try:
        return integer(value)
    except (TypeError, ValueError):
        return str(value)


def command_options(command):
    """解析保存的 argv；msprof application 是嵌套的一层 shell 引号，不执行命令。"""
    tokens = list(command)
    apps = [x.split("=", 1)[1] for x in tokens if x.startswith("--application=")]
    if apps:
        if len(apps) != 1:
            raise ValueError("同一profile命令包含多个application")
        tokens = shlex.split(apps[0])
    opts = {}
    i = 0
    while i < len(tokens):
        t = str(tokens[i])
        if t.startswith("--"):
            key, eq, value = t[2:].partition("=")
            if not eq:
                value = str(tokens[i+1]) if i+1 < len(tokens) and not str(tokens[i+1]).startswith("--") else True
                if value is not True:
                    i += 1
            opts[key.replace("-", "_")] = scalar(value)
        i += 1
    return opts


def relevant_hashes(hashes, group):
    # 驱动的矩阵/绘图编辑不改变被测路径；解析器和真实 fixture/实现必须一致。
    common = {"microbench/offload-components/paper_stats.py"}
    if group == "C2":
        exact = common | {"test/test_copy_sfa_mtp_c8.py", "test/_utils.py",
                          "test/copy_sfa_profile.py", "torch_extension/csrc/ops_def_registration.cpp",
                          "torch_extension/csrc/c8_ops_common.h", "torch_extension/csrc/ops_common.h",
                          "torch_extension/csrc/copy_sfa_runtime.h",
                          "aiv_urma/remote_du_protocol.h", "aiv_urma/raw_topk_protocol.h",
                          "hcomm_kernel/raw_ub_hybrid_protocol.h"}
        prefixes = ("csrc/src/copy_sfa", "csrc/src/sparse_tail_attention_mtp_c8/",
                    "torch_extension/csrc/npu_copy_sfa", "torch_extension/csrc/npu_sparse_tail_attention")
    else:
        exact = common | {"test/remote_du_bench.cpp", "test/remote_du_interval_gather.h",
                          "aiv_urma/remote_du_protocol.h"}
        prefixes = ("host_offload/",)
    return {k: v for k, v in hashes.items() if k in exact or k.startswith(prefixes)}


def static_settings(group, row, run, item):
    config = run.get("config", {})
    settings = {"seed": scalar(row.get("seed", config.get("seed")))}
    options = []
    for step in item.get("steps", []):
        options.append(command_options(step.get("command", [])))
    keys = ("source_capacity", "tail_tokens", "tail_start", "miss_pattern", "index_slots",
            "install_owner", "record_order", "resident_slots", "execution", "mirror_backend", "layers") if group == "C2" else (
            "source_capacity", "slots", "union_tokens", "layers", "execution", "workers")
    for key in keys:
        values = {scalar(o[key]) for o in options if key in o}
        if row.get(key, "") != "":
            values.add(scalar(row[key]))
        if len(values) > 1:
            raise ValueError(f"{group}/{row['case_id']} 的 {key} 不一致: {values}")
        settings[key] = next(iter(values), UNKNOWN)
    for o in options:
        for key in ("bs", "heads", "misses", "seed", "warmup", "iterations"):
            if key in o and row.get(key, "") != "" and scalar(row[key]) != o[key]:
                raise ValueError(f"{row['case_id']}: CSV与命令的{key}不符")
    if group == "C2":
        settings["heads"] = integer(row["heads"])
        settings["device"] = scalar(config.get("device"))
        if any(o.get('device', settings['device']) != settings['device'] for o in options):
            raise ValueError(f"{row['case_id']}: 设备与run.json不符")
        settings["no_update_mirror"] = any(o.get("no_update_mirror") for o in options)
        settings["aicpu_overlap"] = any(o.get("aicpu_overlap") for o in options)
        settings["source_layout"] = scalar(row.get("source_layout"))
    else:
        for key in ("du_cpus", "du_sibling_cpus", "du_main_cpu"):
            # 空字符串也是有效的“未绑定”，不能误填成一组默认CPU。
            settings[key] = config[key] if key in config else UNKNOWN
            if key != 'du_main_cpu' and settings[key] not in ('', UNKNOWN) and settings['workers'] != UNKNOWN:
                settings[key] = ','.join(str(settings[key]).split(',')[:integer(settings['workers'])])
        for key in ("source_layout", "cache_mode", "resource_binding", "primary_workers_per_port", "helper_workers_per_port"):
            settings[key] = scalar(row.get(key))
        # concurrency按BS变化，不作为不同BS不能画在同一曲线的理由，但逐行核对。
        values = {o["concurrency"] for o in options if "concurrency" in o}
        settings["concurrency_policy"] = "g16" if values == {2 if integer(row['bs']) > 16 else 1} else str(sorted(values))
        # 命令实际CPU参数优先于manifest；冲突禁止静默合并。
        for option, key in (("cpus", "du_cpus"), ("sibling_cpus", "du_sibling_cpus"), ("main_cpu", "du_main_cpu")):
            for o in options:
                if option in o and str(o[option]) != str(settings[key]):
                    raise ValueError(f"{row['case_id']}: CPU绑定与run.json不符: {key}")
    return settings


def load_inputs(inputs):
    """返回带来源的行；精确副本去重，同一身份内容冲突立即报错。"""
    records, identities, sources, cohorts = [], {}, [], {}
    for source in inputs:
        source = Path(source).resolve()
        run = read_json(source/"run.json")
        cases = read_json(source/"cases.json")
        commands = read_json(source/"commands.json")
        hashes_path = source/"source/hashes.json"
        hashes = read_json(hashes_path) if hashes_path.exists() else {}
        identity = digest({"run": run, "cases": cases, "commands": commands, "hashes": hashes})
        tracked = ["run.json", "cases.json", "commands.json", "matrix.json", "source/hashes.json", *FILES.values()]
        sources.append({"path": str(source), "run_id": run.get("run_id", UNKNOWN),
                        "identity": identity, "files": {name: file_digest(source/name) for name in tracked if (source/name).is_file()}})
        planned = {(c["group"], c["case_id"]): c for c in cases if c["group"] in FILES}
        if len(planned) != sum(c['group'] in FILES for c in cases):
            raise ValueError(f'{source}: cases.json存在重复case')
        command_map = {}
        for item in commands:
            # 早期commands没有group，允许按cases中唯一的case_id关联；不从名字前缀猜测。
            group = item.get('group')
            if group is None:
                matches = {c['group'] for c in cases if c['case_id'] == item['case_id']}
                if len(matches) != 1:
                    raise ValueError(f"{source}: 命令无法唯一关联case: {item['case_id']}")
                group = next(iter(matches))
            if group not in FILES:
                continue
            key = group, item['case_id'], integer(item['repeat'])
            if key in command_map:
                raise ValueError(f'{source}: commands.json重复case/repeat: {key}')
            command_map[key] = item
        loaded = {}
        for group, name in FILES.items():
            path = source/name
            if not path.exists():
                continue
            with path.open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    if row.get("group") != group or (group, row.get("case_id")) not in planned:
                        raise ValueError(f"{path}: CSV行未登记到cases.json: {row.get('case_id')}")
                    key = (group, row["case_id"], integer(row["repeat_id"]))
                    if key in loaded:
                        raise ValueError(f"{path}: 重复case/repeat: {key}")
                    loaded[key] = row
        fixed_fields = ("source_layout", "cache_mode", "resource_binding",
                        "primary_workers_per_port", "helper_workers_per_port", "resident_slots")
        observed = {}
        for group in FILES:
            for field in fixed_fields:
                values = {r[field] for (g, _, _), r in loaded.items() if g == group and r.get(field, "") != ""}
                if len(values) == 1:
                    observed[group, field] = next(iter(values))
        for (group, case_id), case in planned.items():
            for repeat in range(integer(run["config"]["repeats"])):
                key = group, case_id, repeat
                base = {"group": group, "case_id": case_id, "repeat_id": repeat, **case["config"]}
                row = loaded.pop(key, None)
                if row is None:
                    row = {**base, "status": case["status"] if case.get("status") not in (None, "pending") else "missing"}
                else:
                    for k, v in base.items():
                        if k in row and row[k] != "" and scalar(row[k]) != scalar(v):
                            raise ValueError(f"{source}: CSV与case清单不符: {case_id}/{k}")
                    row = {**base, **row}
                # 缺失/失败点继承同run实际记录的固定字段，避免凭空分裂出“未知布局”cohort。
                # 不猜测脚本默认值，也不从另一个run借数据；显式字段始终保留。
                inherited = []
                for field in fixed_fields:
                    if row.get(field, "") == "" and (group, field) in observed:
                        row[field] = observed[group, field]
                        inherited.append(field)
                for k in ("seed", "warmup", "iterations"):
                    row.setdefault(k, run["config"].get(k, ""))
                    if scalar(row[k]) != scalar(run["config"].get(k)):
                        raise ValueError(f"{source}: CSV与run清单不符: {case_id}/{k}")
                # 不将路径纳入行身份：拷贝到另一目录不是新的独立重复。
                uid = f"{identity}:{group}:{case_id}:{repeat}"
                content = digest({k: str(v) for k, v in row.items()})
                if uid in identities:
                    old, old_content = identities[uid]
                    if old_content != content:
                        raise ValueError(f"同一运行身份的结果冲突，禁止选择较快者: {uid}")
                    old["source_paths"].append(str(source))
                    continue
                settings = static_settings(group, row, run, command_map.get(key, {}))
                evidence = relevant_hashes(hashes, group)
                cohort_meta = {"group": group, "settings": settings, "source_hashes": evidence,
                               "platform": run.get("provenance", {}).get("platform", UNKNOWN),
                               "hardware": run.get("hardware", UNKNOWN)}
                cohort = group.lower()+"-"+digest(cohort_meta)[:12]
                cohorts.setdefault(cohort, {**cohort_meta, "id": cohort, "template_config": run["config"], "sources": []})
                if str(source) not in cohorts[cohort]["sources"]:
                    cohorts[cohort]["sources"].append(str(source))
                record = {**row, "cohort": cohort, "source_identity": identity, "row_identity": uid,
                          "source_paths": [str(source)], "requested_repeats": run["config"]["repeats"],
                          "settings": settings, "inherited_fixed_fields": inherited}
                records.append(record)
                identities[uid] = record, content
        if loaded:
            raise ValueError(f"{source}: CSV有超出请求repeat范围的行: {list(loaded)}")
    return records, sources, cohorts


def validate_record(r, matrix):
    """性能无收益不算失败；采样不足、非主配置与非法指标不进入主图。"""
    if r.get("status") != "ok":
        return r.get("status", "missing"), r.get("reason", "")
    try:
        if integer(r["warmup"]) < matrix["warmup"] or integer(r["iterations"]) < matrix["iterations"]:
            return "smoke", "短采样仅作功能/解析诊断"
        if integer(r["warmup"]) != matrix["warmup"] or integer(r["iterations"]) != matrix["iterations"]:
            return "incompatible", "采样配置不属于主表5/50"
        if integer(r.get("valid_samples", 0)) != matrix["iterations"]:
            return "incomplete", "有效样本数不等于50"
        if r.get('union_misses_per_request', '') != '' and integer(r['union_misses_per_request']) != integer(r['misses']):
            return "incomplete", "union miss计数与配置不符"
        if integer(r["seed"]) != matrix["seed"]:
            return "incompatible", "seed不属于主表"
        settings = r["settings"]
        for key, expected in matrix["groups"][r["group"]]["required_settings"].items():
            if settings[key] != expected:
                return "incompatible", f"{key}={settings[key]}，要求{expected}"
        if r["group"] == "C2":
            if integer(r["heads"]) != matrix["groups"]["C2"]["heads"]:
                return "extra", "H64代表点不计入H32主矩阵"
            if settings["no_update_mirror"] or settings["aicpu_overlap"]:
                return "incompatible", "主表需要内置mirror更新，不混入AICPU/关闭更新路径"
            for key, expected in (("execution", "eager"), ("mirror_backend", "copy"), ("layers", 1)):
                if settings[key] not in (UNKNOWN, expected):
                    return "incompatible", f"{key}={settings[key]}"
            metrics = C2_METRICS
        else:
            if settings["concurrency_policy"] != "g16":
                return "incompatible", "不符合G16并发策略"
            if settings["source_layout"] != "fixture_contiguous" or settings["cache_mode"] != "staging":
                return "incompatible", "C3必须使用fixture_contiguous/staging"
            metrics = C3_METRICS
        values = {key: number(r[key]) for key in metrics}
        if any(values[key] < 0 for key in metrics if "minus" not in key):
            raise ValueError("负的绝对时延")
        if r["group"] == "C2":
            if any(values[k] <= 0 for k in metrics if "minus" not in k):
                raise ValueError("SFA时延必须为正")
            for variant in ("scatter", "resident"):
                difference = values[variant+"_mean_us"]-values[variant+"_native_mean_us"]
                if not math.isclose(difference, values[variant+"_minus_native_mean_us"], abs_tol=1e-3, rel_tol=1e-5):
                    raise ValueError("配对差值与均值差不一致")
            if not math.isclose(values["scatter_minus_resident_mean_us"],
                                values["scatter_mean_us"]-values["resident_mean_us"], abs_tol=1e-3, rel_tol=1e-5):
                raise ValueError("Scatter/Resident差值与均值差不一致")
        else:
            subtotal = sum(values[k] for k in C3_METRICS[:3])
            if not math.isclose(subtotal, values["batch_total_mean_us"], abs_tol=.005, rel_tol=1e-5):
                raise ValueError("C3阶段和不等于Total；不能重复叠加G0/G1")
            if r.get('payload_bytes', '') != '' and integer(r['payload_bytes']) != integer(r['bs'])*integer(r['misses'])*656:
                raise ValueError("C3 payload字节与BS/miss不符")
        if integer(r["bs"]) not in matrix["batches"] or integer(r["misses"]) not in matrix["misses"]:
            return "extra", "旧M0/M1000或其它补充点，不计入56点主覆盖"
        return "ok", ""
    except (KeyError, TypeError, ValueError) as e:
        return "incomplete", str(e)


def aggregate(records, matrix, cohorts):
    buckets = defaultdict(list)
    for r in records:
        r["eligibility"], r["eligibility_reason"] = validate_record(r, matrix)
        buckets[(r["cohort"], integer(r["bs"]), integer(r["misses"]))].append(r)
    aggregates, coverage, diagnostics = [], [], []
    for cid, meta in sorted(cohorts.items()):
        for b in matrix["batches"]:
            for m in matrix["misses"]:
                rows = buckets.get((cid, b, m), [])
                valid = [r for r in rows if r["eligibility"] == "ok"]
                counts = {s: sum(r["eligibility"] == s for r in rows) for s in sorted({r["eligibility"] for r in rows})}
                state = ("ok" if valid else next((s for s in ("failed", "incomplete", "smoke", "incompatible", "unsupported") if counts.get(s)), "missing"))
                requested = sum(max(integer(r["requested_repeats"]) for r in rows if r["source_identity"] == identity)
                                for identity in {r["source_identity"] for r in rows})
                base = {"cohort": cid, "group": meta["group"], "bs": b, "misses": m}
                coverage.append({**base, "status": state, "independent_runs": len(valid),
                                 "requested_runs": requested, "repeat_complete": bool(valid) and len(valid) == requested,
                                 "observed_states": json.dumps(counts, sort_keys=True),
                                 "reasons": " | ".join(sorted({r['eligibility_reason'] for r in rows if r['eligibility_reason']}))})
                if not valid:
                    continue
                result = {**base, "n": len(valid), "requested_runs": requested,
                          "repeat_status": "complete" if len(valid) == requested else "partial",
                          "source_rows": " | ".join(r["row_identity"] for r in valid)}
                metrics = C2_METRICS if meta["group"] == "C2" else C3_METRICS
                for key in metrics:
                    values = [number(r[key]) for r in valid]
                    result[key] = statistics.mean(values)
                    result[key+"_std"] = statistics.stdev(values) if len(values) > 1 else ""
                if meta["group"] == "C2":
                    for variant in ("scatter", "resident"):
                        result[variant+"_over_native_pct"] = 100*(result[variant+"_mean_us"]/result[variant+"_native_mean_us"]-1)
                    result["scatter_resident_speedup"] = result["scatter_mean_us"]/result["resident_mean_us"]
                    drift = result["resident_native_mean_us"]-result["scatter_native_mean_us"]
                    result["native_drift_us"] = drift
                    result["native_drift_pct"] = 100*drift/result["scatter_native_mean_us"]
                    diagnostics.append({**base, "n": len(valid), "scatter_native_mean_us": result["scatter_native_mean_us"],
                                        "resident_native_mean_us": result["resident_native_mean_us"],
                                        "native_drift_us": drift, "native_drift_pct": result["native_drift_pct"]})
                else:
                    result["payload_bytes"] = b*m*656
                    result["gather_payload_GBps"] = result["payload_bytes"]/result["gather_batch_mean_us"]/1000 if m and result["gather_batch_mean_us"] > 0 else ""
                aggregates.append(result)
    return aggregates, coverage, diagnostics


def summarize(aggregates, coverage, records, cohorts, matrix):
    total = len(matrix["batches"])*len(matrix["misses"])
    lines = ["# C2/C3 离线覆盖与图表", "", "本工具只读取结果；没有重新采样、调用collect或修改输入。",
             "每个点先取一次进程内50轮均值，再等权汇总独立运行。n=1无误差条，不作重复稳定性结论。",
             "源码哈希不能验证已部署OPP；同机器/同部署构建及相同C3资源仍需人工确认。", ""]
    for cid, meta in sorted(cohorts.items()):
        points = [r for r in aggregates if r["cohort"] == cid]
        cells = [r for r in coverage if r["cohort"] == cid]
        lines += [f"## {cid} ({meta['group']})", "", f"主矩阵覆盖：{len(points)}/{total}；待补 {total-len(points)}。",
                  f"有效独立运行行数：{sum(r['n'] for r in points)}；部分重复点：{sum(r['repeat_status']=='partial' for r in points)}。",
                  "状态计数："+str(dict((s, sum(r['status']==s for r in cells)) for s in sorted({r['status'] for r in cells})))+"。"]
        if meta["group"] == "C2" and points:
            gm = math.exp(statistics.mean(math.log(r["scatter_resident_speedup"]) for r in points))
            lines.append(f"Scatter/Resident几何平均加速比：{gm:.4f}×，观测子集n={len(points)}/{total}（先逐配置求比值；不是全矩阵结论）。")
            lines.append(f"两份Native参考绝对漂移最大值：{max(abs(r['native_drift_us']) for r in points):.4f} μs；不自动归一化。")
        if meta["group"] == "C3":
            lines.append("Prepare/Gather/Commit是整批阶段，不是纯DU/Plan；已汇总CSV不再次叠加G0/G1。")
            if meta['settings']['resource_binding'] != 'explicit_service':
                lines.append("CPU绑定未完整记录/未固定观察线程，不能据此声称核对过8物理核配额。")
        unknown = [k for k, v in meta["settings"].items() if v == UNKNOWN]
        if unknown:
            lines.append("元数据未知（没有推断为测量值）："+", ".join(unknown)+"。")
        if not meta["source_hashes"]:
            lines.append("缺少相关源码hash；来源一致性未验证。")
        lines += ["", "来源目录："+"；".join(meta["sources"]), ""]
    extra = [r for r in records if r["eligibility"] != "ok"]
    lines += ["## 非主表数据", "", f"失败/缺失/短采样/额外点等共{len(extra)}行，逐行见normalized_rows.csv；不补零、不插值、不挑最快。",
              "不同cohort分目录绘图，未覆盖的点见 coverage.csv。",
              "C2跨子运行Scatter/Resident不是配对kernel成本；两份Native及漂移请一起看。", ""]
    return "\n".join(lines)
