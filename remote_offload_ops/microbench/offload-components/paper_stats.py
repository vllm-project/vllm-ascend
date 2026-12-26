"""论文组件实验的纯离线解析；不导入torch，不猜测MIX任务的时间邻近关系。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
import math
from pathlib import Path
import re
import statistics


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def column(fields, aliases, required=False):
    matches = [f for f in fields if norm(f) in {norm(a) for a in aliases}]
    if len(matches) > 1:
        raise ValueError(f"列名有歧义：{matches}")
    if required and not matches:
        raise ValueError(f"缺少列：{aliases}")
    return matches[0] if matches else None


def time_column(fields, aliases):
    matches = [f for f in fields if any(norm(f).removesuffix(u) == norm(a)
               for a in aliases for u in ("us", "ns", "ms", ""))]
    if len(matches) != 1:
        raise ValueError(f"时间列缺失/歧义：{aliases}: {matches}")
    f = matches[0]
    unit = norm(f)
    scale = .001 if unit.endswith("ns") else 1000. if unit.endswith("ms") else 1.
    return f, scale


@dataclass(frozen=True)
class Invocation:
    name: str
    device: str
    stream: str
    task: str
    start: float
    end: float
    source_rows: tuple
    clock_origin_us: str = "0"


def operator_name(name):
    n = norm(name)
    for token, out in (("a5fusedlimanagemtpc8", "lim"),
                       ("a5quantlightningindexersorted", "lis"),
                       ("a5copysfamtpc8", "copy"), ("a5sparsetailattentionmtpc8", "native")):
        if token in n:
            return out
    if "quantlightningindexer" in n and "sorted" not in n:
        return "li"
    return None


def read_invocations(directory, *, operators=None, leading_stream=False,
                     classifier=operator_name, single_task_per_launch=False):
    path = Path(directory)
    files = [path] if path.is_file() else sorted(path.rglob("task_time*.csv"))
    if not files and path.is_dir():
        files = sorted(path.rglob("op_summary*.csv"))
    if len(files) != 1:
        raise ValueError(f"需要单设备一份导出CSV，而非拼接/自动截取：{files}")
    grouped = {}
    with files[0].open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(line for line in stream if line.strip())
        fields = reader.fieldnames or []
        names = [f for f in fields if norm(f) in ("kernelname", "opname", "optype", "taskname")]
        if not names:
            raise ValueError("缺少算子名称列")
        start_key, start_scale = time_column(fields, ("Task Start Time", "Start Time", "Task Start"))
        duration_key, duration_scale = time_column(fields, ("Task Duration", "Duration", "Task Time"))
        device_key = column(fields, ("Device ID", "device_id"))
        stream_key = column(fields, ("Stream ID", "stream_id"), True)
        task_key = column(fields, ("Task ID", "task_id"))
        op_key = column(fields, ("Op ID", "op_id"))
        kind_key = column(fields, ("Kernel Type",)) or column(fields, ("Task Type", "Accelerator Core"))
        origin=None
        for ordinal, row in enumerate(reader):
            name = " ".join(row.get(f, "") for f in names)
            op = classifier(name)
            if op is None or (operators is not None and op not in operators):
                continue
            absolute=Decimal(row[start_key])*Decimal(str(start_scale))
            if not absolute.is_finite(): raise ValueError('无效设备开始时间')
            if origin is None: origin=absolute
            start, duration = float(absolute-origin), float(row[duration_key])*duration_scale
            if not all(math.isfinite(x) for x in (start, duration)) or duration < 0:
                raise ValueError("无效设备时间")
            device, sid = row.get(device_key, "0"), row[stream_key]
            # Task ID标识一次调用；某些导出的Op ID只是静态节点，不能优先用于归并。
            valid=lambda v: bool(v and v.strip().lower() not in ('n/a','na','none','-1'))
            identity = next((row.get(k,'') for k in (task_key,op_key) if k and valid(row.get(k,''))), '')
            kind = norm(row.get(kind_key, ""))
            if "mix" in kind and not identity:
                raise ValueError("MIX导出缺少调用身份，不能按2us邻近猜测；请导出含Task ID/Op ID的CSV")
            if single_task_per_launch:
                if "mix" in kind:
                    raise ValueError("单任务解析不接受MIX kernel")
                # ACL Graph replay可能复用Task ID；单AIV算子每行就是一次执行。
                key = (device, sid, op, ordinal)
            else:
                key = (device, sid, op, identity or f"row:{ordinal}")
            grouped.setdefault(key, []).append((start, start+duration, kind, ordinal, name, identity))
    if leading_stream and grouped:
        # C2混合会话的legacy在独立流先执行。必须在MIX归并前隔离，
        # 以免后面的Graph replay重复task ID污染legacy样本。
        first = min(grouped, key=lambda key: min(r[0] for r in grouped[key]))
        same = {key: rows for key,rows in grouped.items() if key[:2] == first[:2]}
        start_other = min((r[0] for key,rows in grouped.items() if key not in same for r in rows),
                          default=math.inf)
        if any(r[0] >= start_other for rows in same.values() for r in rows):
            raise ValueError("设备任务首流不是独立的前缀")
        grouped = same
    split_mix=any(r[2] in ('mixaiv','kernelmixaiv') for rows in grouped.values() for r in rows)
    calls = []
    for (device, sid, op, identity), rows in grouped.items():
        if len(rows) > 2 or (len(rows) == 2 and
                {r[2] for r in rows} not in ({"mixaic", "mixaiv"}, {"kernelmixaic", "kernelmixaiv"})):
            raise ValueError(f"调用ID不唯一或无法可靠合并：{device}/{sid}/{identity}")
        if len(rows) == 1 and (rows[0][2] in ("mixaiv","kernelmixaiv") or
                (split_mix and rows[0][2] in ("mixaic","kernelmixaic"))):
            raise ValueError(f"MIX缺少AIC/AIV配对：{device}/{sid}/{identity}")
        task = rows[0][5] or str(identity)
        calls.append(Invocation(op, device, sid, task, min(r[0] for r in rows),
                                max(r[1] for r in rows), tuple(r[3] for r in rows),str(origin)))
    if len({c.device for c in calls}) != 1:
        raise ValueError("缺少记录或包含多个设备")
    return sorted(calls, key=lambda c: (c.start, c.end))


def samples(directory, operators, warmup, iterations):
    calls = read_invocations(directory)
    result = {}
    for op in operators:
        selected = [c for c in calls if c.name == op]
        if len(selected) != warmup+iterations:
            raise ValueError(f"{op}: calls={len(selected)}, expected={warmup+iterations}，禁止截断")
        result[op] = selected[warmup:]
    return result


def mean(values):
    values = list(values)
    if not values or not all(math.isfinite(float(v)) for v in values):
        raise ValueError("样本为空或包含非有限值")
    return statistics.fmean(values)


def durations(calls):
    return [c.end-c.start for c in calls]


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_c8_notify(rows, raw_path, iterations):
    """仅v2核对真实raw代次/计数/均值；历史XOR文件不冒充纯通知样本。"""
    key = lambda r: (r['case'], r['method'], r['execution'], r['workload'])
    expected = {}
    for row in rows:
        if row.get('status') != 'ok' or row.get('workload') != 'notify_only_v2':
            continue
        if (int(row['payload_bytes']), int(row['request_bytes']), int(row['reply_bytes']),
                int(row['delay_us'])) != (8, 8, 8, 0):
            raise ValueError('C8 v2必须为8B request/ack且无人工delay')
        if row['execution'] not in ('eager', 'graph') or row['method'] not in (
                'device_only', 'event', 'host_func', 'memory', 'urma'):
            raise ValueError('C8 v2未知执行模式/方法')
        memory=row.get('memory_path','mapped_host')
        urma_paths=('urma_hbm','urma_ubc_hbm','urma_ubg_hbm')
        if memory not in ('mapped_host',*urma_paths) or (
                memory in urma_paths and row['method'] not in ('device_only','urma')) or (
                row['method']=='urma' and memory not in urma_paths):
            raise ValueError('C8 v2方法与通信内存路径不一致')
        scope = 'none' if row['execution'] == 'eager' else (
            'split_host_event' if row['method'] == 'event' else 'full_graph')
        if row['graph_scope'] != scope:
            raise ValueError('C8 v2图范围与实际方法不一致')
        identity = key(row)
        if identity in expected:
            raise ValueError('C8 v2重复结果身份')
        expected[identity] = row
    if not expected:
        return
    with Path(raw_path).open(newline='', encoding='utf-8') as stream:
        raw = list(csv.DictReader(stream))
    measured = {identity: {} for identity in expected}
    generations = set()
    for row in raw:
        identity = key(row)
        if identity not in expected:
            raise ValueError('C8 v2存在未匹配的raw样本')
        iteration, generation = int(row['iteration']), int(row['generation'])
        start, end, hz = int(row['begin_ticks']), int(row['end_ticks']), int(row['clock_hz'])
        handler = int(row['handler_ns'])
        if not 0 <= iteration < iterations or iteration in measured[identity]:
            raise ValueError('C8 v2 iteration缺失/重复/越界')
        if generation <= 0 or generation in generations or int(row['error']) != 0:
            raise ValueError('C8 v2 generation重复或样本报错')
        if start < 0 or end <= start or hz <= 0 or handler < 0:
            raise ValueError('C8 v2计时倒退或计数无效')
        if hz != int(expected[identity]['counter_hz']):
            raise ValueError('C8 v2 raw频率与summary不一致')
        if row['graph_scope'] != expected[identity]['graph_scope'] or (
                row['method'] == 'device_only' and handler != 0):
            raise ValueError('C8 v2 raw范围/设备参考handler不一致')
        generations.add(generation)
        measured[identity][iteration] = ((end-start)*1e6/hz, handler/1000)
    for identity, samples in measured.items():
        if len(samples) != iterations:
            raise ValueError('C8 v2有效raw样本数不完整')
        for index, field in enumerate(('handoff_mean_us', 'cpu_handler_mean_us')):
            observed = mean(v[index] for v in samples.values())
            reported = float(expected[identity][field])
            if not math.isclose(observed, reported, rel_tol=1e-8, abs_tol=1e-6):
                raise ValueError(f'C8 v2 {field}与raw计数不符')


def repeat_summary(rows, expected_repeats=None):
    groups = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        groups.setdefault((row["group"], row["case_id"]), []).append(row)
    result = []
    for (group, case), repeats in groups.items():
        ids=[row['repeat_id'] for row in repeats]
        if len(set(ids))!=len(ids):
            raise ValueError(f'重复实验身份冲突：{group}/{case}')
        for metric in sorted({k for row in repeats for k in row if k.endswith(("_mean_us", "_GBps", "_pct"))}):
            values = [float(row[metric]) for row in repeats if row.get(metric) not in (None, "")]
            if len(values) != len(repeats):
                continue
            result.append(dict(group=group, case_id=case, metric=metric, repeats=len(values),
                               expected_repeats=expected_repeats or len(values),
                               status='ok' if expected_repeats in (None,len(values)) else 'partial',
                               mean=mean(values), repeat_std=statistics.stdev(values) if len(values)>1 else ""))
    return result
