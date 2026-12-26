#!/usr/bin/env python3
"""Pool ROI 离线解析；亦作为 perf script 的标准 Python 导出插件（不解码 AUX）。"""
import bisect
import collections
import csv
import json
import mmap
from pathlib import Path
import statistics
import re
import struct
import subprocess
import contextlib
import tempfile
import time


def process_event(event):
    """由 perf script 调用；保留 libc/所有 DSO，不做采样阶段过滤。"""
    sample = event["sample"]
    row = {k: sample.get(k) for k in ("pid", "tid", "cpu", "ip", "time", "addr", "weight", "datasrc")}
    row.update({k: event.get(k) for k in ("ev_name", "dso", "dso_bid", "symbol", "symoff", "dso_map_start", "map_pgoff")})
    print(json.dumps(row, separators=(",", ":")))


def limited(path, text, kib=64):
    raw = text.encode("utf-8")
    if len(raw) > kib * 1024:
        raw = raw[:kib * 1024 - 80] + b"\n[truncated; full data retained under raw/]\n"
    Path(path).write_text(raw.decode("utf-8", errors="ignore"))


def perf_metadata(path, diagnostics=None):
    """只读标准文件框架/TIME_CONV；AUX 的内容全部交给 perf。禁止压缩输入。"""
    conversions, issues = [], []
    kinds = collections.Counter()
    aux_bytes = 0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:8] != b"PERFILE2":
            raise ValueError("requires little-endian, non-pipe perf.data")
        offset, length = struct.unpack_from("<QQ", data, 40)
        end = offset + length
        if end > len(data):
            raise ValueError("truncated perf.data")
        while offset < end:
            kind, _, size = struct.unpack_from("<IHH", data, offset)
            kinds[kind] += 1
            if size < 8 or offset + size > end:
                raise ValueError("invalid perf record size")
            if kind == 79:  # PERF_RECORD_TIME_CONV, tools/lib/perf/include/perf/event.h
                if size < 32:
                    raise ValueError("short TIME_CONV")
                shift, mult, zero = struct.unpack_from("<QQQ", data, offset + 8)
                cycles, mask, capzero, short = (0, 0, 1, 0)
                if size >= 50:
                    cycles, mask, capzero, short = struct.unpack_from("<QQBB", data, offset + 32)
                conversions.append((shift, mult, zero, cycles, mask, capzero, short))
            if kind in (2, 13, 72):
                issues.append(f"perf loss/AUX decode-error record type={kind}")
            if kind == 11 and size >= 32:
                flags = struct.unpack_from("<Q", data, offset + 24)[0]
                if flags & 7:
                    issues.append(f"AUX truncated/overwrite/partial flags={flags:#x}")
            if kind in (66, 81, 83):
                raise ValueError(f"unsupported tracing/compressed metadata record {kind}")
            extra = struct.unpack_from("<Q", data, offset + 8)[0] if kind == 71 else 0
            aux_bytes += extra
            offset += size + extra  # AUXTRACE raw bytes are outside header.size
            if offset > end:
                raise ValueError("truncated AUXTRACE")
    if diagnostics is not None:
        diagnostics.update(record_counts=dict(kinds), auxtrace_bytes=aux_bytes,
                           time_conv=[dict(zip(("shift", "mult", "zero", "cycles", "mask", "capzero", "short"), c))
                                      for c in sorted(set(conversions))])
    unique = set(conversions)
    if len(unique) != 1:
        raise ValueError(f"need one consistent TIME_CONV, got {len(unique)}; refuse clock guess")
    shift, mult, zero, cycles, mask, capzero, short = unique.pop()
    if not capzero or not mult or shift > 63:
        raise ValueError("unsupported TIME_CONV capability")

    def convert(tick):
        # 与 perf 的 u64 运算一致；Python 整数不会自动回绕。
        u64 = (1 << 64) - 1
        if short:
            tick = (cycles + ((tick - cycles) & mask)) & u64
        rem_product = ((tick & ((1 << shift) - 1)) * mult) & u64
        return (zero + (tick >> shift) * mult + (rem_product >> shift)) & u64
    return convert, issues


def clock_calibration(directory):
    path = directory.parents[1] / "preflight/clock-result.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result.get("status") != "PASS" or result.get("calibration_version") != 1:
        raise ValueError("phase clock preflight not passed; refuse fixed-delta association")
    return result


def check_clock(meta, convert, diagnostics, calibration=None):
    anchor = convert(meta["anchor_tick"])
    scale = ((convert(meta["anchor_tick"] + meta["frequency"]) - anchor) & ((1 << 64)-1)) - 1_000_000_000
    diagnostics.update(converted_anchor_ns=anchor, scale_error_ns=scale,
                       anchor_delta_ns=anchor-(meta["anchor_before_ns"]+meta["anchor_after_ns"])//2,
                       anchor_width_ns=meta["anchor_after_ns"]-meta["anchor_before_ns"])
    if meta["clock"] != "cntvct":
        raise ValueError("not an ARM CNTVCT capture; cannot correlate SPE")
    if abs(scale) > 1000:
        raise ValueError("TIME_CONV scale differs from CNTFRQ; refuse clock association")
    if calibration is not None:
        delta = calibration["fixed_delta_ns"]
        diagnostics.update(clock_policy="phase-validated; fixed delta assumed during inference",
                           fixed_delta_ns=delta,
                           delta_vs_preflight_ns=diagnostics["anchor_delta_ns"]-delta)
        if meta["frequency"] != calibration["ready"]["frequency"]:
            raise ValueError("CNTFRQ differs from phase preflight")
        if diagnostics["anchor_width_ns"] > calibration["delta_tolerance_ns"]:
            raise ValueError("session anchor bracket too wide")
        if abs(diagnostics["delta_vs_preflight_ns"]) > calibration["delta_tolerance_ns"]:
            raise ValueError("session clock offset differs from phase preflight; refuse fixed delta")
        return
    if not meta["anchor_before_ns"] - 5_000_000 <= anchor <= meta["anchor_after_ns"] + 5_000_000:
        raise ValueError("TIME_CONV vs monotonic anchor differs >5ms; refuse association")


def log_tail(path, size=3000):
    if not path.exists():
        return "[missing]"
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size-size))
        return f.read().decode(errors="replace")


def sampled_tids(directory, meta):
    path = directory / "sample-target.json"
    allowed = {meta["main_tid"], meta["helper_tid"]}
    if not path.exists():
        return allowed  # 旧采集始终包含主/辅线程。
    target = json.loads(path.read_text())
    tids = set(target["tids"])
    if target["pid"] != meta["pid"] or not tids or not tids <= allowed:
        raise ValueError("sample-target does not match session PID/TIDs")
    return tids


class PartialSamples:
    """只读固定字节前缀；完整扫描一次，仅将 ROI 内样本暂存到磁盘。"""
    def __init__(self, directory, filename):
        self.path = directory / filename
        self.bounds = {}
        self.info = {"source": str(self.path), "mode": "PARTIAL"}
        self.kept = tempfile.TemporaryFile(mode="w+b", dir=directory)

    def close(self):
        self.kept.close()

    def scan(self):
        directory = self.path.parent
        convert, _ = perf_metadata(directory / "perf.data")
        meta = json.loads((directory / "ready.json").read_text())
        targets = sampled_tids(directory, meta)
        _, timelines = load_rois(directory, convert)
        count = kept = position = 0
        last_progress = time.monotonic()
        with self.path.open("rb") as source:
            limit = source.seek(0, 2)
            source.seek(0)
            self.info.update(snapshot_bytes=limit, ignored_tail_bytes=0)
            print(f"PARTIAL_SCAN_BEGIN source={self.path} bytes={limit}", flush=True)
            while position < limit:
                line = source.readline(min(limit-position, 1024*1024))
                if not line:
                    raise ValueError("partial 文件在读取中被截断；请勿同时重启解码覆盖它")
                position += len(line)
                if not line.endswith(b"\n"):
                    if position != limit:
                        raise ValueError("partial 样本行超过 1MiB 或文件损坏")
                    self.info["ignored_tail_bytes"] = len(line)
                    break
                sample = json.loads(line)  # 中间的坏行报错，不能静默跳过。
                count += 1
                tid, stamp = sample.get("tid"), sample.get("time")
                if sample.get("pid") == meta["pid"] and tid in targets and tid in timelines and stamp is not None:
                    lo, hi = self.bounds.get(tid, (stamp, stamp))
                    self.bounds[tid] = (min(lo, stamp), max(hi, stamp))
                    starts, spans = timelines[tid]
                    index = bisect.bisect_right(starts, stamp)-1
                    if index >= 0 and stamp < spans[index][1]:
                        self.kept.write(line)
                        kept += 1
                if count % 8192 == 0 and time.monotonic()-last_progress >= 10:
                    print(f"PARTIAL_SCAN bytes={position}/{limit} samples={count} roi_samples={kept}", flush=True)
                    last_progress = time.monotonic()
                yield sample
        self.kept.flush()
        self.info.update(complete_samples=count, roi_samples=kept,
                         thread_sample_spans_ns=self.bounds, scanned_bytes=position)
        print(f"PARTIAL_SCAN_END samples={count} roi_samples={kept} ignored_tail_bytes={self.info['ignored_tail_bytes']}", flush=True)

    def coverage(self, row):
        span = self.bounds.get(row["tid"])
        if span is None:
            return "NO_THREAD_SAMPLES"
        if span[0] <= row["begin"] and row["end"] <= span[1]:
            return "WITHIN_SAMPLE_SPAN"
        if row["end"] > span[0] and row["begin"] <= span[1]:
            return "BOUNDARY_OVERLAP"
        return "OUTSIDE_SAMPLE_SPAN"


def scan_json_samples(source, stage, label):
    """二进制读取以准确统计字节；约每10秒打印，不在逐样本路径读取时钟。"""
    total = source.seek(0, 2)
    source.seek(0)
    position = count = 0
    started = last_progress = time.monotonic()
    print(f"SPE_SCAN_BEGIN stage={stage} source={label} bytes={total}", flush=True)
    try:
        for line in source:
            position += len(line)
            sample = json.loads(line)
            count += 1
            if count % 8192 == 0:
                now = time.monotonic()
                if now-last_progress >= 10:
                    print(f"SPE_SCAN stage={stage} bytes={position}/{total} "
                          f"percent={100*position/total if total else 100:.1f} samples={count} "
                          f"elapsed_s={now-started:.1f}", flush=True)
                    last_progress = now
            yield sample
    except Exception:
        print(f"SPE_SCAN_FAILED stage={stage} bytes={position}/{total} samples={count}", flush=True)
        raise
    print(f"SPE_SCAN_END stage={stage} bytes={position}/{total} samples={count} "
          f"elapsed_s={time.monotonic()-started:.1f}", flush=True)


@contextlib.contextmanager
def sample_stream(directory, perf, partial=None, roi_only=False):
    if partial is None:
        path = decode(directory, perf)
        with path.open("rb") as source:
            yield scan_json_samples(source, "ROI_ANALYSIS" if roi_only else "DIAGNOSTIC", path)
    elif roi_only:
        yield scan_json_samples(partial.kept, "ROI_FILTERED", str(directory)+"/temporary-roi-samples")
    else:
        yield partial.scan()


def diagnose_session(directory, perf, partial=None):
    """采集/解码/时钟/ROI 各自诊断；一项失败不能抹掉其它项的证据。"""
    result = {"session": directory.name}
    errors = []
    def attempt(name, action):
        try:
            action()
            result[name] = "OK"
        except Exception as exc:
            result[name] = f"FAILED: {type(exc).__name__}: {exc}"
            errors.append(f"{directory.name}/{name}: {exc}")
    def metadata():
        result["ready"] = json.loads((directory / "ready.json").read_text())
    attempt("ready_status", metadata)
    def clock():
        result["perf_bytes"] = (directory / "perf.data").stat().st_size
        convert, issues = perf_metadata(directory / "perf.data", result)
        result["perf_issues"] = issues
        errors.extend(f"{directory.name}: {s}" for s in issues)
        check_clock(result["ready"], convert, result, clock_calibration(directory))
    attempt("clock_status", clock)
    def samples():
        counts = collections.Counter()
        first = last = None
        target = 0
        meta = result.get("ready", {})
        targets = sampled_tids(directory, meta)
        with sample_stream(directory, perf, partial) as f:
            for row in f:
                counts[(row.get("pid"), row.get("tid"), row.get("ev_name"))] += 1
                target += (row.get("pid") == meta.get("pid") and
                           row.get("tid") in targets)
                stamp = row.get("time")
                if stamp is not None:
                    first = stamp if first is None else min(first, stamp)
                    last = stamp if last is None else max(last, stamp)
        result.update(decoded_samples=sum(counts.values()), target_samples=target,
                      sample_time_ns=[first, last], samples_by_thread_event=[
                          {"pid": k[0], "tid": k[1], "event": k[2], "count": n}
                          for k, n in counts.most_common(32)])
        if not counts:
            errors.append(f"{directory.name}: decode succeeded but emitted zero samples")
        elif not target:
            errors.append(f"{directory.name}: no samples for target PID/TID")
    attempt("decode_status", samples)
    if partial is not None:
        result["partial"] = partial.info
    def roi():
        stages = collections.Counter()
        with (directory / "roi.csv").open() as f:
            for row in csv.DictReader(f):
                stages[row["stage"]] += 1
        result.update(roi_count=sum(stages.values()), roi_by_stage=dict(stages))
        if not stages:
            errors.append(f"{directory.name}: empty ROI")
    attempt("roi_status", roi)
    done = directory / "done"
    result["roi_dropped"] = done.read_text().strip() if done.exists() else "unknown (no done marker)"
    if not done.exists() or result["roi_dropped"] != "0":
        errors.append(f"{directory.name}: ROI flush/dropped={result['roi_dropped']}")
    for name in ("perf-command.txt", "perf.log", "decode.log", "perf-incomplete"):
        result[name] = log_tail(directory / name)
    if (directory / "perf-incomplete").exists():
        errors.append(f"{directory.name}: perf recording incomplete")
    result["errors"] = errors
    limited(directory / ("diagnostics-partial.txt" if partial else "diagnostics.txt"), json.dumps(result, ensure_ascii=False, indent=2), 32)
    return result, errors


def stats(values):
    if not values:
        return "n=0"
    ordered = sorted(values)
    return (f"n={len(values)} p50={statistics.median(values):.2f} "
            f"p95={ordered[min(len(ordered)-1, int(len(ordered)*.95))]:.2f} max={max(values):.2f}")


def load_rois(directory, convert):
    with (directory / "roi.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row.keys() - {"stage"}:
            row[key] = int(row[key])
        row["begin"] = convert(row["begin_tick"])
        row["end"] = convert(row["end_tick"])
        if row["end"] < row["begin"]:
            raise ValueError("ROI clock reversed")
        row["us"] = (row["end"] - row["begin"]) / 1000
        row["exclusive_us"] = 0.0
    # 子区间严格嵌套；构造不重叠叶片，样本不重复归属父子 ROI。
    timelines = {}
    for tid in {r["tid"] for r in rows}:
        events = []
        for idx, row in enumerate(rows):
            if row["tid"] == tid and row["begin"] < row["end"]:
                events += [(row["begin"], 1, idx), (row["end"], 0, idx)]
        active, spans, previous = set(), [], None
        for timestamp, opening, idx in sorted(events):
            if previous is not None and previous < timestamp and active:
                depth = {"FULL_PREPARE": 0, "CLASSIFY_UNION": 1, "HELPER_WAIT": 2}
                leaf = min(active, key=lambda k: (rows[k]["end"]-rows[k]["begin"], -depth.get(rows[k]["stage"], 0)))
                spans.append((previous, timestamp, leaf))
                rows[leaf]["exclusive_us"] += (timestamp-previous)/1000
            if opening:
                active.add(idx)
            else:
                active.discard(idx)
            previous = timestamp
        timelines[tid] = ([x[0] for x in spans], spans)
    return rows, timelines


def decode(directory, perf):
    # 旧 i1i 缓存可能全部缺失数据地址；分开命名，保留旧结果但不再复用。
    samples = directory / "samples-memory-v1.jsonl"
    if samples.exists():
        return samples
    partial = directory / "samples-memory-v1.partial"
    print(f"SPE_DECODE_BEGIN source={directory / 'perf.data'} timeout_s=600", flush=True)
    with partial.open("w") as out, (directory / "decode.log").open("w") as err:
        result = subprocess.run([perf, "script", "-i", str(directory / "perf.data"), "--ns",
                                 "--itrace=M", "-s", str(Path(__file__).resolve())],
                                stdout=out, stderr=err, timeout=600)
    if result.returncode:
        raise RuntimeError("perf SPE/Python decode failed; see raw/*/decode.log")
    partial.rename(samples)
    print(f"SPE_DECODE_END output={samples}", flush=True)
    return samples


def page_fault_report(directory, perf, rows, timelines, delta):
    """独立软件事件；monotonic 加本轮 delta 后关联互斥 ROI，不从 SPE 内核样本猜缺页。"""
    path = directory / "faults.data"
    if not path.exists():
        if (directory / "faults-command.txt").exists():
            raise ValueError("requested fault recording is missing")
        return [f"session={directory.name} page_faults=NOT_COLLECTED (not zero)"], []
    config = json.loads((directory / "faults-config.json").read_text())
    meta = json.loads((directory / "ready.json").read_text())
    if config["clock"] != "monotonic" or config["period"] != 1 or config["pid"] != meta["pid"]:
        raise ValueError("unsupported page-fault recording configuration")
    if set(config["tids"]) != sampled_tids(directory, meta):
        raise ValueError("page-fault target TIDs differ from ROI")
    issues = []
    if (directory / "faults-incomplete").exists() or not (directory / "faults-done").exists():
        issues.append("page-fault recording not stopped cleanly")
    records = collections.Counter()
    # 与 SPE 文件不同，软件事件不要求 TIME_CONV，但必须检查记录边界与 LOST。
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:8] != b"PERFILE2":
            raise ValueError("unsupported faults.data format")
        offset, length = struct.unpack_from("<QQ", data, 40)
        end = offset + length
        if end > len(data):
            raise ValueError("truncated faults.data")
        while offset < end:
            if end-offset < 8:
                raise ValueError("truncated fault record header")
            kind, _, size = struct.unpack_from("<IHH", data, offset)
            if size < 8 or offset+size > end:
                raise ValueError("invalid fault record size")
            records[kind] += 1
            offset += size
    if records[2] or records[13]:
        issues.append(f"page-fault lost records: LOST={records[2]} LOST_SAMPLES={records[13]}")
    if records[5] or records[6]:
        issues.append(f"page-fault sampling throttled: THROTTLE={records[5]} UNTHROTTLE={records[6]}")
    samples = directory / "samples-faults-v1.jsonl"
    if not samples.exists():
        partial = directory / "samples-faults-v1.partial"
        print(f"FAULT_DECODE_BEGIN source={path}", flush=True)
        with partial.open("w") as out, (directory / "faults-decode.log").open("w") as err:
            result = subprocess.run([perf, "script", "-i", str(path), "--ns", "-s", str(Path(__file__).resolve())],
                                    stdout=out, stderr=err, timeout=120)
        if result.returncode:
            raise RuntimeError("fault decode failed; see faults-decode.log")
        partial.rename(samples)
    counts = [collections.Counter() for _ in rows]
    totals, outside, decoded = collections.Counter(), collections.Counter(), 0
    with samples.open() as f:
        for line in f:
            s = json.loads(line); decoded += 1
            event = (s.get("ev_name") or "").split(":")[0]
            if event not in ("minor-faults", "major-faults"):
                raise ValueError(f"unexpected fault event {event!r}")
            if s["pid"] != meta["pid"] or s["tid"] not in config["tids"]:
                raise ValueError("fault sample outside target PID/TID")
            totals[event] += 1
            timestamp = int(s["time"]) + delta
            starts, spans = timelines.get(s["tid"], ([], []))
            pos = bisect.bisect_right(starts, timestamp)-1
            if pos >= 0 and timestamp < spans[pos][1]:
                counts[spans[pos][2]][event] += 1
            else:
                outside[event] += 1
    if decoded != records[9]:
        issues.append(f"fault decode count {decoded} != PERF_RECORD_SAMPLE {records[9]}")
    selected_rows = [r for r in rows if r["tid"] in config["tids"]]
    if selected_rows:
        earliest = min(r["begin"] for r in selected_rows)-delta
        latest = max(r["end"] for r in selected_rows)-delta
        calibration = clock_calibration(directory)
        tolerance = calibration["delta_tolerance_ns"] if calibration else 0
        if config["enabled_ns"] > earliest+tolerance:
            issues.append("fault recording enabled after first ROI")
        if (directory / "faults-done").exists() and int((directory / "faults-done").read_text()) < latest-tolerance:
            issues.append("fault recording stopped before final ROI")
    lines = [f"session={directory.name} software_page_faults period=1 clock=monotonic "
             f"delta_ns={delta} quality={'INCOMPLETE' if issues else 'CHECKED'}",
             f"sampled_tids={config['tids']} unsampled_roi_count={len(rows)-len(selected_rows)} "
             f"events={dict(totals)} outside_roi={dict(outside)}",
             "按最内层 ROI 归属；不是缺页耗时。fixed_delta_assumed，边界附近存在时钟关联误差。"]
    groups = collections.defaultdict(list)
    with (directory / "roi-page-faults.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("tid", "stage", "layer", "group", "row", "generation", "copy_only", "io_count",
                         "wall_us", "exclusive_us", "minor_faults", "major_faults"))
        for i, r in enumerate(rows):
            c = counts[i]
            selected = r["tid"] in config["tids"]
            writer.writerow([r[k] for k in ("tid", "stage", "layer", "group", "row", "generation", "copy_only", "io_count")]
                            + [r["us"], r["exclusive_us"], c["minor-faults"] if selected else "NOT_SAMPLED",
                               c["major-faults"] if selected else "NOT_SAMPLED"])
            if not selected:
                continue
            groups[(r["stage"], r["copy_only"], r["layer"], r["row"], r["io_count"]//100 if r["stage"] == "GATHER" else -1)].append(i)
    for key, indices in sorted(groups.items()):
        faulty = [i for i in indices if sum(counts[i].values())]
        clean = [i for i in indices if not sum(counts[i].values())]
        summed = sum((counts[i] for i in indices), collections.Counter())
        lines += [f"stage/op/layer/row/io_bucket100={key} rois={len(indices)} with_faults={len(faulty)} "
                  f"fraction={len(faulty)/len(indices):.4f} counts={dict(summed)}",
                  "  io_count " + stats([rows[i]["io_count"] for i in indices])]
        for label, subset in (("with_fault", faulty), ("without_fault", clean)):
            lines.append(f"  {label} exclusive_us " + stats([rows[i]["exclusive_us"] for i in subset])
                         + " io_count " + stats([rows[i]["io_count"] for i in subset]))
        if key[0] == "GATHER":
            lines.append("  gather_GBps (payload bytes, not read+write traffic) " + stats([
                rows[i]["io_count"]*656/(rows[i]["us"]*1000) for i in indices if rows[i]["us"] > 0]))
    lines.append("slowest Gather ROIs:")
    for i in sorted((i for i,r in enumerate(rows) if r["stage"] == "GATHER" and r["tid"] in config["tids"]),
                    key=lambda i: rows[i]["us"], reverse=True)[:20]:
        r = rows[i]
        lines.append(f"  tid={r['tid']} layer={r['layer']} row={r['row']} generation={r['generation']} "
                     f"io_count={r['io_count']} wall_us={r['us']:.3f} minor={counts[i]['minor-faults']} major={counts[i]['major-faults']}")
    return lines + issues, issues


def memory_kind(addr, regions, maps):
    if not addr:
        return "zero/missing address"
    for name, start, size in regions:
        if start <= addr < start + size:
            return name
    for start, end, name in maps:
        if start <= addr < end:
            return name or "anonymous (unclassified)"
    return "unmapped nonzero address"


def memory_counts(c, sample):
    c["samples"] += 1
    source = sample["datasrc"]
    if source is None:
        return
    # linux/perf_event.h ABI；只解释已报告字段，不把 NA 当作 hit/零 miss。
    opbits, level, tlb = source & 31, (source >> 5) & 0x3fff, (source >> 26) & 0x7f
    c["op_supported_samples"] += bool(opbits & 6)
    c["load_samples"] += bool(opbits & 2)
    c["store_samples"] += bool(opbits & 4)
    if tlb and not tlb & 1:
        c["dtlb_supported_samples"] += 1
        c["dtlb_miss_samples"] += bool(tlb & 4)
    if level & 64 and not level & 1:
        c["l3_supported_samples"] += 1
        c["l3_miss_samples"] += bool(level & 4)
    c[f"datasrc={source:#x}"] += 1


def sample_domain(sample):
    # 旧缓存未导出 cpumode；按已解析 DSO 分类，无法确认的保持 unknown。
    dso = sample.get("dso") or ""
    if dso.startswith("[kernel") or dso.endswith((".ko", ".ko.xz", ".ko.zst")):
        return "kernel"
    if dso.startswith("/") or dso in ("[vdso]", "[vsyscall]"):
        return "user"
    return "unknown"


def dtlb_state(sample):
    tlb = ((sample.get("datasrc") or 0) >> 26) & 0x7f
    if not tlb or tlb & 1:
        return "NA"
    if tlb & 4:
        return "miss"
    return "hit" if tlb & 2 else "other"


def sample_access(sample):
    op = (sample.get("datasrc") or 0) & 6
    return {2: "load", 4: "store", 6: "load+store"}.get(op, "NA")


class MemoryStat:
    def __init__(self):
        self.counts = collections.Counter()
        self.weights = collections.defaultdict(list)
        self.states = collections.Counter()

    def add(self, sample):
        memory_counts(self.counts, sample)
        state = dtlb_state(sample)
        self.states[state] += 1
        if sample.get("weight") is not None:
            self.weights[state].append(sample["weight"])

    def text(self):
        c = self.counts
        return (f"samples={c['samples']} load/store={c['load_samples']}/{c['store_samples']} "
                f"low_sample={c['samples'] < 100} "
                f"DTLB_miss/supported={c['dtlb_miss_samples']}/{c['dtlb_supported_samples']} "
                f"L3_miss/supported={c['l3_miss_samples']}/{c['l3_supported_samples']}; " +
                "; ".join(f"{state}[samples={self.states[state]} weight {stats(self.weights[state])}]"
                          for state in ("hit", "miss", "NA", "other") if self.states[state]))


class RoiComparison:
    """同层/IO桶内按 ROI wall 四分位分组；不按样本数或 sample latency 选快慢。"""
    def __init__(self, rows, partial):
        self.groups = collections.defaultdict(list)
        self.members = {}
        self.cells = collections.defaultdict(MemoryStat)
        self.pcs = collections.defaultdict(MemoryStat)
        self.domains = collections.defaultdict(collections.Counter)
        for row in rows:
            if row["stage"] not in ("GATHER", "CLASSIFY_UNION"):
                continue
            # partial 只比较时间包络内 ROI，且仍不声称采样完整。
            if partial and row["sample_coverage"] != "WITHIN_SAMPLE_SPAN":
                continue
            bucket = row["io_count"] // 100 * 100 if row["stage"] == "GATHER" else "NA"
            key = (row["stage"], row["copy_only"], row["layer"], bucket)
            self.groups[key].append(row)
        self.thresholds = {}
        for key, group in self.groups.items():
            if len(group) < 8:
                continue
            ordered = sorted(r["us"] for r in group)
            lo, hi = ordered[(len(group)-1)//4], ordered[3*(len(group)-1)//4]
            if lo == hi:
                continue
            self.thresholds[key] = (lo, hi)
            for row in group:
                cohort = "fast" if row["us"] <= lo else "slow" if row["us"] >= hi else "middle"
                self.members[id(row)] = (key, cohort)

    def add(self, row, sample, kind):
        member = self.members.get(id(row))
        if member is None or member[1] == "middle":
            return
        key, cohort = member
        domain, access = sample_domain(sample), sample_access(sample)
        self.domains[(key, cohort)][domain] += 1
        self.cells[(key, cohort, domain, access, kind)].add(sample)
        if domain == "user":
            pc = (sample.get("dso") or "unknown", sample["ip"])
            self.pcs[(key, cohort, pc)].add(sample)

    def lines(self):
        lines = ["快慢 ROI：同 session/stage/op/layer、Gather 每100 IO一桶；保留首轮。",
                 "fast=wall<=组内Q25，slow=wall>=Q75；至少8个ROI且阈值不同，否则不比较。",
                 "Classify 尚未按 miss 数分桶；样本均为互斥ROI，wall为该阶段inclusive时间。",
                 "保留无样本ROI；samples/roi只是采样密度，不是耗时或硬件事件率。",
                 "supported=0表示NA；weight缺失不填0，低样本条件分布仅作线索。",
                 "DTLB hit/miss weight是条件分布，不是TLB独立成本；LLC仅辅助，不以miss高判瓶颈。",
                 "partial只纳入WITHIN_SAMPLE_SPAN，但时间包络不证明完整覆盖。"]
        # 控制回传大小，优先展示 slow 门槛最高的组，并明确省略数量。
        keys = sorted(self.thresholds, key=lambda k: self.thresholds[k][1], reverse=True)
        lines.append(f"eligible_groups={len(keys)} shown={min(32,len(keys))} total_groups={len(self.groups)} "
                     "order=Q75_desc; omitted groups remain in raw ROI/cache")
        for key in keys[:32]:
            lo, hi = self.thresholds[key]
            lines.append(f"\ngroup stage/copy_only/layer/io_bucket={key} Q25_us={lo:.3f} Q75_us={hi:.3f}")
            for cohort in ("fast", "slow"):
                group = [r for r in self.groups[key] if self.members[id(r)][1] == cohort]
                domains = self.domains[(key, cohort)]
                lines.append(f"  {cohort} ROI wall_us[{stats([r['us'] for r in group])}] "
                             f"io_count[{stats([r['io_count'] for r in group])}] "
                             f"sampled_rois={sum(bool(r['spe_samples']) for r in group)}/{len(group)} "
                             f"samples/roi={sum(domains.values())/len(group):.2f} domains={dict(domains)}")
            # 快慢共用地址分类与PC名单，避免分别取Top造成比较对象不同。
            addresses, pcs = collections.Counter(), collections.Counter()
            for (g, cohort, domain, access, kind), cell in self.cells.items():
                if g == key and domain == "user":
                    addresses[(access, kind)] += cell.counts["samples"]
            for (g, cohort, pc), cell in self.pcs.items():
                if g == key:
                    pcs[pc] += cell.counts["samples"]
            for (access, kind), _ in addresses.most_common(4):
                lines.append(f"  user address={kind} access={access}")
                for cohort in ("fast", "slow"):
                    lines.append(f"    {cohort}: " + self.cells[(key, cohort, "user", access, kind)].text())
            for (dso, ip), _ in pcs.most_common(3):
                lines.append(f"  user pc={ip:#x} dso={dso}")
                for cohort in ("fast", "slow"):
                    lines.append(f"    {cohort}: " + self.pcs[(key, cohort, (dso, ip))].text())
        return lines


def symbolize(sample, code_maps):
    """采集时映射偏移 -> ELF PT_LOAD 地址；保留 libc，核对 Build ID。"""
    lines = []
    dso, ip = Path(sample["dso"] or "unknown"), sample["ip"]
    file_offset = None
    for start, end, offset, name in code_maps:
        if start <= ip < end and Path(name).is_file():
            dso, file_offset = Path(name), ip-start+offset
            break
    if file_offset is None and sample.get("dso_map_start") is not None and sample.get("map_pgoff") is not None:
        file_offset = ip-sample["dso_map_start"]+sample["map_pgoff"]
    if not dso.is_file() or file_offset is None:
        return ["symbolization unavailable: missing local DSO or captured mapping; PC retained"]
    try:
        build_note = subprocess.check_output(["readelf", "-n", str(dso)], text=True, timeout=10)
        build = re.search(r"Build ID:\s*(\w+)", build_note)
        expected = sample.get("dso_bid")
        if expected and (not build or build.group(1).lower() != str(expected).lower()):
            return ["Build ID differs from captured DSO; refusing stale source/disassembly"]
        headers = subprocess.check_output(["readelf", "-lW", str(dso)], text=True, timeout=10)
        for line in headers.splitlines():
            fields = line.split()
            if fields and fields[0] == "LOAD":
                offset, va, size = int(fields[1], 16), int(fields[2], 16), int(fields[4], 16)
                if offset <= file_offset < offset+size:
                    address = va+file_offset-offset
                    lines.append(subprocess.check_output(
                        ["addr2line", "-fCie", str(dso), hex(address)], text=True, timeout=10).strip())
                    lines.append(subprocess.check_output(
                        ["objdump", "-dC", f"--start-address={max(0,address-16)}",
                         f"--stop-address={address+20}", str(dso)], text=True, timeout=10).strip())
                    break
    except (OSError, subprocess.SubprocessError) as exc:
        lines.append(f"symbolization unavailable: {exc}")
    return lines or ["symbolization unavailable: no matching ELF LOAD segment"]


def analyze_session(directory, perf, partial=None):
    meta = json.loads((directory / "ready.json").read_text())
    targets = sampled_tids(directory, meta)
    convert, issues = perf_metadata(directory / "perf.data")
    if (directory / "perf-incomplete").exists():
        issues.append("perf was forcibly stopped")
    calibration = clock_calibration(directory)
    check_clock(meta, convert, {}, calibration)
    delta = calibration["fixed_delta_ns"] if calibration else 0
    done = directory / "done"
    if not done.exists():
        issues.append("missing normal thread-join/ROI flush marker")
    elif int(done.read_text()):
        issues.append(f"ROI dropped={done.read_text().strip()}")
    rows, timelines = load_rois(directory, convert)
    for row in rows:
        row["spe_samples"] = 0
        if partial is not None:
            row["sample_coverage"] = partial.coverage(row)
    commands = collections.defaultdict(list)
    for port in {r.get("command_port", 0) or meta["port"] for r in rows}:
        overlap = directory.parents[1] / f"overlap-{port}.csv"
        if overlap.exists():
            with overlap.open() as f:
                for command in csv.DictReader(f):
                    if command.get("completion_cqe_us"):
                        commands[(port,int(command["generation"]),int(command["layer"]),int(command["group"]))].append(command)
    for row in rows:
        if row["stage"] not in ("FULL_PREPARE", "GATHER"):
            continue
        for c in commands[(row.get("command_port",0) or meta["port"],row["generation"],row["layer"],row["group"])]:
            base = int(c["session"])
            # overlap 使用 monotonic；ROI/SPE 保持 perf 时间，只平移命令时间线。
            accepted = base + round(float(c["accepted_us"])*1000) + delta
            cqe = base + round(float(c["completion_cqe_us"])*1000) + delta
            if accepted <= row["begin"] < cqe:
                row["command_total_us"] = float(c["completion_cqe_us"])-float(c["first_seen_us"])
                row["command_reply_us"] = float(c["completion_cqe_us"])-float(c["accepted_us"])
                row["after_worker_roi_to_cqe_us"] = (cqe-row["end"])/1000
                break
    regions = []
    if (directory / "regions.csv").exists():
        with (directory / "regions.csv").open() as f:
            regions = [(name, int(start), int(size)) for name, start, size in csv.reader(f)]
    maps = []
    code_maps = []
    if (directory / "maps").exists():
        for line in (directory / "maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            start, end = (int(x, 16) for x in fields[0].split("-"))
            maps.append((start, end, fields[5] if len(fields) > 5 else ""))
            if len(fields) > 5:
                code_maps.append((start, end, int(fields[2], 16), fields[5]))
    counters = collections.defaultdict(collections.Counter)
    weights = collections.defaultdict(list)
    hotspots, examples = collections.Counter(), {}
    hot_counts = collections.defaultdict(collections.Counter)
    hot_breakdown = collections.defaultdict(collections.Counter)
    hot_weights = collections.defaultdict(list)
    hot_addresses = collections.defaultdict(dict)
    hot_memory = collections.defaultdict(MemoryStat)
    stage_memory = collections.defaultdict(MemoryStat)
    comparison = RoiComparison([r for r in rows if r["tid"] in targets], partial)
    total = outside = 0
    with sample_stream(directory, perf, partial, roi_only=True) as f:
        for sample in f:
            if sample["pid"] != meta["pid"] or sample["tid"] not in targets or sample["tid"] not in timelines:
                continue
            total += 1
            starts, spans = timelines[sample["tid"]]
            pos = bisect.bisect_right(starts, sample["time"]) - 1
            if pos < 0 or sample["time"] >= spans[pos][1]:
                outside += 1
                continue
            row = rows[spans[pos][2]]
            row["spe_samples"] += 1
            op = "GATHER_ONLY" if row["copy_only"] else "DU_AND_GATHER"
            # 以请求拷贝量分桶；helper/wait 尚未产生 miss 数，不使用其 io_count。
            bucket = (row["io_count"] // 100 * 100) if row["stage"] == "GATHER" else "NA"
            key = f"{op}/{row['stage']}/layer={row['layer']}/io_bucket={bucket}"
            if partial is not None:
                key += f"/coverage={row['sample_coverage']}"
            c = counters[key]
            memory_counts(c, sample)
            if sample["weight"]:
                weights[key].append(sample["weight"])
            c["layer=" + str(row["layer"])] += 1
            kind = memory_kind(sample["addr"] or 0, regions, maps)
            c["memory=" + kind] += 1
            # 排名不按 layer/io 桶拆散同一 PC；partial 边界覆盖仍独立排名。
            stage = row["stage"] + (f"/coverage={row['sample_coverage']}" if partial else "")
            hot = (stage, sample["dso"] or "unknown", sample["symbol"] or "unknown", sample["ip"])
            hotspots[hot] += 1
            examples[hot] = sample
            hc = hot_counts[hot]
            memory_counts(hc, sample)
            hc["memory="+kind] += 1
            hot_breakdown[hot][(op, row["layer"], bucket)] += 1
            access, domain = sample_access(sample), sample_domain(sample)
            hot_memory[(hot, access, kind)].add(sample)
            stage_memory[(stage, domain, access, kind)].add(sample)
            comparison.add(row, sample, kind)
            if sample["weight"] is not None:
                hot_weights[hot].append(sample["weight"])
            addresses = hot_addresses[hot].setdefault(kind, [])
            if sample["addr"] and len(addresses) < 2 and sample["addr"] not in addresses:
                addresses.append(sample["addr"])
    if not total or total == outside:
        issues.append("no samples matched ROI (empty workload, timestamps or SPE support must be checked)")
    summary = [f"session={directory.name} port={meta['port']} worker={meta['worker']} "
               f"sampled_tids={sorted(targets)} samples={total} outside_roi={outside} issues={issues}",
               f"unsampled_tids={sorted(set(timelines)-targets)}: wall ROI仍保留；SPE/page_faults=NOT_SAMPLED，不是零事件。"]
    summary.append("command_port_roi_counts="+str(dict(collections.Counter(
        r.get("command_port",0) or meta["port"] for r in rows))))
    if partial is not None:
        summary += ["PARTIAL: 上述 samples 仅为预筛选的 ROI 样本；完整前缀计数见 diagnostics-partial.txt。",
                    "WITHIN_SAMPLE_SPAN 仅表示处于该线程已观察样本的时间包络内，不证明解码/采样完整或没有空洞。",
                    "wall 分布来自完整 ROI CSV；SPE 热点仅代表 partial 覆盖部分，不能推断整轮比例/尾延迟。"]
        coverage = collections.Counter((r['stage'], r['tid'], r['sample_coverage']) for r in rows)
        summary += [f"partial_roi_coverage stage/tid/status={key} count={n}" for key, n in sorted(coverage.items())]
        observed = [r for r in rows if r['spe_samples']]
        for tid in sorted(timelines):
            seen = sorted((r for r in observed if r['tid'] == tid), key=lambda r: r['begin'])
            if seen:
                fields = ('generation', 'layer', 'group', 'row', 'stage', 'begin', 'end')
                summary.append(f"partial_observed tid={tid} roi_count={len(seen)} first=" +
                               str({k: seen[0][k] for k in fields if k in seen[0]}) + " last=" +
                               str({k: seen[-1][k] for k in fields if k in seen[-1]}))
    if calibration:
        summary.append(f"clock_policy=fixed_delta_assumed delta_ns={delta}; "
                       "phase preflight + session start anchor checked; inference-time drift not independently verified")
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["stage"], row["copy_only"], row["layer"])].append(row["us"])
    for key, values in sorted(groups.items()):
        summary.append(f"inclusive_us stage/op/layer={key}: {stats(values)}")
        summary.append(f"exclusive_us stage/op/layer={key}: " + stats([
            r["exclusive_us"] for r in rows if (r["stage"], r["copy_only"], r["layer"]) == key]))
        if key[0] == "GATHER":
            summary.append(f"after_this_worker_gather_to_CQE_us op/layer={key[1:]}: " + stats([
                r["after_worker_roi_to_cqe_us"] for r in rows if (r["stage"], r["copy_only"], r["layer"]) == key
                and "after_worker_roi_to_cqe_us" in r]))
    summary.append("以下为互斥 ROI 的 SPE 样本；不是 perf stat miss-rate。helper 与主线程时间不能相加。")
    for key, c in sorted(counters.items()):
        summary.append(f"{key} samples={c['samples']} "
                       f"load={c['load_samples'] if c['op_supported_samples'] else 'NA'} "
                       f"store={c['store_samples'] if c['op_supported_samples'] else 'NA'} "
                       f"DTLB_miss={c['dtlb_miss_samples'] if c['dtlb_supported_samples'] else 'NA'} "
                       f"L3_miss={c['l3_miss_samples'] if c['l3_supported_samples'] else 'NA'} "
                       f"low_sample={c['samples'] < 100}")
        summary.append("  " + str(c.most_common(12)))
        summary.append("  sample_latency_weight (not wall ns): " + stats(weights[key]))
    hotlines = collections.defaultdict(list)
    disassembly = {}
    for stage in sorted({h[0] for h in hotspots}):
        base_stage = stage.split('/')[0]
        ranked = [(h,n) for h,n in hotspots.most_common() if h[0] == stage]
        stage_total = sum(n for _,n in ranked)
        # 内核PC不能挤掉用户态的拷贝/查表热点；不增加内核反汇编分析。
        domain_ranked = {domain: [(h,n) for h,n in ranked if sample_domain(examples[h]) == domain]
                         for domain in ('user', 'kernel', 'unknown')}
        top = [item for domain, entries in domain_ranked.items()
               for item in entries[:(12 if base_stage in ('CLASSIFY_UNION','GATHER') else 4)
                                   if domain == 'user' else 3]]
        lines = hotlines[base_stage]
        lines += [f"session={directory.name} stage={stage} samples={stage_total} unique_pcs={len(ranked)} top={len(top)}",
                  "按 PC 跨层/IO桶聚合；sample_share 不是耗时占比；保留首轮和所有IO量。",
                  "domain按DSO判断（旧缓存没有cpumode）；kernel/unknown单列，不展开内核分析。",
                  "DTLB hit/miss/NA分开统计weight，0值保留；supported=0是NA，不是0%miss。"]
        for domain, entries in domain_ranked.items():
            domain_total = sum(n for _,n in entries)
            lines.append(f"domain={domain} samples={domain_total} unique_pcs={len(entries)}")
            cells = sorted(((access, kind, cell) for (s,d,access,kind),cell in stage_memory.items()
                            if s == stage and d == domain), key=lambda x: x[2].counts['samples'], reverse=True)
            lines.append(f"  address_classes={len(cells)} shown={min(12,len(cells))}")
            for access, kind, cell in cells[:12]:
                lines.append(f"  address={kind} access={access}: {cell.text()}")
        summary.append(f"hotspot_stage={stage} samples={stage_total} unique_pcs={len(ranked)} top_samples={sum(n for _,n in top)}")
        for hot, count in top:
            sample, hc = examples[hot], hot_counts[hot]
            domain = sample_domain(sample)
            lines.append(f"{count} samples sample_share={count/stage_total:.2%} domain={domain} pc={hot[3]:#x} dso={hot[1]} symbol={hot[2]}")
            lines.append(f"  load={hc['load_samples']} store={hc['store_samples']} "
                         f"DTLB_miss/supported={hc['dtlb_miss_samples']}/{hc['dtlb_supported_samples']} "
                         f"L3_miss/supported={hc['l3_miss_samples']}/{hc['l3_supported_samples']} "
                         f"low_sample={count < 100}; supported=0 means NA")
            lines.append("  sample_latency_weight (not wall ns): "+stats(hot_weights[hot]))
            for kind, _ in sorted(hot_addresses[hot].items()):
                for access in ('load', 'store', 'load+store', 'NA'):
                    cell = hot_memory.get((hot, access, kind))
                    if cell is not None:
                        lines.append(f"  conditional address={kind} access={access}: {cell.text()}")
            distribution = hot_breakdown[hot]
            for axis, label in enumerate(('op','layer','io_bucket')):
                marginal = collections.Counter()
                for dims,n in distribution.items():
                    marginal[dims[axis]] += n
                lines.append(f"  {label}_samples="+str(marginal.most_common(12)))
            lines.append("  op/layer/io_bucket top="+str(distribution.most_common(8)))
            lines.append("  memory_samples="+str([(k[7:],v) for k,v in hc.items() if k.startswith('memory=')]))
            lines.append("  address_examples="+str({k:[hex(v) for v in values] for k,values in hot_addresses[hot].items()}))
            lines.append("  datasrc_samples="+str([(k,v) for k,v in hc.items() if k.startswith('datasrc=')]))
            if domain != 'kernel':
                identity = (hot[1], hot[3], sample.get('dso_bid'))
                if identity not in disassembly:
                    disassembly[identity] = symbolize(sample, code_maps)
                lines.extend(disassembly[identity])
    hotlines['ROI_COMPARE'] = [f"session={directory.name}", *comparison.lines()]
    slow = [f"session={directory.name}"]
    for row in sorted((r for r in rows if r["stage"] in ("FULL_PREPARE", "GATHER", "COMMIT_PREFETCH")),
                      key=lambda r: r["us"], reverse=True)[:30]:
        slow.append(str(row) + (f" gather_GBps={row['io_count']*656/(row['us']*1000):.3f}"
                               if row["stage"] == "GATHER" and row["us"] else ""))
    try:
        if (directory / "faults.data").exists() and calibration is None:
            raise ValueError("page-fault ROI association requires this run's clock calibration")
        fault_lines, fault_issues = page_fault_report(directory, perf, rows, timelines, delta)
        hotlines["PAGE_FAULTS"].extend(fault_lines)
        issues.extend(fault_issues)
    except Exception as exc:
        message = f"session={directory.name} page_faults=INCOMPLETE: {exc}"
        hotlines["PAGE_FAULTS"].append(message); issues.append(message)
    return summary, hotlines, slow, issues


def report(run, perf="perf", partial=None):
    run = Path(run)
    summary = ["Pool ROI / SPE：采样位置与延迟相关性，不自动证明 LLC/TLB 是原因。",
               "SPE 无调用栈；weight 是样本 latency，禁止相加当 wall time。未采集 IPC/精确计数/collision，均为 NA。"]
    hot = collections.defaultdict(list)
    slow, failures, diagnostics = [], [], []
    if partial is not None:
        if Path(partial).name != partial:
            raise ValueError("--partial 只接受每个 Session 下的文件名，不接受路径")
        summary.insert(0, "PARTIAL: 显式读取截断样本；不启动 perf script，不认证完整采集。")
    if (run / "run-status.json").exists():
        failures.extend(json.loads((run / "run-status.json").read_text()).get("errors", []))
    for ready in sorted((run / "raw" / "roi").glob("*/ready.json")):
        source = None
        try:
            if partial is not None:
                source = PartialSamples(ready.parent, partial)
            detail, errors = diagnose_session(ready.parent, perf, source)
            diagnostics.append(json.dumps(detail, ensure_ascii=False, indent=2))
            failures.extend(errors)
            summary.append(f"session={ready.parent.name} decoded_samples={detail.get('decoded_samples', 'UNKNOWN')} "
                           f"target_samples={detail.get('target_samples', 'UNKNOWN')} "
                           f"roi_count={detail.get('roi_count', 'UNKNOWN')} clock={detail['clock_status']} "
                           f"decode={detail['decode_status']}")
            if any(detail[k] != "OK" for k in ("ready_status", "clock_status", "decode_status", "roi_status")):
                summary.append("ROI association=NOT_RUN；详见 diagnostics.txt，不代表 SPE 样本为零。")
                continue
            s, h, r, issues = analyze_session(ready.parent, perf, source)
            summary.extend(s); slow.extend(r)
            for stage, lines in h.items():
                hot[stage].extend(lines)
            failures.extend(issues)
        except Exception as exc:
            failures.append(f"{ready.parent.name}: {type(exc).__name__}: {exc}")
        finally:
            if source is not None:
                source.close()
    if not list((run / "raw" / "roi").glob("*/ready.json")):
        failures.append("target worker never connected; no ROI/SPE")
    for path in sorted((run / "raw").glob("overlap-*.csv")):
        try:
            with path.open() as f:
                rows = list(csv.DictReader(f))
            complete = [r for r in rows if r.get("completion_cqe_us")]
            for label, start, end in (("total", "first_seen_us", "completion_cqe_us"),
                                      ("queue", "first_seen_us", "accepted_us"),
                                      ("reply", "accepted_us", "completion_cqe_us")):
                summary.append(f"{path.name} {label}_us " + stats([float(r[end])-float(r[start]) for r in complete]))
            slow += [path.name + " " + str(r) for r in sorted(complete,
                     key=lambda r: float(r['completion_cqe_us'])-float(r['first_seen_us']), reverse=True)[:30]]
        except Exception as exc:
            failures.append(f"overlap parse: {path.name}: {exc}")
    summary += ["quality=" + ("PARTIAL_INCOMPLETE" if failures and partial else "PARTIAL" if partial else "INCOMPLETE" if failures else "CHECKED"), *failures,
                "raw/保留 perf.data、全量 ROI、日志。单 worker 不能代表所有 rank 的尾延迟。",
                "同 io_count 桶中对比阶段 wall time、DTLB/cache 样本与地址；低样本先跨请求聚合。",
                "Gather 不慢但 total 慢时，需看未采样 worker/回包/观察阶段，不能直接归因 URMA。"]
    suffix = "-partial" if partial else ""
    label = "PARTIAL: 仅含已解码前缀；不是全程热点或尾延迟分布。\n" if partial else ""
    limited(run / f"summary{suffix}.txt", "\n".join(summary))
    empty = "No ROI hotspots produced; inspect diagnostics/summary; this does not prove zero SPE samples."
    limited(run / f"hotspots{suffix}.txt", label + ("\n".join(line for stage,lines in hot.items()
            if stage not in ('ROI_COMPARE', 'PAGE_FAULTS') for line in lines) or empty), 128)
    for stage, name in (("CLASSIFY_UNION", "classify"), ("GATHER", "gather")):
        limited(run / f"hotspots-{name}{suffix}.txt", label + ("\n".join(hot[stage]) or empty), 64)
    limited(run / f"roi-memory-compare{suffix}.txt", label + ("\n".join(hot['ROI_COMPARE']) or empty), 128)
    limited(run / f"page-faults{suffix}.txt", ("SPE 是 partial；缺页使用独立完整记录，ROI 计数不按 SPE 前缀裁剪。\n" if partial else "")
            + ("\n".join(hot['PAGE_FAULTS']) or "Page faults 未完成分析；见 diagnostics。"), 64)
    limited(run / f"slow_requests{suffix}.txt", label + ("\n".join(slow) or "No completed ROI/requests."))
    preflight = run / "raw/preflight/diagnostics.txt"
    if preflight.exists():
        diagnostics.insert(0, "PREFLIGHT\n" + preflight.read_text())
    limited(run / f"diagnostics{suffix}.txt", label + ("\n".join(diagnostics) or "No capture diagnostics; see precheck.txt"), 64)
    return not failures
