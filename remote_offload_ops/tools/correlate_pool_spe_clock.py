#!/usr/bin/env python3
"""独立的 SPE/ROI 时钟关联：按专属地址识别阶段，不用时间窗口认领样本。"""
import argparse
import collections
import csv
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

from pool_roi_report import decode, limited, log_tail, perf_metadata


def phase_bounds(phases, samples, tolerance_ns, min_samples):
    """sample_time = F(实际访存计数器) + delta；仅用地址所属阶段限制 delta。"""
    results=[]
    for phase, stamps in zip(phases, samples):
        row=dict(phase=phase["phase"], samples=len(stamps))
        if stamps:
            first, last=min(stamps), max(stamps)
            row.update(first_minus_begin_ns=first-phase["begin"],
                       last_minus_end_ns=last-phase["end"],
                       offset_lower_ns=last-phase["end"], offset_upper_ns=first-phase["begin"],
                       outside_tolerance=sum(t<phase["begin"]-tolerance_ns or
                                             t>phase["end"]+tolerance_ns for t in stamps))
        results.append(row)
    if not results or any(r["samples"]<min_samples for r in results):
        return dict(status="INCONCLUSIVE", reason="各阶段有效地址样本不足", phases=results)
    low=max(r["offset_lower_ns"] for r in results)
    high=min(r["offset_upper_ns"] for r in results)
    # 不通过搜索平移量把数据强行对齐；只报告未经修正的边界约束。
    if low>high:
        status, reason="FAIL", "不存在满足全部阶段的单一偏移；检查漂移、边界语义、异常样本"
    elif low>tolerance_ns or high < -tolerance_ns:
        status, reason="FAIL", "样本支持的偏移区间与允许误差不相交"
    elif any(r["offset_lower_ns"] < -tolerance_ns or r["offset_upper_ns"] > tolerance_ns for r in results):
        status, reason="INCONCLUSIVE", "至少一个阶段的边界样本不够紧，不能界定到指定精度"
    else:
        status, reason="PASS", "各阶段支持的偏移区间均在允许误差内（不是零误差证明）"
    return dict(status=status, reason=reason, offset_interval_ns=[low,high], phases=results)


def analyze(directory, perf, tolerance_us, min_samples):
    out={"tolerance_us":tolerance_us,"status":"INCONCLUSIVE"}
    try:
        meta=json.loads((directory/"ready.json").read_text())
        out["ready"]=meta
        if meta["clock"]!="cntvct":
            raise ValueError("requires real ARM CNTVCT")
        convert, issues=perf_metadata(directory/"perf.data",out)
        out["perf_issues"]=issues
        anchors=[]
        for prefix in ("","end_"):
            tick=meta[prefix+"anchor_tick"]
            mid=(meta[prefix+"anchor_before_ns"]+meta[prefix+"anchor_after_ns"])//2
            anchors.append(dict(perf_ns=convert(tick),monotonic_ns=mid,
                                delta_ns=convert(tick)-mid,
                                bracket_ns=meta[prefix+"anchor_after_ns"]-meta[prefix+"anchor_before_ns"]))
        out["anchors"]=anchors
        out["monotonic_offset_change_ns"]=anchors[1]["delta_ns"]-anchors[0]["delta_ns"]
        out.update(calibration_version=1,
                   fixed_delta_ns=(anchors[0]["delta_ns"]+anchors[1]["delta_ns"])//2,
                   delta_tolerance_ns=round(tolerance_us*1000))
        scale=((convert(meta["anchor_tick"]+meta["frequency"])-anchors[0]["perf_ns"]) & ((1<<64)-1))-10**9
        out["scale_error_ns"]=scale
        with (directory/"phases.csv").open() as f:
            phases=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
        if len(phases)!=8 or len({p["phase"] for p in phases})!=8:
            raise ValueError("probe requires eight distinct phases")
        for p in phases:
            p.update(begin=convert(p["begin_tick"]),end=convert(p["end_tick"]))
            if p["end"]<=p["begin"] or p["bytes"]<=0:
                raise ValueError("invalid phase interval/range")
        for i,p in enumerate(phases):
            for q in phases[i+1:]:
                if max(p["base"],q["base"]) < min(p["base"]+p["bytes"],q["base"]+q["bytes"]):
                    raise ValueError("phase address ranges overlap")
        samples=[[] for _ in phases]
        threads=collections.Counter()
        target=addressless=unclassified=0
        with decode(directory,perf).open() as f:
            for line in f:
                sample=json.loads(line)
                threads[(sample.get("pid"),sample.get("tid"))]+=1
                if sample.get("pid")!=meta["pid"] or sample.get("tid")!=meta["main_tid"]:
                    continue
                target+=1
                addr=sample.get("addr")
                if not addr:
                    addressless+=1
                    continue
                for i,p in enumerate(phases):
                    if p["base"]<=addr<p["base"]+p["bytes"]:
                        if sample.get("time") is None:
                            raise ValueError("phase sample has no timestamp")
                        samples[i].append(sample["time"])
                        break
                else:
                    unclassified+=1
        out.update(decoded_samples=sum(threads.values()),target_samples=target,
                   addressless_samples=addressless,other_address_samples=unclassified,
                   threads=[dict(pid=k[0],tid=k[1],samples=v) for k,v in threads.most_common(16)])
        out.update(phase_bounds(phases,samples,round(tolerance_us*1000),min_samples))
        if not target:
            out.update(status="INCONCLUSIVE",reason="PID/TID 未匹配；建议 --pid=host，不能忽略身份校验")
        elif addressless == target:
            out.update(status="INCONCLUSIVE",reason="全部目标样本缺失有效数据地址；检查 perf memory-event 解码/导出，不是采样数量不足")
        if issues or abs(scale)>1000 or (directory/"capture-failed").exists():
            out.update(status="INCONCLUSIVE",reason="采集损失/失败或时间转换尺度异常，不能认证")
        if (abs(out["monotonic_offset_change_ns"]) > tolerance_us*1000 or
                max(a["bracket_ns"] for a in anchors)>tolerance_us*1000):
            out.update(status="INCONCLUSIVE",reason="monotonic 偏移变化或锚点读取不确定性超过门槛")
    except Exception as exc:
        out.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
    for name in ("perf.log","decode.log","build.log","capture-failed"):
        out[name]=log_tail(directory/name)
    return out


def capture(args, raw):
    if platform.system()!="Linux" or platform.machine() not in ("aarch64","arm64"):
        raise RuntimeError("需要 Linux ARM64；其它机器只能 --analyze-only")
    allowed=os.sched_getaffinity(0)
    cpu=args.cpu if args.cpu is not None else min(allowed)
    if cpu not in allowed:
        raise ValueError("CPU outside allowed cpuset")
    pmus=sorted(Path("/sys/bus/event_source/devices").glob("arm_spe_*"))
    pmu=Path("/sys/bus/event_source/devices")/args.pmu if args.pmu else (pmus[0] if pmus else None)
    if pmu is None:
        raise RuntimeError("SPE PMU unavailable")
    for key in ("jitter","ts_enable","load_filter","store_filter"):
        if not (pmu/"format"/key).exists():
            raise RuntimeError(f"SPE PMU lacks {key}")
    event=f"{pmu.name}/jitter=1,ts_enable=1,load_filter=1,store_filter=1"
    event+=",pct_enable=0/" if (pmu/"format/pct_enable").exists() else "/"
    exe=raw/"clock-probe"
    build=[*shlex.split(args.cxx),"-std=c++17","-O2","-g","-pthread",
           str(Path(__file__).with_name("pool_roi_clock_probe.cpp")),"-o",str(exe)]
    cmd=["taskset","-c",str(cpu),args.perf,"record","-e",event,"-c",str(args.period),
         "-m","1M,16M","-T","-d","--sample-cpu","--no-inherit",
         "-o",str(raw/"perf.data"),"--",str(exe),str(raw),"--phases"]
    (raw/"commands.json").write_text(json.dumps(dict(cpu=cpu,build=build,perf=cmd),indent=2))
    for command,log,timeout in ((build,"build.log",60),(cmd,"perf.log",30)):
        with (raw/log).open("w") as f:
            p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        if p.returncode:
            raise RuntimeError(f"{log}: exit_code={p.returncode}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("tmp/spe-clock-"+time.strftime("%Y%m%d-%H%M%S")))
    p.add_argument("--analyze-only",type=Path,help="本工具或 profile_pool_inference 的已有 output 目录，无需重新采集")
    p.add_argument("--cpu",type=int,help="固定探针CPU，默认当前cpuset最小CPU；请避开业务核")
    p.add_argument("--pmu",help="默认第一个 arm_spe_*；异构机器需选择支持目标CPU的PMU")
    p.add_argument("--period",type=int,default=2048)
    p.add_argument("--tolerance-us",type=float,default=20)
    p.add_argument("--min-samples",type=int,default=100)
    p.add_argument("--perf",default="perf")
    p.add_argument("--cxx",default=os.environ.get("CXX","c++"))
    args=p.parse_args()
    if args.period<=0 or not 0 < args.tolerance_us < float("inf") or args.min_samples<1:
        p.error("period/tolerance/min-samples 必须为正数")
    root=(args.analyze_only or args.output).resolve()
    raw=root/"raw"
    if args.analyze_only and (raw/"preflight/phases.csv").exists():
        raw=raw/"preflight"
    if not args.analyze_only:
        root.mkdir(parents=True,exist_ok=False)
        raw.mkdir()
        print(f"SPE_CLOCK_BEGIN output={root}; CPU only, no Pool/model",flush=True)
        try:
            capture(args,raw)
        except Exception as exc:
            (raw/"capture-failed").write_text(f"{type(exc).__name__}: {exc}")
    elif not (raw/"phases.csv").exists():
        p.error("--analyze-only 目录中没有 raw/phases.csv 或 raw/preflight/phases.csv")
    result=analyze(raw,args.perf,args.tolerance_us,args.min_samples)
    if (raw/"commands.json").exists():
        result["commands"]=json.loads((raw/"commands.json").read_text())
    limited(root/"clock-details.txt",json.dumps(result,ensure_ascii=False,indent=2),32)
    (raw/"clock-result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    lines=[f"SPE_CLOCK status={result['status']} tolerance_us={args.tolerance_us}",result["reason"],
           f"decoded={result.get('decoded_samples','NA')} target={result.get('target_samples','NA')}",
           f"perf-minus-monotonic anchors={result.get('anchors','NA')}",
           f"offset_interval_ns={result.get('offset_interval_ns','NA')}; 正值表示样本晚于ROI时钟",
           "phase samples first-begin(us) last-end(us) feasible_offset(us) outside_tolerance"]
    for r in result.get("phases",[]):
        if not r["samples"]:
            lines.append(f"{r['phase']} 0 NA NA NA NA")
        else:
            lines.append(f"{r['phase']} {r['samples']} {r['first_minus_begin_ns']/1000:.3f} "
                         f"{r['last_minus_end_ns']/1000:.3f} "
                         f"[{r['offset_lower_ns']/1000:.3f},{r['offset_upper_ns']/1000:.3f}] {r['outside_tolerance']}")
    lines.append("仅验证本次CPU/配置/窗口；不自动校正时间、不修改正式采集门禁、不证明任意短ROI零误差。")
    limited(root/"clock-summary.txt","\n".join(lines),16)
    print("\n".join(lines),flush=True)
    return 0 if result["status"]=="PASS" else 1


if __name__=="__main__":
    sys.exit(main())
