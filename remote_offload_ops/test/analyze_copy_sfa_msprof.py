#!/usr/bin/env python3
"""CopySFA 单算子性能准入：同布局的原生 SFA vs 融合，不将细粒度最大值相加。"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from analyze_remote_offload_msprof import read_tasks,invocations,percentile


def analyze(path,warmup,iterations,layers=1,bs=32,misses=400,delay_us=0,resident_input=False):
    if warmup<0 or iterations<1 or layers<1: raise ValueError("invalid sample counts")
    tasks=read_tasks(Path(path))
    copies=invocations(tasks,("a5copysfamtpc8",))
    bases=invocations(tasks,("a5sparsetailattentionmtpc8",))
    total=(warmup+iterations)*layers
    if len(copies)<total or len(bases)!=total:
        raise ValueError(f"unexpected calls: copy={len(copies)} baseline={len(bases)} expected={total}")
    # Graph 首次 capture 可能额外执行 CopySFA；每个 oracle 前取最近一次，避免位置错配。
    pairs=[]; previous=float("-inf")
    for baseline in bases:
        eligible=[c for c in copies if previous<=c.start_us and c.end_us<=baseline.start_us]
        if not eligible: raise ValueError("missing CopySFA before baseline")
        pairs.append((eligible[-1],baseline)); previous=baseline.end_us
    samples=pairs[warmup*layers:]
    copy=[c.duration_us for c,_ in samples]; base=[b.duration_us for _,b in samples]
    delta=[c-b for c,b in zip(copy,base)]
    c50,b50=statistics.median(copy),statistics.median(base)
    gate=c50<=b50*1.01
    return dict(bs=bs,union_misses_per_request=misses,union_payload_bytes=bs*misses*656,
        resident_input=int(resident_input),kv_source="resident" if resident_input else "staging",
        scatter=int(not resident_input),
        layers=layers,samples=len(samples),warmup=warmup,host_publish_delay_us=delay_us,
        baseline_sfa_mean_us=statistics.fmean(base),copy_sfa_mean_us=statistics.fmean(copy),
        baseline_sfa_p50_us=b50,copy_sfa_p50_us=c50,baseline_sfa_p90_us=percentile(base,0.9),
        copy_sfa_p90_us=percentile(copy,0.9),paired_overhead_p50_us=statistics.median(delta),
        baseline_sfa_p95_us=percentile(base,0.95),copy_sfa_p95_us=percentile(copy,0.95),
        paired_overhead_p50_pct=statistics.median([(c/b-1)*100 for c,b in zip(copy,base)]),
        copy_payload_GBps=bs*misses*656*len(copy)/(sum(copy)*1000) if misses and not resident_input else "",
        copy_token_IOPS=round(bs*misses*len(copy)*1e6/sum(copy)) if misses and not resident_input else "",
        overhead_percent=(c50/b50-1)*100,speedup=b50/c50,
        gate="PASS" if gate else "FAIL",criterion="copy_p50<=baseline_p50*1.01",
        scope="single_operator_resident_ready_no_scatter_not_urma" if resident_input else "single_operator_not_end_to_end",
        discarded_capture_calls=len(copies)-len(pairs))


def print_gate(result):
    print(f"SFA: mean_us={result['baseline_sfa_mean_us']:.3f} "
          f"CopySFA: mean_us={result['copy_sfa_mean_us']:.3f}",flush=True)
    print("COPY_SFA_PERF_JSON "+json.dumps(result),flush=True)
    color="\033[32m" if result["gate"]=="PASS" else "\033[31m"
    print(f"{color}COPY_SFA_GATE {result['gate']} native={result['baseline_sfa_p50_us']:.3f}us "
          f"copy={result['copy_sfa_p50_us']:.3f}us overhead={result['overhead_percent']:.2f}% "
          "(单算子，容许 1% 回退)\033[0m",flush=True)


def collect(directory,batches,misses):
    """汇总矩阵各case已经解析的summary.csv；不合并不同case的原始task。"""
    directory=Path(directory)
    if not directory.is_dir(): raise ValueError(f"目录不存在：{directory}")
    columns=dict(native_mean_us="baseline_sfa_mean_us",native_p50_us="baseline_sfa_p50_us",
        native_p95_us="baseline_sfa_p95_us",copy_mean_us="copy_sfa_mean_us",
        copy_p50_us="copy_sfa_p50_us",copy_p95_us="copy_sfa_p95_us",
        paired_overhead_p50_us="paired_overhead_p50_us",paired_overhead_p50_pct="paired_overhead_p50_pct",
        payload_bytes="union_payload_bytes",copy_payload_GBps="copy_payload_GBps",copy_token_IOPS="copy_token_IOPS")
    rows=[]; failed=False
    print("\nCopySFA ready矩阵性能汇总（单位us；无Pool、无网络等待）",flush=True)
    for bs in batches:
        for miss in misses:
            row=dict(bs=bs,union_misses_per_request=miss)
            path=directory/f"b{bs}_m{miss}"/"summary.csv"
            try:
                with path.open(newline="",encoding="utf-8-sig") as file: records=list(csv.DictReader(file))
                if len(records)!=1: raise ValueError("summary.csv必须恰好一行")
                sample=records[0]
                if (int(sample["bs"])!=bs or int(sample["union_misses_per_request"])!=miss or
                    int(sample["layers"])!=1 or float(sample["host_publish_delay_us"])!=0):
                    raise ValueError("配置不符合单层ready矩阵")
                row.update({out:sample[src] for out,src in columns.items()})
                row.update(resident_input=sample.get("resident_input","0"),
                    kv_source=sample.get("kv_source","staging"),scatter=sample.get("scatter","1"),
                    update_mirror=sample.get("update_mirror",""))
                # 功能/解析成功不等于性能准入PASS，回退仍保留真实结果。
                row["status"]="ok"
                print(f"bs={bs} miss={miss} SFA={float(row['native_mean_us']):.3f} "
                      f"CopySFA={float(row['copy_mean_us']):.3f}",flush=True)
            except (OSError,ValueError,KeyError) as error:
                failed=True; row["status"]="missing_or_invalid_summary"
                print(f"bs={bs} miss={miss} status={row['status']}",flush=True)
                print(f"{path}: {error}",file=sys.stderr)
            rows.append(row)
    output=directory/"sfa_results.csv"
    with output.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=["bs","union_misses_per_request",*columns,
            "resident_input","kv_source","scatter","update_mirror","status"])
        writer.writeheader(); writer.writerows(rows)
    print(f"CSV: {output}",flush=True)
    return int(failed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile",type=Path); p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--iterations",type=int,default=10); p.add_argument("--layers",type=int,default=1)
    p.add_argument("--bs",type=int,default=32); p.add_argument("--misses",type=int,default=400)
    p.add_argument("--delay-us",type=int,default=0)
    p.add_argument("--resident-input",action="store_true",help="标记mock resident免Scatter结果；不能从kernel名自动区分")
    p.add_argument("--collect",action="store_true",help="汇总copy-sfa-profile.sh的各case summary.csv")
    p.add_argument("--batches",type=int,nargs="+",default=[1,8,16,24,32])
    p.add_argument("--miss-list",type=int,nargs="+",default=[0,100,300,500,1000,2048])
    a=p.parse_args()
    if a.collect: raise SystemExit(collect(a.profile,a.batches,a.miss_list))
    print_gate(analyze(a.profile,a.warmup,a.iterations,a.layers,a.bs,a.misses,a.delay_us,a.resident_input))
