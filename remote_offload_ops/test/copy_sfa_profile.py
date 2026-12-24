"""CopySFA 每 query/subblock 累计值；不套用旧 Consume 的互斥阶段定义。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import statistics
import sys

PROFILE_VERSION=4
SIMD_MARKER=0x53494D44
SIMD_COUNTERS=("simd_mirror_windows","simd_record_loads","simd_mirror_read_bytes",
               "simd_mirror_write_bytes","simd_record_read_bytes")
AIC_PHASES=("aic_mirror_poll_us","aic_mirror_update_us","aic_mirror_tail_us","aic_mirror_active_us")
PHASES=("route_prepare_us","miss_plan_load_us","miss_wait_us","install_submit_us",
        "mirror_update_us","drain_us")


def records(raw,generations,*,profile_version,layer_offset=0,update_mirror=True,resident_input=False):
    if profile_version!=PROFILE_VERSION:
        raise ValueError("CopySFA profile v4 required: 32 words, AIC/SIMD mirror")
    output=[]
    for local_layer,batches in enumerate(raw):
        layer=local_layer+layer_offset
        for request,queries in enumerate(batches):
            # v4扩展：word24标记实际收尾query+1；旧纯AIC日志全0，仍按Q0解释。
            marked=[q for q,blocks in enumerate(queries) if len(blocks[0])==32 and blocks[0][24]]
            if not update_mirror and any(len(v)!=32 or v[6] or any(v[16:32]) for blocks in queries for v in blocks):
                raise ValueError(f"disabled mirror contains index work at {layer}/{request}")
            simd=any(len(v)==32 and v[25]==SIMD_MARKER for blocks in queries for v in blocks)
            if simd and any(len(v)!=32 or v[25]!=SIMD_MARKER or any(v[16:25]) for blocks in queries for v in blocks):
                raise ValueError(f"SIMD mirror marker/AIC work mismatch at {layer}/{request}")
            if not simd and any(len(v)==32 and any(v[25:32]) for blocks in queries for v in blocks):
                raise ValueError(f"unknown mirror backend at {layer}/{request}")
            index_query=marked[0] if marked else 0
            if marked and (len(marked)!=1 or any(v[24]!=index_query+1 for v in queries[index_query])):
                raise ValueError(f"CopySFA index owner marker mismatch at {layer}/{request}")
            for query,blocks in enumerate(queries):
                for block,v in enumerate(blocks):
                    if len(v)!=32 or v[0]!=generations[local_layer][request//16] or v[1] or v[14:16]!=[layer,request]:
                        raise ValueError(f"CopySFA profile/status mismatch at {layer}/{request}/{query}/{block}: {v}")
                    if v[11]<v[8] or v[8]==0:
                        raise ValueError(f"CopySFA timestamps invalid: {v}")
                    if resident_input and (v[12] or v[5]):
                        raise ValueError("resident mode must not report KV installation work")
                    output.append(dict(profile_version=PROFILE_VERSION,layer=layer,group=request//16,request=request,query=query,subblock=block,
                        generation=v[0],**dict(zip(PHASES,(x/1000 for x in v[2:8]))),
                        v0_window_us=(v[11]-v[8])/1000,
                        first_local_tick=v[9],first_miss_tick=v[10],
                        installed=v[12],union_misses=v[13],
                        **dict(zip(AIC_PHASES,(x/1000 for x in v[16:20]))),
                        aic_mirror_chunks=v[20],aic_mirror_records=v[21],aic_mirror_stores=v[22],
                        aiv_index_result_wait_us=v[23]/1000,
                        index_result=update_mirror and (simd or query==index_query),
                        index_backend="simd" if simd else "aic" if update_mirror else "disabled",
                        **dict(zip(SIMD_COUNTERS,v[26:31])),simd_mirror_tail_us=v[31]/1000,
                        index_window_queries=(4 if simd else index_query+1) if update_mirror else 0,
                        update_mirror=update_mirror,resident_input=resident_input))
    return output


def percentile(values,p):
    values=sorted(values)
    index=(len(values)-1)*p
    lo=int(index); hi=min(lo+1,len(values)-1)
    return values[lo]+(values[hi]-values[lo])*(index-lo)


class ProfileSummary:
    """按 G/query/subblock 汇总已校验记录，不把请求 owner 与其它核的零值混合。"""
    def __init__(self,warmup=0):
        self.warmup=warmup
        self.samples=[]
        self.seen=set()
        self.discarded=0

    def add(self,payload):
        if payload.get("profile_version")!=PROFILE_VERSION:
            raise ValueError("需要 profile_version=4 的 COPY_SFA_PROFILE_JSON；旧索引模式计时不能混入")
        step,layer=payload["step"],payload["layer"]
        key=(step,layer)
        if key in self.seen:
            raise ValueError(f"重复的 step/layer {key}；请分别分析不同运行的日志")
        self.seen.add(key)
        raw=payload["raw"]
        generation=payload.get("generations")
        if generation is None:  # 日志未显式输出 generations 时，仍校验组内一致性。
            generation=[raw[b][0][0][0] for b in range(0,len(raw),16)]
        rows=records([raw],[generation],profile_version=PROFILE_VERSION,layer_offset=layer,
                     update_mirror=payload.get("update_mirror",True),resident_input=payload.get("resident_input",False))
        if step<self.warmup:
            self.discarded+=1
            return
        for row in rows: row["step"]=step
        self.samples.extend(rows)

    def print(self):
        if not self.samples:
            raise ValueError("没有非 warmup 的 CopySFA profile 样本")
        rows=self.samples
        modes={r["resident_input"] for r in rows}
        if len(modes)!=1:
            raise ValueError("不能混合staging与resident模式的profile")
        steps={r["step"] for r in rows}; layers={r["layer"] for r in rows}
        print(f"COPY_SFA_PROFILE_SUMMARY version=4 steps={len(steps)} layers={len(layers)} "
              f"records={len(rows)} discarded_warmup_calls={self.discarded}",flush=True)
        if True in modes:
            print("resident_input=1：KV预安装；无Scatter，mirror更新保留；不代表真实URMA直写已验收。",flush=True)
        print("单位 us；单元格为 p50/p90，按 G/query/subblock 汇总请求和层；零值保留。",flush=True)
        print("G Q V samples     prepare       plan       wait    install     mirror      drain  v0_window",flush=True)
        groups=defaultdict(list)
        for row in rows: groups[row["group"],row["query"],row["subblock"]].append(row)
        for key,group in sorted(groups.items()):
            cells=[]
            for name in (*PHASES,"v0_window_us"):
                values=[r[name] for r in group]
                cells.append(f"{statistics.median(values):.2f}/{percentile(values,.9):.2f}")
            print(f"{key[0]} {key[1]} {key[2]} {len(group):7d} "+" ".join(f"{c:>10}" for c in cells),flush=True)
        owners=[r for r in rows if r["index_backend"]=="aic" and r["index_result"] and r["subblock"]==0]
        simd=[r for r in rows if r["index_backend"]=="simd"]
        misses=[r["union_misses"] for r in rows if r["query"]==0 and r["subblock"]==0]
        print(f"每请求 union miss：min={min(misses)} p50={statistics.median(misses):g} max={max(misses)}",flush=True)
        if max(misses)==0:
            print("当前汇总全部为零 miss；若要测固定 miss 负载，请在单测中加 --perf。",flush=True)
        if owners:
            windows=[r["index_window_queries"] for r in owners]
            print(f"索引owner的query窗口：min={min(windows)} p50={statistics.median(windows):g} max={max(windows)}",flush=True)
            print("AIC mirror明细（在owner最后query的V0记录一次；active含poll/update，tail与active重叠，不相加）：",flush=True)
            for name in (*AIC_PHASES,"aic_mirror_chunks","aic_mirror_records","aic_mirror_stores"):
                values=[r[name] for r in owners]
                print(f"  {name} p50={percentile(values,.5):.3f} p90={percentile(values,.9):.3f}",flush=True)
        if simd:
            print("SIMD mirror：四query×双AIV的独占4KiB窗口；mirror列为推进提交/依赖等待累计，不是纯Vector耗时。",flush=True)
            requests=defaultdict(list)
            for row in simd: requests[row["step"],row["layer"],row["request"]].append(row)
            for name in SIMD_COUNTERS:
                values=[sum(r[name] for r in group) for group in requests.values()]
                print(f"  {name}/request p50={percentile(values,.5):.0f} p90={percentile(values,.9):.0f}",flush=True)
            tails=[r["simd_mirror_tail_us"] for r in simd]
            print(f"  simd_mirror_tail_us/worker p50={percentile(tails,.5):.3f} p90={percentile(tails,.9):.3f}",flush=True)
        if not owners and not simd:
            print("update_mirror=0：本次无索引更新及其done/ACK等待；KV安装与最终drain仍保留。",flush=True)
        print("关键阶段长尾（单条记录，不相加）：",flush=True)
        index_workers=[r for r in rows if r["index_result"]]
        for name,population in (("miss_plan_load_us",rows),("mirror_update_us",index_workers),
                                ("miss_wait_us",rows),("install_submit_us",rows),("aiv_index_result_wait_us",index_workers)):
            if not population: continue
            worst=max(population,key=lambda r:r[name])
            print(f"  {name} max={worst[name]:.2f} step={worst['step']} layer={worst['layer']} "
                  f"G={worst['group']} request={worst['request']} Q={worst['query']} V={worst['subblock']}",flush=True)
        print("注意：V0 window 不含全部 epilog，也不是完整 kernel 时延；阶段/不同核不可相加。"
              "AIC模式mirror为owner整个窗口的active；SIMD模式为本query推进累计，尾部包含推进与drain；"
              "install 是提交时间，不含后续 raw 复用等待。完整时延仍看无细粒度打点的 msprof。",flush=True)


def read_log(path,warmup=0):
    summary=ProfileSummary(warmup)
    text=Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("{"):
        summary.add(json.loads(text))
    else:
        marker="COPY_SFA_PROFILE_JSON "
        for line in text.splitlines():
            prefix, found, payload = line.partition(marker)
            if found and (not prefix or prefix[-1].isspace()):
                summary.add(json.loads(payload))
    if not summary.seen: raise ValueError("未找到单算子的 COPY_SFA_PROFILE_JSON")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="汇总 CopySFA 单测 v4 JSON/终端日志，不依赖 Torch/NPU")
    parser.add_argument("log",type=Path)
    parser.add_argument("--warmup",type=int,default=0,help="排除 step < warmup，与采集参数一致")
    args=parser.parse_args()
    if args.warmup<0: parser.error("warmup 必须非负")
    print("REPRODUCE_COMMAND: "+shlex.join([sys.executable,*sys.argv]),flush=True)
    read_log(args.log,args.warmup).print()
