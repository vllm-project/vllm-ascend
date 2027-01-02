#!/usr/bin/env python3
"""真实 CopySFA 单算子：预置生产 reply，不建链；校验 SFA、安装和 mirror（owners 仅作 CPU oracle）。

--delay-us：Host 延迟后在另一流 SDMA 发布 completion（仅 eager）。
原生 SFA 是数值参考；本脚本的链外 fixture/同步不作为性能统计。
--no-update-mirror：校验关闭索引维护后仍正确计算/安装；每轮结束由fixture推进mirror。
--resident-input：mock在计时外预装KV并生成miss slot routes；无Scatter，仍更新mirror。
--event-perf：固定ready输入，用设备Event测eager完整调用或ACL Graph replay，不计capture/fixture恢复/校验。
--benchmark-path copy|split：同一fixture上测独立Scatter或Scatter→原生SFA，仅限无mirror的Event对照。
--benchmark-path split-scatter：仅捕获Split的Scatter（含slots生成），不调用后续SFA。
--reuse-perf-inputs：固定单层perf在图外复用输入，仅恢复受影响的KV行，仍逐轮校验。
--graph-launches N --skip-verify：同一原生ACL Graph内连续运行N次同一路径的诊断，报告每次均摊时延。
--split-input miss-plan：Scatter设备核直接解析已就绪回包；split同时输出原生SFA slots。
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import sys
import time
import subprocess
import statistics
ROOT=Path(__file__).resolve().parents[1]


def flatten_reply_metadata(torch,offsets,replies):
    # 模拟预先在HBM就绪的回包。仅拼接传输分组，不解析任何route或生成目的slot。
    records,query_offsets,routes=[],[],[]
    route_base=0
    for _,record,_,qoff,route,_,_ in replies:
        records.append(record)
        query_offsets.append(qoff+route_base)
        routes.append(route)
        route_base+=route.numel()
    record=torch.cat(records)
    route=torch.cat(routes)
    # 空Tensor在部分ACLNN版本没有设备地址，范围仍由真实offsets定义为0。
    return (torch.tensor(offsets,dtype=torch.int32),
            record if record.numel() else torch.zeros((1,3),dtype=torch.int32),
            torch.cat(query_offsets),
            route if route.numel() else torch.zeros(1,dtype=torch.int32))


class ReadyScatterComparison:
    """只适配既有真实Scatter算子的输入；不复用旧260-tail fixture或其启动入口。"""
    def __init__(self,torch,a):
        self.torch=torch
        self.ready=a.scatter_backend=="ready"
        self.from_plan=a.split_input=="miss-plan"
        self.pages=max(1,(a.bs*a.misses+127)//128)
        if self.ready:
            op="scatter_io_from_staging_c8_plan_out" if self.from_plan else "npu_scatter_io_from_staging_c8"
            if not hasattr(torch.ops.custom,op):
                package="C8 OPP" if self.from_plan else "ordinary OPP (ENABLE_LOCAL_AIV=1)"
                raise RuntimeError(f"ready Scatter requires {op}; install {package} and matching extension")
            self.source=torch.empty((self.pages*128,656),dtype=torch.uint8,device=a.device)
            self.completion=torch.empty(64,dtype=torch.uint8,device=a.device)
        else:
            if not hasattr(torch.ops.custom,"a5_reference_copy_c8"):
                raise RuntimeError("Scatter comparison requires a5_reference_copy_c8; rebuild/install existing reference Copy C8 OPP and extension")
            self.source=torch.empty((self.pages,128,1,656),dtype=torch.int8,device=a.device)
            self.table=torch.arange(self.pages,dtype=torch.int32,device=a.device).repeat(a.bs,1)
            self.src=torch.empty((a.bs,1,16384),dtype=torch.int32,device=a.device)
        if not self.from_plan:
            self.dst=torch.empty((a.bs,1,16384),dtype=torch.int32,device=a.device)
            self.counts=torch.empty((a.bs,),dtype=torch.int32,device=a.device)
        self.plan=None
        self.slots=torch.empty((a.bs*4,1,2304),dtype=torch.int32,device=a.device)

    def prepare(self,installs,payload,offsets,resolved,replies=(),prepared=None):
        torch=self.torch
        b=len(offsets)-1
        source=torch.zeros((self.pages*128,656),dtype=torch.uint8)
        source[:payload.shape[0]]=payload
        self.source.copy_(source.reshape_as(self.source).view(self.source.dtype))
        if self.from_plan:
            values=flatten_reply_metadata(torch,offsets,replies)
            if self.plan is None:
                self.plan=tuple(torch.empty(t.shape,dtype=torch.int32,device=self.source.device) for t in values)
                self.prepared=prepared
            if prepared is not self.prepared or any(dst.shape!=src.shape for dst,src in zip(self.plan,values)):
                raise ValueError("C2 plan fixture changed its captured buffers or shapes")
            # rebuild也必须原地刷新，不改变ACL Graph已捕获的参数地址。
            for dst,src in zip(self.plan,values): dst.copy_(src)
            return
        dst=torch.full((b,1,16384),-1,dtype=torch.int32)
        src=None if self.ready else torch.full_like(dst,-1)
        counts=torch.tensor([offsets[r+1]-offsets[r] for r in range(b)],dtype=torch.int32)
        for r in range(b):
            first,last=offsets[r:r+2]; n=last-first
            if n:
                if src is not None: src[r,0,:n]=torch.arange(first,last,dtype=torch.int32)
                dst[r,0,:n]=torch.tensor([rec[1] for rec in installs[first:last]],dtype=torch.int32)
        if src is not None: self.src.copy_(src)
        self.dst.copy_(dst); self.counts.copy_(counts)
        self.slots.copy_(resolved.reshape_as(self.slots))

    def publish_ready(self,generation):
        if self.ready:
            # ScatterIoFromStagingC8: [expected, published, reserved...], 一个代次覆盖整个已拼装batch。
            # mock在图外按序填充；设备仍在读取任何payload前检查ready。
            ready=self.torch.tensor([generation,generation,0,0,0,0,0,0],dtype=self.torch.int64)
            self.completion.copy_(ready.view(self.torch.uint8))

    def launch(self,data,table,query,actual_q,lengths,out,maximum,total,path):
        torch=self.torch
        if self.from_plan:
            torch.ops.custom.scatter_io_from_staging_c8_plan_out(
                data,self.source,self.completion,table,*self.plan,self.prepared,
                path in ("split","split-scatter"),self.slots)
        elif self.ready:
            torch.ops.custom.npu_scatter_io_from_staging_c8(data,self.source,self.completion,table,self.dst,self.counts)
        else:
            torch.ops.custom.a5_reference_copy_c8(data.view(torch.int8).unsqueeze(2),self.source,
                table,self.table,self.src,self.dst,self.counts)
        if path=="split":
            # 同流两个真实kernel，无中间Host同步、输出copy_或临时attention输出。
            torch.ops.nanovllm_dsa.sparse_tail_attention_mtp_c8_out(query,
                data.view(torch.float8_e4m3fn).unsqueeze(2),self.slots,table,actual_q,lengths,
                576**-0.5,out,maximum,total)

    def verify_plan_inputs(self,resolved,path):
        if self.from_plan and path in ("split","split-scatter"):
            self.torch.testing.assert_close(self.slots.cpu(),resolved.reshape_as(self.slots),rtol=0,atol=0)


def build_host_fixture(torch,a,S,rows,table,owners,mapping,kv,misses,victims,token_bytes,layer,active):
    b=len(rows); C=a.source_capacity
    routing=torch.full((b,4,2304),-1,dtype=torch.int32)
    resolved=routing.clone(); installs=[]; offsets=[0]; payload=[]; plans=[]; dirty=[]
    kv_rows=kv[layer].view(-1,656)
    for request,row in enumerate(rows):
        if request>=active:
            offsets.append(len(installs)); plans.append([[],[],[],[]])
            continue
        queries=[]
        for query in range(4):
            # <=2048时q0不覆盖整个union；大union由四query的循环窗口共同覆盖。
            if len(misses)>2048:
                n=(len(misses)+1)//2
                selected=misses[(torch.arange(n)+query*len(misses)//4)%len(misses)]
            else:
                selected=(misses[:a.misses//2] if query==0 else misses if query==1 else misses[query%2::2])
            tokens=torch.cat((selected,torch.arange(1024,1024+2048-len(selected)))).sort().values
            queries.append(tokens); slots=mapping[layer,row,tokens]
            routing[request,query,:2048]=torch.where(slots>=0,slots,-tokens.int()-1)
        query_tokens=[tokens.tolist() for tokens in queries]
        needed=sorted({token for tokens in queries for token in tokens[mapping[layer,row,tokens]<0].tolist()})
        if a.perf and len(needed)!=a.misses:
            raise AssertionError(f"request={request} actual_union_misses={len(needed)} expected={a.misses}")
        if a.record_order=="interleaved": needed=needed[::2]+needed[1::2]
        # 独立 oracle：只用初始 mapping，不能在模拟安装后判断 miss。
        ordinal={t:i for i,t in enumerate(needed)}
        eligible={token:[] for token in needed}
        for query,tokens in enumerate(query_tokens):
            for token in tokens:
                if token in eligible: eligible[token].append(query)
        install_owner={token:qs[ordinal[token]%len(qs)] if a.install_owner=="striped" else qs[0]
                       for token,qs in eligible.items()}
        plans.append([[ordinal[token] | (0x80000000 if install_owner[token]==query else 0)
                       for token in tokens if token in ordinal] for query,tokens in enumerate(query_tokens)])
        if needed:
            values=token_bytes(needed,row,layer)
            dst=(torch.arange(S-len(needed),S) if a.index_slots=="contiguous" else victims[:len(needed)])
            before=owners[layer,row,dst].long()
            mapping[layer,row,before[before>=0]]=-1
            tokens=torch.tensor(needed,dtype=torch.int32)
            mapping[layer,row,tokens.long()]=dst.int()
            owners[layer,row,dst]=tokens
            installs.extend(zip(needed,dst.tolist(),before.tolist()))
            payload.append(values)
            physical=table[request,dst//128].long()*128+dst%128
            dirty.extend(physical.tolist())
            kv_rows[physical]=values
        if a.resident_reload_hits:
            # 真实Pool区间内保留hit：record(token,slot,token)，无query miss route。
            hits=sorted(set(t for tokens in query_tokens for t in tokens)-set(needed))[:a.resident_reload_hits]
            if hits:
                dst=mapping[layer,row,hits].tolist()
                installs.extend((token,slot,token) for token,slot in zip(hits,dst))
                payload.append(token_bytes(hits,row,layer))
        offsets.append(len(installs))
        for query,tokens in enumerate(queries):
            resolved[request,query,:2048]=mapping[layer,row,tokens]
            count=max(0,a.tail_tokens-3+query)
            tail=S+(torch.arange(count)+C+a.tail_start)%256
            resolved[request,query,2048:2048+count]=tail
            routing[request,query,2048:2048+count]=tail
    values=torch.cat(payload) if payload else torch.empty((0,656),dtype=torch.uint8)
    return routing,resolved,installs,offsets,values,plans,dirty


def pack_group_replies(torch,active,offsets,installs,values,plans,ready,error):
    replies=[]
    for lo in range(0,active,16):
        hi=min(active,lo+16)
        start,stop=offsets[lo],offsets[hi]
        records=torch.tensor(installs[start:stop],dtype=torch.int32).reshape(-1,3)
        routes=[]; query_offsets=[]
        for plan in plans[lo:hi]:
            bounds=[len(routes)]
            for query_plan in plan:
                routes.extend(query_plan); bounds.append(len(routes))
            query_offsets.append(bounds)
        replies.append((torch.tensor([x-start for x in offsets[lo:hi+1]],dtype=torch.int32),
                        records,values[start:stop],torch.tensor(query_offsets,dtype=torch.int32),
                        torch.tensor(routes,dtype=torch.int64).int(),ready,error))
    return replies


def sparse_kv_reset(torch,baseline,dirty,device):
    if not dirty: return None
    if len(set(dirty))!=len(dirty): raise AssertionError("duplicate KV reset slots")
    rows=torch.tensor(dirty,dtype=torch.int64)
    values=baseline.view(-1,656).index_select(0,rows).view(torch.int32)
    indices=rows[:,None].expand_as(values).contiguous()
    return indices.to(device),values.to(device)


def restore_kv(torch,kv,reset):
    if reset is not None:
        # 用 INT32 view 按原字节恢复656B，只写已知的安装目的slot；不换捕获地址。
        kv.view(-1,656).view(torch.int32).scatter_(0,*reset)


def run(a):
    if str(ROOT/"torch_extension") not in sys.path:
        sys.path.insert(0,str(ROOT/"torch_extension"))
    import torch
    import torch_npu  # noqa: F401
    import kvcache_scatter_copy_custom_ops as extension
    from _utils import require_a5
    torch.npu.set_device(a.device); torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(a.seed)
    torch.npu.manual_seed_all(a.seed)
    require_a5(torch.device(a.device),False)
    native=extension.custom_ops_lib; ops=torch.ops.nanovllm_dsa
    comparison=ReadyScatterComparison(torch,a) if a.benchmark_path!="remote" else None
    reuse=a.reuse_perf_inputs
    verify=not a.skip_verify
    launches=a.graph_launches
    needs_mock=comparison is None or not reuse
    needs_replies=needs_mock or (comparison is not None and comparison.from_plan)
    if a.resident_input and not hasattr(native,"copy_sfa_resident_input_version"):
        raise RuntimeError("resident input requires matching C8 OPP and rebuilt Torch extension")
    b,S,C=a.bs,8192,a.source_capacity
    groups=(b+15)//16; runtime_groups=(a.runtime_bs+15)//16
    period=((a.layers*runtime_groups+7)//8)*8; pages=(S+256+127)//128
    rows_cpu=torch.cat((torch.arange(a.runtime_bs-1,-1,-1,dtype=torch.int32),
                        torch.arange(a.runtime_bs,b,dtype=torch.int32)))
    table_cpu=torch.randperm(b*pages,generator=torch.Generator().manual_seed(a.seed+1)).reshape(b,pages).int()
    owners=torch.arange(1024,1024+S,dtype=torch.int32).repeat(a.layers,b,1)
    if a.index_slots=="free": owners[:,:,4096::3]=-1
    mapping=torch.full((a.layers,b,C),-1,dtype=torch.int32)
    mapping[:,:,1024:1024+S]=torch.where(owners>=0,torch.arange(S,dtype=torch.int32),-1)
    # 不触及本轮 hit；随机 slot 覆盖非连续写回、不同 cache line 和空 slot。
    victim_slots=torch.randperm(S-2048,generator=torch.Generator().manual_seed(a.seed+2))+2048
    if a.index_slots=="strided":
        victim_slots=torch.cat((torch.arange(2048,S,2),torch.arange(2049,S,2)))
    if a.index_slots=="boundary":
        edges=sorted({s for cut in (S//4,S//2,3*S//4) for s in range(cut-17,cut+18) if 2048<=s<S})
        edge_set=set(edges)
        victim_slots=torch.tensor(edges+[s for s in victim_slots.tolist() if s not in edge_set])
    miss_tokens=torch.cat((torch.arange(1024,dtype=torch.int64),torch.arange(1024+S,C)))[:a.misses]
    if a.miss_pattern in ("random","boundary") and a.misses:
        candidates=torch.cat((torch.arange(1,1024),torch.arange(1024+S,C)))
        order=torch.randperm(len(candidates),generator=torch.Generator().manual_seed(a.seed+3))
        if a.miss_pattern=="boundary":
            cuts={16,C//4,C//2,3*C//4,*range(1024,C,1024),C-1}
            edges=sorted({t for cut in cuts for t in range(cut-17,cut+18)
                          if 0<t<C and not 1024<=t<1024+S})
            edge_set=set(edges)
            candidates=torch.tensor(edges+[t for t in candidates[order].tolist() if t not in edge_set])
            order=torch.arange(len(candidates))
        miss_tokens=torch.cat((torch.zeros(1,dtype=torch.int64),candidates[order[:a.misses-1]]))

    def token_bytes(tokens,row,layer):
        salt=torch.as_tensor(tokens).long().reshape(-1,1)*13+41+17*row+31*layer
        ckv=(0x20+((salt+torch.arange(512))&31)).byte()
        rope=(0x3e00+((salt+torch.arange(64))&127)).short().view(torch.uint8)
        scale=torch.ones((len(salt),4),dtype=torch.float32).view(torch.uint8)
        return torch.cat((ckv,rope,scale),1)

    kv_cpu=torch.zeros((a.layers,b*pages,128,656),dtype=torch.uint8)
    for layer in range(a.layers):
        for request,row in enumerate(rows_cpu.tolist()):
            tail_tokens=torch.arange(C+a.tail_start,C+a.tail_start+256)
            s=torch.cat((torch.arange(S),S+tail_tokens%256))
            physical=table_cpu[request,s//128].long()*128+s%128
            tokens=torch.cat((owners[layer,row].long(),tail_tokens))
            kv_cpu[layer].reshape(-1,656)[physical]=token_bytes(tokens,row,layer)
    kv=kv_cpu.to(a.device)
    mirror_guard=0x13579
    mirror=torch.full((a.layers,b+int(a.padded_mirror),C+(16 if a.padded_mirror else 0)),
                      mirror_guard,dtype=torch.int32,device=a.device)
    mirror[:,:b,:C].copy_(mapping)
    initial=(owners.clone(),mapping.clone(),kv_cpu.clone()) if a.perf else None
    table=table_cpu.to(a.device); rows=rows_cpu.to(a.device)
    aq=torch.arange(4,b*4+1,4,dtype=torch.int32,device=a.device)
    lengths=torch.full((b,),S+256,dtype=torch.int32,device=a.device)
    q=torch.randn((b*4,a.heads,576),dtype=torch.bfloat16,device=a.device)*0.05
    prepared=torch.empty((b*4,1,2304),dtype=torch.int32,device=a.device)
    gens=torch.empty(groups,dtype=torch.int64,device=a.device)
    ticket=torch.empty((groups,2),dtype=torch.int64,device=a.device)
    tickets=torch.empty((launches,groups,2),dtype=torch.int64,device=a.device) if launches>1 else None
    if tickets is not None: ticket=tickets[0]
    out=torch.empty((b*4,a.heads,512),dtype=torch.bfloat16,device=a.device)
    mx=torch.empty(1,dtype=torch.float32,device=a.device); sm=torch.empty_like(mx)
    if a.event_perf:
        reference_out=torch.empty_like(out)
        reference_max=torch.empty_like(mx); reference_sum=torch.empty_like(sm)
        if a.execution=="aclgraph":
            static_reference_slots=torch.empty_like(prepared)
    status=torch.empty((b,4),dtype=torch.int64,device=a.device)
    outputs=[(out,mx,sm,status)]
    if launches>1:
        for _ in range(1,launches):
            outputs.append(tuple(torch.empty_like(t) for t in outputs[0]))
        reference_outputs=[(reference_out,reference_max,reference_sum)]+[
            tuple(torch.empty_like(t) for t in (reference_out,reference_max,reference_sum))
            for _ in range(1,launches)]
    elif a.event_perf:
        reference_outputs=[(reference_out,reference_max,reference_sum)]
    aicpu=a.mirror_backend=="aicpu"
    index_status=torch.empty((b,8),dtype=torch.int64,device=a.device) if aicpu else None
    profiling=a.profile or (bool(a.delay_us) and not a.perf)
    from copy_sfa_profile import ProfileSummary,SIMD_MARKER
    profile_summary=ProfileSummary(a.warmup)
    if needs_mock:
        native.copy_sfa_mock_create(owners[:,:a.runtime_bs].contiguous(),C,a.device,profiling,a.resident_input)
    copy_updates=not a.no_update_mirror and not aicpu
    if aicpu:
        if not hasattr(native,"remote_du_mirror_aicpu_available") or not native.remote_du_mirror_aicpu_available():
            native.copy_sfa_mock_close()
            raise RuntimeError("rebuild extension with ENABLE_MIRROR_AICPU=1; ENABLE_AICPU_KERNEL may remain 0")
        native.remote_du_mirror_aicpu_load() # 图捕获前加载，不把库加载塞入capture/forward。
    index_stream=torch.npu.Stream() if a.aicpu_overlap else None
    input_ready=torch.npu.Event() if a.aicpu_overlap else None
    index_done=torch.npu.Event() if a.aicpu_overlap else None
    chain_times=[]; native_times=[]; event_times=[]; event_native_times=[]
    def execute(query,data,routing,bt,actual_q,request_rows,g,t,state,result,maxima,sums,diag,index_diag):
        if a.aicpu_overlap:
            input_ready.record()
            with torch.npu.stream(index_stream):
                index_stream.wait_event(input_ready)
                # 独立状态，不与CopySFA并发写diag/ticket；这里只在真实算子单测中汇合验收。
                ops.remote_du_mirror_aicpu_out(request_rows,g,t,state,index_diag,None,a.profile,a.aicpu_timeout_ms)
                index_done.record()
        for _ in range(2 if a.check_index_reuse else 1):
            # 重复真实kernel无中间Host同步；同records幂等不能代替不同generation回归。
            ops.copy_sfa_mtp_c8_out(query,data.view(torch.float8_e4m3fn).unsqueeze(2),routing,
                bt,actual_q,request_rows,g,t,state,576**-0.5,result,maxima,sums,diag,copy_updates,a.resident_input)
            if aicpu and not a.aicpu_overlap:
                ops.remote_du_mirror_aicpu_out(request_rows,g,t,state,index_diag,diag,a.profile,a.aicpu_timeout_ms)
        if a.aicpu_overlap:
            torch.npu.current_stream().wait_event(index_done)
        return ()
    compiled=execute
    graphs={}
    reference_graphs={}
    compile_count=0
    if a.execution=="graphex":
        from torch._dynamo.backends.registry import lookup_backend
        backend=lookup_backend("npugraph_ex")
        def checked(gm,inputs):
            nonlocal compile_count
            compile_count+=1
            names=[str(n.target) for n in gm.graph.nodes if n.op=="placeholder"]
            if any(any(s in n.lower() for s in ("reply","completion","context","profile","owners")) for n in names):
                raise AssertionError(f"external buffer in FX: {names}")
            print("COPY_SFA_FX "+gm.code,flush=True)
            return backend(gm,inputs)
        compiled=torch.compile(execute,backend=checked,fullgraph=True,dynamic=False)
    publisher=torch.npu.Stream()
    fixed_fixture=None
    row_ids=rows_cpu.tolist()
    try:
        for step in range(a.warmup+a.iterations):
            active=a.active_batches[step%len(a.active_batches)] if a.active_batches else b
            if not reuse:
                current_rows=rows_cpu.clone(); current_rows[active:]=-1
                rows.copy_(current_rows)
            if initial is not None and not reuse:
                # 性能模式每轮恢复指定的每请求union miss；恢复/H2D 不在被测 kernel 内。
                owners.copy_(initial[0]); mapping.copy_(initial[1]); kv_cpu.copy_(initial[2])
                mirror[:,:b,:C].copy_(mapping); kv.copy_(kv_cpu)
            for layer in range(a.layers):
                before_mirror=initial[1][layer] if reuse else (mapping[layer].clone() if (
                    a.no_update_mirror or a.resident_payload_check or a.execution=="aclgraph") else None)
                before_kv=kv_cpu[layer].clone() if (
                    not reuse and a.execution=="aclgraph" and layer not in graphs and not a.resident_input) else None
                generation=[step*period+layer*runtime_groups+g+1 for g in range(groups)]
                ticket_input=torch.tensor([[g,0] for g in generation])
                if tickets is not None: ticket_input=ticket_input.unsqueeze(0).repeat(launches,1,1)
                ticket_target=tickets if tickets is not None else ticket
                gens.copy_(torch.tensor(generation)); ticket_target.copy_(ticket_input)
                if fixed_fixture is None:
                    routing,resolved,installs,offsets,payload,plans,dirty=build_host_fixture(
                        torch,a,S,row_ids,table_cpu,owners,mapping,kv_cpu,miss_tokens,victim_slots,token_bytes,layer,active)
                    prepared.copy_(routing.reshape(b*4,1,2304))
                    replies=(pack_group_replies(torch,active,offsets,installs,payload,plans,
                                                not bool(a.delay_us),a.pool_error) if needs_replies else [])
                    if reuse and comparison is not None:
                        comparison.prepare(installs,payload,offsets,resolved,replies,prepared)
                    if reuse:
                        baseline=kv_cpu[layer] if a.resident_input else initial[2][layer]
                        reset=sparse_kv_reset(torch,baseline,dirty,a.device)
                        if a.event_perf and a.execution=="aclgraph":
                            static_reference_slots.copy_(resolved.reshape(b*4,1,2304))
                        else:
                            fixed_reference_slots=resolved.reshape(b*4,1,2304).to(a.device)
                        fixed_mirror=before_mirror.to(a.device) if copy_updates else None
                        fixed_fixture=(routing,resolved,installs,offsets,replies)
                        print(f"COPY_SFA_INPUTS_REUSED path={a.benchmark_path} kv_reset_rows={len(dirty)} "
                              f"kv_reset_bytes={len(dirty)*656} mock={int(needs_mock)}",flush=True)
                else:
                    routing,resolved,installs,offsets,replies=fixed_fixture
                if reuse:
                    restore_kv(torch,kv[layer],reset)
                    if fixed_mirror is not None and step:
                        mirror[layer,:b,:C].copy_(fixed_mirror)
                elif a.resident_input:
                    # 模拟未来Pool直写后的KV；mirror仍是旧状态，prepared仍含负数miss。
                    # 预装在capture/被测算子之前，不计入设备task时长。
                    kv[layer].copy_(kv_cpu[layer])
                elif initial is not None:
                    # rebuild保留旧计时前的完整KV准备行为，便于和历史数据对照。
                    kv[layer].copy_(initial[2][layer])
                if comparison is not None:
                    if not reuse: comparison.prepare(installs,payload,offsets,resolved,replies,prepared)
                    comparison.publish_ready(generation[0])
                seeded=[]
                if needs_mock:
                    for gen,reply in zip(generation,replies):
                        fixture=(gen,*reply)  # 每轮发布新generation；仅复用静态reply内容。
                        native.copy_sfa_mock_seed(*fixture)
                        seeded.append(fixture)
                torch.npu.synchronize()
                call=(q,kv[layer],prepared,table,aq,rows,gens,ticket,mirror[layer],out,mx,sm,status,index_status)
                if a.execution=="aclgraph" and layer not in graphs:
                    def launch_for_capture():
                        for index,(result,maxima,sums,diag) in enumerate(outputs):
                            if comparison is not None:
                                comparison.launch(kv[layer],table,q,aq,lengths,result,maxima,sums,a.benchmark_path)
                            else:
                                call_ticket=tickets[index] if tickets is not None else ticket
                                execute(q,kv[layer],prepared,table,aq,rows,gens,call_ticket,mirror[layer],
                                        result,maxima,sums,diag,index_status)
                    if a.event_perf:
                        # 首次ACLNN初始化在图外做；下面恢复本轮输入后再正式replay。
                        launch_for_capture()
                        torch.npu.synchronize()
                    graphs[layer]=torch.npu.NPUGraph()
                    with torch.npu.graph(graphs[layer]): launch_for_capture()
                    print(f"COPY_SFA_CAPTURE layer={layer} capacity={b} path={a.benchmark_path} launches={launches}",flush=True)
                    if reuse:
                        if fixed_mirror is not None: mirror[layer,:b,:C].copy_(fixed_mirror)
                        restore_kv(torch,kv[layer],reset)
                    else:
                        mirror[layer,:b,:C].copy_(before_mirror)
                        if before_kv is not None: kv[layer].copy_(before_kv)
                    if a.event_perf:
                        ticket_target.copy_(ticket_input)
                        torch.npu.synchronize()
                if a.event_perf:
                    event_start=torch.npu.Event(enable_timing=True); event_end=torch.npu.Event(enable_timing=True)
                    event_start.record()
                if aicpu and a.perf:
                    chain_start=torch.npu.Event(enable_timing=True); chain_end=torch.npu.Event(enable_timing=True)
                    chain_start.record()
                if a.execution=="aclgraph":
                    graphs[layer].replay()
                elif comparison is not None:
                    comparison.launch(kv[layer],table,q,aq,lengths,out,mx,sm,a.benchmark_path)
                else:
                    compiled(*call)
                if aicpu and a.perf: chain_end.record()
                if a.event_perf: event_end.record()
                if a.delay_us:
                    # 不启动额外 AIV：CopySFA 可能已占满所有计算核，AIV publisher 会形成资源等待环。
                    time.sleep(a.delay_us/1e6)
                    with torch.npu.stream(publisher):
                        for gen in generation: native.copy_sfa_mock_publish(gen)
                actual=status.cpu() if comparison is None and verify else None
                index_actual=index_status.cpu() if aicpu else None
                if a.pool_error:
                    if not torch.all(actual[:,1]==a.pool_error): raise AssertionError(actual)
                    if aicpu and not torch.all(index_actual[:active,1]==a.pool_error): raise AssertionError(index_actual)
                    print("COPY_SFA_ERROR_DRAIN_OK",flush=True)
                    continue
                if comparison is None and verify:
                    torch.testing.assert_close(actual[:active,0],torch.tensor(
                        [generation[i//16] for i in range(active)],dtype=torch.int64),rtol=0,atol=0)
                    if torch.any(actual[active:]): raise AssertionError(f"nonzero PAD status: {actual.tolist()}")
                    if torch.any(out[active*4:]): raise AssertionError("PAD attention output must be zero")
                    if torch.any(actual[:,1]): raise AssertionError(f"CopySFA status: {actual.tolist()}")
                if aicpu:
                    if torch.any(index_actual[:,1]) or torch.any(index_actual[active:]):
                        raise AssertionError(f"AICPU mirror status: {index_actual.tolist()}")
                    torch.testing.assert_close(index_actual[:active,0],actual[:active,0],rtol=0,atol=0)
                    torch.testing.assert_close(index_actual[:active,2:4],actual[:active,2:4],rtol=0,atol=0)
                    if a.profile and active:
                        phases={name:dict(mean_us=float(index_actual[:active,i].double().mean())/1000,
                                         max_us=float(index_actual[:active,i].max())/1000)
                                for i,name in enumerate(("wait","update","cache","row_total"),4)}
                        print("COPY_SFA_AICPU_PROFILE_JSON "+json.dumps(dict(step=step,layer=layer,
                            overlap=a.aicpu_overlap,phases=phases,raw=index_actual.tolist())),flush=True)
                if verify:
                    if comparison is not None:
                        comparison.verify_plan_inputs(resolved,a.benchmark_path)
                    if comparison is None:
                        torch.testing.assert_close(actual[:,2],torch.tensor([offsets[i+1]-offsets[i] for i in range(b)]),
                                                   rtol=0,atol=0)
                    torch.testing.assert_close(kv[layer].cpu(),kv_cpu[layer],rtol=0,atol=0)
                    mirror_actual=mirror[layer].cpu()
                    torch.testing.assert_close(mirror_actual[:b,:C],
                        before_mirror if a.no_update_mirror else mapping[layer],rtol=0,atol=0)
                    if a.padded_mirror:
                        if not torch.all(mirror_actual[:b,C:]==mirror_guard) or not torch.all(mirror_actual[b:]==mirror_guard):
                            raise AssertionError("CopySFA modified mirror metadata/padding/dummy row")
                if verify and a.no_update_mirror and not reuse:
                    # 仅fixture为下一轮重置；不得把此H2D当成生产LIDU的替代实现。
                    mirror[layer,:b,:C].copy_(mapping[layer])
                if verify:
                    torch.testing.assert_close(prepared.cpu().reshape(b,4,2304),routing,rtol=0,atol=0)
                if a.resident_payload_check:
                    expected_out=out.cpu(); expected_status=actual.clone()
                    mirror[layer,:b,:C].copy_(before_mirror)
                    for fixture in seeded:
                        changed=list(fixture); changed[3]=fixture[3].clone()
                        changed[3][:,:512].zero_() # 有效FP8零值；resident模式不应读取payload。
                        native.copy_sfa_mock_seed(*changed)
                    execute(*call)
                    torch.testing.assert_close(out.cpu(),expected_out,rtol=0,atol=0)
                    torch.testing.assert_close(status.cpu(),expected_status,rtol=0,atol=0)
                    torch.testing.assert_close(kv[layer].cpu(),kv_cpu[layer],rtol=0,atol=0)
                    torch.testing.assert_close(mirror[layer].cpu()[:b,:C],mapping[layer],rtol=0,atol=0)
                    print("COPY_SFA_RESIDENT_PAYLOAD_INDEPENDENT_OK",flush=True)
                if active:
                    reference_cpu_slots=resolved[:active].reshape(active*4,1,2304)
                    graph_reference=a.event_perf and a.execution=="aclgraph"
                    if graph_reference:
                        # 与被测图共用已校验的KV；slot值原地更新，捕获地址不变。
                        if not reuse: static_reference_slots.copy_(reference_cpu_slots)
                        def launch_reference_graph():
                            for result,maxima,sums in reference_outputs:
                                ops.sparse_tail_attention_mtp_c8_out(q,kv[layer].view(torch.float8_e4m3fn).unsqueeze(2),
                                    static_reference_slots,table,aq,lengths,576**-0.5,result,maxima,sums)
                        if verify or not reuse or layer not in reference_graphs: torch.npu.synchronize()
                        if layer not in reference_graphs:
                            launch_reference_graph()
                            torch.npu.synchronize()
                            reference_graphs[layer]=torch.npu.NPUGraph()
                            with torch.npu.graph(reference_graphs[layer]):
                                launch_reference_graph()
                            torch.npu.synchronize()
                            print(f"COPY_SFA_NATIVE_CAPTURE layer={layer} capacity={b}",flush=True)
                    else:
                        reference_slots=fixed_reference_slots if reuse else reference_cpu_slots.to(a.device)
                    if (aicpu and a.perf) or a.event_perf:
                        native_start=torch.npu.Event(enable_timing=True); native_end=torch.npu.Event(enable_timing=True)
                        native_start.record()
                    if a.event_perf:
                        if graph_reference:
                            reference_graphs[layer].replay()
                        else:
                            ops.sparse_tail_attention_mtp_c8_out(q,kv[layer].view(torch.float8_e4m3fn).unsqueeze(2),
                                reference_slots,table,aq,lengths,576**-0.5,reference_out,reference_max,reference_sum)
                        reference=reference_out
                    else:
                        reference=ops.sparse_tail_attention_mtp_c8(q[:active*4],kv[layer].view(torch.float8_e4m3fn).unsqueeze(2),
                            reference_slots,table[:active],aq[:active],lengths[:active],576**-0.5)
                    if (aicpu and a.perf) or a.event_perf: native_end.record()
                    if verify and a.benchmark_path in ("remote","split"):
                        torch.testing.assert_close(out[:active*4],reference,atol=0.08,rtol=0.03)
                    if aicpu and a.perf and step>=a.warmup:
                        native_end.synchronize()
                        chain_times.append(chain_start.elapsed_time(chain_end)*1000)
                        native_times.append(native_start.elapsed_time(native_end)*1000)
                    if a.event_perf and (step>=a.warmup or not verify):
                        # 跳过数值校验的warmup也要等参考结束，之后才能复用KV和代次。
                        native_end.synchronize()
                        if step>=a.warmup:
                            event_times.append(event_start.elapsed_time(event_end)*1000/launches)
                            event_native_times.append(native_start.elapsed_time(native_end)*1000/launches)
                if profiling and active:
                    raw=native.copy_sfa_profile()[layer,:active].tolist()
                    if a.resident_input and any(v[12] for qs in raw for pair in qs for v in pair):
                        raise AssertionError("resident mode unexpectedly reported KV installation")
                    # 真实设备检查两种后端；SIMD必须覆盖所有query/AIV，不能残留AIC握手。
                    for request,queries in enumerate(raw):
                        endings=[q for q,blocks in enumerate(queries) if blocks[0][24]]
                        if not copy_updates:
                            if any(block[6] or any(block[16:32]) for blocks in queries for block in blocks):
                                raise AssertionError(f"disabled mirror work/handshake: request={request}")
                            continue
                        if queries[0][0][25]==SIMD_MARKER:
                            blocks=[v for pair in queries for v in pair]
                            if any(v[25]!=SIMD_MARKER or any(v[16:25]) for v in blocks):
                                raise AssertionError(f"SIMD mirror marker/AIC work: request={request}")
                            count=offsets[request+1]-offsets[request]
                            expected=C*4 if count else 0
                            if sum(v[28] for v in blocks)!=expected or sum(v[29] for v in blocks)!=expected:
                                raise AssertionError(f"SIMD mirror window coverage: request={request}, count={count}")
                            if sum(v[26] for v in blocks)!=((C+1023)//1024 if count else 0):
                                raise AssertionError(f"SIMD mirror window count: request={request}")
                            continue
                        if len(endings)!=1:
                            raise AssertionError(f"AIC index result marker: request={request}, endings={endings}")
                        qend=endings[0]; record=queries[qend][0]
                        if record[24]!=qend+1 or queries[qend][1][24]!=qend+1 or record[21]!=offsets[request+1]-offsets[request]:
                            raise AssertionError(f"AIC index window/count: request={request}, qend={qend}, record={record}")
                    sample=dict(profile_version=4,step=step,layer=layer,generations=generation,
                        update_mirror=copy_updates,resident_input=a.resident_input,raw=raw)
                    profile_summary.add(sample)
                    if a.profile_raw:
                        print("COPY_SFA_PROFILE_JSON "+json.dumps(sample),flush=True)
                if a.perf and len(installs)!=b*a.misses:
                    raise AssertionError("performance sample miss count changed")
                reloads=sum(t==v for t,_,v in installs)
                tag="COPY_SFA_CASE_OK" if verify else "COPY_SFA_CASE_MEASURED"
                print(f"{tag} source=ready path={a.benchmark_path} kv_source={'resident' if a.resident_input else 'staging'} scatter={int(not a.resident_input)} resident_slots={S} step={step} warmup={int(step<a.warmup)} layer={layer} bs={b} active={active} heads={a.heads} tail_tokens={a.tail_tokens} union_misses={len(installs)-reloads} io_tokens={len(installs)} reloaded_hits={reloads} group_requests={[min(16,active-g*16) for g in range((active+15)//16)]} index_slots={a.index_slots} install_owner={a.install_owner} miss_pattern={a.miss_pattern} source_capacity={C} mirror_backend={a.mirror_backend} aicpu_overlap={int(a.aicpu_overlap)}",flush=True)
        if a.active_batches and a.execution=="graphex" and compile_count!=1:
            raise AssertionError(f"dynamic active B unexpectedly recompiled: {compile_count}")
        if profiling and not a.pool_error: profile_summary.print()
        if chain_times:
            print("COPY_SFA_AICPU_CHAIN_PERF_JSON "+json.dumps(dict(samples=len(chain_times),
                chain_mean_us=statistics.fmean(chain_times),chain_p50_us=statistics.median(chain_times),
                native_mean_us=statistics.fmean(native_times),native_p50_us=statistics.median(native_times),
                paired_overhead_p50_us=statistics.median([c-n for c,n in zip(chain_times,native_times)]),
                aicpu_overlap=a.aicpu_overlap,scope="device_events_including_launch_gaps_and_index_join")),flush=True)
        if a.event_perf:
            if len(event_times)!=a.iterations: raise AssertionError("incomplete Event performance samples")
            result=dict(path=a.benchmark_path,source="ready",timing="npu_event",execution=a.execution,
                scope=("batched_graph_per_launch" if launches>1 else
                       "complete_graph_replay" if a.execution=="aclgraph" else "complete_call_or_chain"),
                graph_captures=len(graphs),native_graph_captures=len(reference_graphs),
                graph_launches=launches,
                scatter_backend=a.scatter_backend,
                split_input=a.split_input,
                split_plan_impl="aiv" if a.split_input=="miss-plan" else "none",
                input_prep="reuse" if reuse else "rebuild",
                fixture="mtp_c8_ring256_v1",verified=verify,bs=b,heads=a.heads,seed=a.seed,
                source_capacity=C,resident_slots=S,tail_tokens=a.tail_tokens,tail_start=a.tail_start,
                miss_pattern=a.miss_pattern,index_slots=a.index_slots,install_owner=a.install_owner,record_order=a.record_order,
                union_misses_per_request=a.misses,payload_bytes=b*a.misses*656,
                update_mirror=int(copy_updates),resident_input=int(a.resident_input),
                warmup=a.warmup,iterations=a.iterations,valid_samples=len(event_times),
                mean_us=statistics.fmean(event_times),p50_us=statistics.median(event_times),
                native_mean_us=statistics.fmean(event_native_times),native_p50_us=statistics.median(event_native_times),
                samples_us=event_times,native_samples_us=event_native_times)
            print("COPY_SFA_EVENT_PERF_JSON "+json.dumps(result),flush=True)
        tag="COPY_SFA_MTP_C8_OK" if verify else "COPY_SFA_MTP_C8_MEASURED"
        print(f"{tag} update_mirror={int(not a.no_update_mirror)} resident_input={int(a.resident_input)} "
              f"verified={int(verify)}",flush=True)
    finally:
        del compiled
        if a.execution=="aclgraph": torch.npu.synchronize()
        graphs.clear()
        reference_graphs.clear()
        if needs_mock: native.copy_sfa_mock_close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="npu:0")
    p.add_argument("--seed",type=int,default=41,help="固定fixture种子；保存到实验清单")
    p.add_argument("--bs",type=int,choices=range(1,33),default=1)
    p.add_argument("--runtime-bs",type=int,default=None,
        help="mock连接初始容量，默认等于bs；可小于图容量，须配合active-batches")
    p.add_argument("--heads",type=int,choices=(32,64),default=32)
    p.add_argument("--tail-tokens",type=int,choices=range(257),default=256,
        help="最后一路query的有效tail数；前3路递减，整个tail槽位容量固定256")
    p.add_argument("--tail-start",type=int,default=127,help="框架环形tail起点；默认覆盖256槽位回绕")
    p.add_argument("--misses",type=int,default=100,
        help="每请求四路query union去重后实际拷贝的token数；--perf下每轮恢复该负载")
    p.add_argument("--miss-pattern",choices=("contiguous","random","boundary"),default="contiguous",
        help="逻辑 miss token 分布；boundary覆盖64B行、4KiB窗口及末端边界；均保留token0")
    p.add_argument("--source-capacity",type=int,default=16384,
        help="mock mirror 的 token 容量，不改变 SFA 的 HBM slot budget")
    p.add_argument("--index-slots",choices=("contiguous","strided","random","free","boundary"),default="contiguous",
        help="安装目的布局；strided跨slot，free含初始空slot，boundary覆盖分工边界；校验真实算子的mirror/KV")
    p.add_argument("--install-owner",choices=("first","striped"),default="first",
        help="first沿用Pool首引用者；striped在合法引用query间交错唯一安装位，覆盖raw中夹杂非安装行")
    p.add_argument("--record-order",choices=("sorted","interleaved"),default="sorted",
        help="interleaved让同一mirror行跨record批次重复访问，并覆盖逆序ordinal")
    p.add_argument("--layers",type=int,default=1)
    p.add_argument("--iterations",type=int,default=3)
    p.add_argument("--warmup",type=int,default=0)
    p.add_argument("--perf",action="store_true",help="每轮恢复固定 miss 负载；msprof 比较 CopySFA 与原生 SFA")
    p.add_argument("--reuse-perf-inputs",action="store_true",
        help="单层固定perf复用路由/回包，在计时外仅恢复受影响KV行；仍逐轮换代次并完整校验")
    p.add_argument("--event-perf",action="store_true",help="ready/eager或ACL Graph完整调用Event计时；需perf、单层，默认校验")
    p.add_argument("--skip-verify",action="store_true",help="跳过逐轮D2H及数值校验，仅用于无mirror的Event性能诊断")
    p.add_argument("--graph-launches",type=int,default=1,help="一张ACL Graph内连续执行同一测试链的次数；大于1仅用于跳过校验的诊断")
    p.add_argument("--benchmark-path",choices=("remote","copy","split","split-scatter"),default="remote",
        help="remote用生产CopySFA；copy为旧独立拷贝；split-scatter仅测Split中的Scatter，保留slots生成")
    p.add_argument("--scatter-backend",choices=("reference","ready"),default="reference",
        help="仅影响拆分/Scatter路径：ready检查当轮generation；reference是不检查ready的诊断对照")
    p.add_argument("--split-input",choices=("prepacked","miss-plan"),default="prepacked",
        help="miss-plan由Scatter设备核直接消费ready回包；split和split-scatter同时生成原生SFA slots")
    p.add_argument("--resident-input",action="store_true",
        help="仅mock：预装resident，按miss slot routes取数，不Scatter；保留内置mirror更新")
    p.add_argument("--resident-payload-check",action="store_true",
        help="resident/eager功能检查：更改未使用staging payload后重复算子，attention须逐bit相同；不计时")
    p.add_argument("--resident-reload-hits",type=int,default=0,
        help="resident功能回归：每请求最多追加此数量的原位hit重传records，校验mirror no-op")
    p.add_argument("--with-msprof",action="store_true")
    p.add_argument("--profile-dir",type=Path,default=Path("copy_sfa_msprof"))
    p.add_argument("--delay-us",type=int,default=0)
    p.add_argument("--pool-error",type=int,default=0)
    p.add_argument("--check-index-reuse",action="store_true",
        help="同流连续执行两次真实CopySFA，校验索引幂等和独立kernel退出发布；不用于性能统计")
    p.add_argument("--execution",choices=("eager","graphex","aclgraph"),default="eager")
    p.add_argument("--active-batches",default="",
        help="功能回归：固定--bs容量，逐轮循环有效前缀，如32,17,16,3,0,7；PAD不发布completion")
    p.add_argument("--no-update-mirror",action="store_true",
        help="关闭本算子的mirror写入/握手，仍严格验证KV安装、attention和mirror未变化")
    p.add_argument("--mirror-backend",choices=("copy","aicpu"),default="copy",
        help="copy使用C8编译选定的SIMD/AIC后端；aicpu关闭内置更新并调用独立AICPU kernel")
    p.add_argument("--aicpu-overlap",action="store_true",
        help="仅eager：独立流mirror与CopySFA重叠，事件汇合后验收；不修改整网APPLIED")
    p.add_argument("--aicpu-timeout-ms",type=int,default=5000)
    p.add_argument("--padded-mirror",action="store_true",
        help="传入[C+16]完整行与额外dummy row，验证真实算子使用行步长且不覆盖metadata/padding")
    p.add_argument("--profile",action="store_true")
    p.add_argument("--profile-raw",action="store_true",help="启用 --profile，额外保留逐调用原始 JSON；默认只打印末尾汇总")
    a=p.parse_args(argv)
    if not 0<=a.resident_reload_hits<=2048 or (a.resident_reload_hits and
            (not a.resident_input or a.perf or a.with_msprof)):
        p.error("resident-reload-hits须在0..2048，且只能用于resident功能检查，不用于性能统计")
    if a.resident_input and (a.no_update_mirror or a.mirror_backend!="copy"):
        p.error("resident免Scatter对照保留内置mirror，请勿与no-update-mirror/AICPU组合")
    if a.resident_payload_check and (not a.resident_input or a.execution!="eager" or
            a.perf or a.with_msprof or a.profile or a.profile_raw or a.pool_error or a.delay_us or a.check_index_reuse):
        p.error("resident-payload-check仅用于resident/eager，无perf/profile/error/delay/reuse的功能验证")
    if a.runtime_bs is None: a.runtime_bs=a.bs
    if not 1<=a.runtime_bs<=a.bs: p.error("runtime-bs须在1..bs之间")
    try: a.active_batches=[int(s) for s in a.active_batches.split(",")] if a.active_batches else []
    except ValueError: p.error("active-batches须为逗号分隔整数")
    if any(not 0<=n<=a.runtime_bs for n in a.active_batches): p.error("active-batches须在0..runtime-bs之间")
    if a.runtime_bs<a.bs and not a.active_batches: p.error("runtime-bs小于bs时须显式提供active-batches")
    if a.event_perf and (not a.perf or a.execution not in ("eager","aclgraph") or a.layers!=1 or a.runtime_bs!=a.bs or
            a.active_batches or a.profile or a.profile_raw or a.delay_us or a.pool_error or
            a.check_index_reuse or a.with_msprof or a.mirror_backend!="copy" or a.aicpu_overlap or a.resident_payload_check):
        p.error("event-perf仅限perf/eager或aclgraph/单层固定BS、内置mirror，无profile/error/delay/reuse/with-msprof")
    if a.benchmark_path!="remote" and (not a.event_perf or not a.no_update_mirror or a.resident_input or a.resident_reload_hits):
        p.error("Scatter/拆分路径需event-perf和no-update-mirror；不支持resident/reloaded-hit对照")
    if a.benchmark_path=="split-scatter" and a.execution!="aclgraph":
        p.error("split-scatter仅用于aclgraph独立图对照")
    if a.split_input=="miss-plan" and (not a.event_perf or not a.no_update_mirror or a.scatter_backend!="ready"):
        p.error("split-input=miss-plan仅用于ready、no-update-mirror的Event对照")
    if a.reuse_perf_inputs and (not a.perf or a.layers!=1 or a.runtime_bs!=a.bs or a.active_batches or
            a.execution not in ("eager","aclgraph") or a.profile or a.profile_raw or a.delay_us or
            a.pool_error or a.check_index_reuse or a.mirror_backend!="copy"):
        p.error("reuse-perf-inputs仅限单层固定BS的eager/aclgraph perf，不支持AICPU和诊断模式")
    if a.skip_verify and (not a.event_perf or not a.no_update_mirror):
        p.error("skip-verify仅支持event-perf且关闭mirror的性能诊断")
    if not 1<=a.graph_launches<=32 or (a.graph_launches>1 and
            (a.execution!="aclgraph" or not a.skip_verify)):
        p.error("graph-launches须在1..32；大于1要求aclgraph和skip-verify")
    if a.active_batches and (a.perf or a.delay_us or a.pool_error or a.with_msprof):
        p.error("active-batches是功能回归，不与perf/delay/pool-error/msprof混用")
    if not 0<=a.misses<=4096: p.error("misses须在0..4096之间，每query仍不超过2048")
    if not 16384<=a.source_capacity<=262144 or a.source_capacity%128:
        p.error("source-capacity须为16384–262144之间的128对齐值")
    if a.profile_raw: a.profile=True
    if not 1<=a.aicpu_timeout_ms<=10000: p.error("aicpu-timeout-ms须在1..10000")
    if a.mirror_backend=="aicpu" and (a.no_update_mirror or a.with_msprof):
        p.error("aicpu不与no-update-mirror组合；性能用--perf设备Event汇总或外部msprof，不能仅统计CopySFA时长")
    if a.aicpu_overlap and (a.mirror_backend!="aicpu" or a.execution!="eager" or a.check_index_reuse):
        p.error("aicpu-overlap只用于aicpu/eager，不与check-index-reuse混用")
    if a.layers<1 or a.iterations<1 or a.warmup<0 or a.delay_us<0: p.error("invalid layers/iterations/delay")
    if a.execution!="eager" and a.delay_us: p.error("延迟发布先用 eager 穿刺；图模式预置 ready")
    if a.check_index_reuse and (a.perf or a.with_msprof or a.profile or a.pool_error or a.delay_us):
        p.error("--check-index-reuse只用于预置ready的功能验证，不和性能/诊断/延迟注入组合")
    if a.with_msprof and (not a.perf or a.pool_error or a.profile):
        p.error("性能准入使用 --perf，不带 --pool-error/--profile（细粒度打点另跑）")
    args=sys.argv[1:] if argv is None else argv
    print("REPRODUCE_COMMAND: "+shlex.join([sys.executable,str(Path(__file__).resolve()),*args]),flush=True)
    if not a.with_msprof:
        run(a)
        return
    directory=a.profile_dir.resolve(); directory.mkdir(parents=True,exist_ok=False)
    child=[sys.executable,str(Path(__file__).resolve()),*(s for s in args if s!="--with-msprof")]
    command=["msprof",f"--application={shlex.join(child)}",f"--output={directory}","--task-time=on","--export=on"]
    print("REPRODUCE_COMMAND: "+shlex.join(command),flush=True)
    result=subprocess.run(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (directory/"msprof.log").write_text(result.stdout,encoding="utf-8"); print(result.stdout,flush=True)
    if result.returncode: raise SystemExit(result.returncode)
    if "COPY_SFA_MTP_C8_OK" not in result.stdout: raise RuntimeError("functional check incomplete")
    from analyze_copy_sfa_msprof import analyze, print_gate
    metric=analyze(directory,a.warmup,a.iterations,a.layers,a.bs,a.misses,a.delay_us,a.resident_input)
    metric["update_mirror"]=int(not a.no_update_mirror)
    metric.update(resident_input=int(a.resident_input),kv_source="resident" if a.resident_input else "staging",
        scatter=int(not a.resident_input),heads=a.heads,source_capacity=a.source_capacity,
        resident_slots=8192,tail_tokens=a.tail_tokens,index_slots=a.index_slots,
        mirror_backend=a.mirror_backend)
    print_gate(metric)
    import csv
    with (directory/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(metric)); writer.writeheader(); writer.writerow(metric)


if __name__=="__main__": main()
