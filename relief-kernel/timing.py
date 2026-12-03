from gate import *
acl=ct.CDLL('libascendcl.so')
def bind(n,args):
    func=getattr(acl,n);func.argtypes=args;func.restype=I
    def checked(*a):
        code=func(*a)
        if code:raise RuntimeError((n,code))
    return checked
create=bind('aclrtCreateEventWithFlag',[ct.POINTER(P),ct.c_uint32])
record=bind('aclrtRecordEvent',[P,P]);sync=bind('aclrtSynchronizeStream',[P])
elapsed=bind('aclrtEventElapsedTime',[ct.POINTER(ct.c_float),P,P]);destroy=bind('aclrtDestroyEvent',[P])
def measure(fn,n=24):
    a=P();b=P();create(ct.byref(a),8);create(ct.byref(b),8)
    try:
        torch.npu.synchronize();sync(stream);start=time.perf_counter_ns()
        record(a,stream)
        for k in range(n):fn()
        record(b,stream);sync(stream);wall=(time.perf_counter_ns()-start)/1000/n
        ms=ct.c_float();elapsed(ct.byref(ms),a,b)
        return ms.value*1000/n,wall
    finally:destroy(a);destroy(b)
def timing():
    rows=[];indices=[0,12,25,26,38,51,52,89,200,400,700,850,1100,1299]
    for i in indices:
        b=Bundle(raws[i]);h=nd(hist[i].astype(np.int32));jobs={str(int(p)):lambda p=int(p):b.rel(h,p) for p in pows}
        jobs['gj']=lambda:b.gj(h)
        for key,call in jobs.items():
            for k in range(4):call()
        sync(stream)
        ordered=['gj']+[str(int(p)) for p in pows]
        for j,seq in enumerate([ordered,ordered[::-1],ordered[::-1],ordered]):
            for key in seq:
                us,wall=measure(jobs[key]);rows.append(dict(i=i,case_id=str(cases[i]),round=j,mode=key,device_us=us,wall_us=wall))
    (OUT/'timing.json').write_text(json.dumps(rows))
    calc={}
    for key in ordered:
        s=[x for x in rows if x['mode']==key]
        calc[key]={k:dict(zip(['min','p50','p95','max'],map(float,np.percentile([x[k] for x in s],[0,50,95,100])))) for k in ['device_us','wall_us']}
    (OUT/'timing-summary.json').write_text(json.dumps(calc,indent=2))
    print('timing',[(k,round(calc[k]['device_us']['p50'],3)) for k in calc],flush=True)
def profile():
    import torch_npu.profiler as pr
    b=Bundle(raws[0]);h=nd(hist[0].astype(np.int32))
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],on_trace_ready=pr.tensorboard_trace_handler(str(OUT/'profile'))) as p:
        for _ in range(8):
            b.gj(h)
            for passes in pows:b.rel(h,int(passes))
        sync(stream)
    print('profiling complete',flush=True)
if __name__=='__main__':timing();profile()
