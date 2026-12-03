import os
os.environ['TASK_QUEUE_ENABLE']='0'
assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0'
import ctypes as ct,sys,time,json,hashlib
import numpy as np
import torch,torch_npu,lplb_npu,vllm,vllm_ascend
from geom import ROOT,HERE,PKG,geo
from lplb_npu.relief_plan import build_relief_plan,load_relief
load_relief()
torch.set_num_threads(1);torch.npu.set_device(0)
OUT=HERE/'outputs';OUT.mkdir(exist_ok=True)
from pathlib import Path
for m in [lplb_npu,vllm,vllm_ascend]:assert Path(m.__file__).resolve().is_relative_to(ROOT)
def nd(x):return torch.from_numpy(np.ascontiguousarray(x)).npu()
C=np.load(ROOT/'capture/cases.npz');G=np.load(ROOT/'quality/gold.npz');W=np.load(ROOT/'capture/weights.npz')
pows=G['passes'];gold=G['weights'];assert np.array_equal(C['case_id'],G['case_id']);cases=C['case_id'];raws=C['placement'];hist=C['global_counts']
SO=PKG/'lplb_npu';dll=ct.CDLL(str(SO/'liblplb_relief.so'));baseline=ct.CDLL(str(SO/'_C.abi3.so'))
P=ct.c_void_p;I=ct.c_int
rawrel=dll.route_relief_from_hist;rawrel.argtypes=[P]*4+[I]*5+[P];rawrel.restype=None
rawgj=baseline.route_groups_from_hist;rawgj.argtypes=[P]*7+[I,I]+[P]*4+[I,I,P];rawgj.restype=None
stream=int(torch.npu.current_stream().npu_stream)
class Bundle:
    def __init__(self,raw):
        self.raw=raw
        self.ep,self.q=raw.shape
        a=geo(raw);assert a is not None;self.a=a
        self.host_table=torch.from_numpy(a['table'])
        self.plan=build_relief_plan(self.host_table,self.ep,self.q).contiguous().npu()
        self.tt={s:nd(a[s]) for s in ['table','src','idx','scale','r2o','phy','slots','plan']}
        self.n=a['r2o'].size;self.e=a['table'].shape[1];self.edges=(self.plan.numel()-self.e)//4
        self.av=torch.zeros(1,dtype=torch.int32,device='npu');self.ow=torch.zeros(self.n,device='npu');self.probs=torch.empty_like(self.ow)
        self.gargs=[self.tt[x].data_ptr() for x in ['r2o','phy']]+[self.av.data_ptr(),self.probs.data_ptr(),self.tt['slots'].data_ptr(),self.ow.data_ptr(),self.ep,5,self.tt['plan'].data_ptr()]+[self.tt[k].data_ptr() for k in ['src','idx','scale']]+[a['src'].size,self.e,stream]
    def rel(self,h,p):
        rawrel(h.data_ptr(),self.plan.data_ptr(),self.av.data_ptr(),self.ow.data_ptr(),self.ep,self.e,self.edges,self.n,int(p),stream)
    def gj(self,h):
        rawgj(h.data_ptr(),*self.gargs)
    def public(self,h,p):
        return torch.ops.lplb_npu.relief_solve(h,self.plan,self.av,self.ep,self.n,int(p))
    def finish(self,ids,pre,h,p):
        return torch.ops.lplb_npu.relief_finish(ids,pre,h,self.tt['table'],self.plan,self.av,self.ep,self.n,int(p))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def witness(b,h,p,w):
    ids=nd(np.tile(np.arange(b.e,dtype=np.int32),145));_,pre=torch.ops.lplb_npu.route_prepare(ids,b.e)
    y,ow=b.finish(ids,pre,h,p);got=y.cpu().numpy();idv=ids.cpu().numpy()
    assert np.array_equal(ow.cpu().numpy(),w)
    ans=np.empty_like(got)
    for e in range(b.e):
        wh=np.flatnonzero(idv==e);o,r,s=b.a['table'][:,e];ans[wh]=o
        if s>=0:
            n=len(wh);q=int(np.float32(w[s])*np.float32(n));ans[wh[(np.arange(n)*499+41)%n>=q]]=r
    assert np.array_equal(ans,got)
    assert np.array_equal(b.raw.flatten()[got],idv)
    return len(got)
def probe():
    b=Bundle(raws[0]);h=nd(hist[0].astype(np.int32));w=b.public(h,16).cpu().numpy()
    print('first case',w[:8],gold[0,4,:8],np.abs(w-gold[0,4]).max(),b.av.item(),flush=True)
    assert b.av.item()==1
    b.rel(h,16);torch.npu.synchronize();assert np.array_equal(b.ow.cpu().numpy(),w)
    b.gj(h);torch.npu.synchronize();assert np.array_equal(b.ow.cpu().numpy(),W['gj_weights'][0])
    print('public_finish_IDS',witness(b,h,16,w),flush=True)
def numerics():
    answer=np.empty_like(gold);bad=[];maps=0;checkhash=set();cache={}
    for i,raw in enumerate(raws):
        key=raw.tobytes()
        b=cache.get(key)
        if b is None:
            b=Bundle(raw);cache[key]=b
        h=nd(hist[i].astype(np.int32));b.av.zero_()
        for j,p in enumerate(pows):
            w=b.public(h,p).cpu().numpy();answer[i,j]=w
        assert b.av.item()==len(pows)
        if i in [0,12,25,52,100,400,800,1299]:
            maps+=witness(b,h,16,answer[i,4])
    err=np.abs(answer-gold)
    np.savez_compressed(OUT/'npu-weights.npz',weights=answer,passes=pows,case_id=cases)
    summary=dict(n=len(cases),layout_count=len(cache),calls=int(np.prod(gold.shape[:2])),weights=int(gold.size),shape=list(gold.shape),bits_equal=int(np.sum(answer.view(np.uint32)==gold.view(np.uint32))),max_abs_error=float(err.max()),per_pass_max=np.max(err,axis=(0,2)).tolist(),device_map_reference_ids=maps,available_calls=int(len(cases)*len(pows)),paths={m.__name__:str(Path(m.__file__).resolve()) for m in [vllm,vllm_ascend,lplb_npu]},baseline_sha=sha(SO/'_C.abi3.so'),relief_sha=sha(SO/'liblplb_relief.so'))
    (OUT/'device-correctness.json').write_text(json.dumps(summary,indent=2));print('correctness',summary,flush=True)
if __name__=='__main__':
    probe()
    if '--probe' not in sys.argv:numerics()
