"""Build immutable native tables from the isolated service implementation."""
from pathlib import Path
import ast
import collections
import hashlib
import importlib.util
import sys
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EPLB = ROOT/'src/vllm-ascend/vllm_ascend/eplb'
PKG = ROOT/'src/lplb-native'

def imp(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

tab=imp('vllm_ascend.eplb.lplb.tables', EPLB/'lplb/tables.py')
nv=imp('isolated_npu_view',EPLB/'lplb/npu_solve.py')
qp=EPLB/'core/eplb_utils.py'
binding_ns={'torch':torch,'defaultdict':collections.defaultdict}
tree=ast.parse(qp.read_text())
fn=next(n for n in tree.body if getattr(n,'name','')=='generate_log2phy_map')
exec(compile(ast.Module(body=[fn], type_ignores=[]),str(qp),'exec'),binding_ns)
binding=binding_ns['generate_log2phy_map']
pl=EPLB/'lplb/planner.py'
fn=next(f for n in ast.parse(pl.read_text()).body if isinstance(n,ast.ClassDef) for f in n.body if getattr(f,'name','')=='_prepare_native_route')
def find(name):
    return next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(getattr(t,'id','')==name for t in n.targets))
block=compile(ast.Module(body=fn.body[find('fake'):find('table')+1],type_ignores=[]),str(pl),'exec')
planfn=imp('isolated_matrix_plan',PKG/'lplb_npu/matrix_plan.py').build_matrix_plan

def geo(raw,source_rank=0):
    ep,q=raw.shape
    ne=int(raw.max())+1
    mapping=torch.full((ep,ne),-1,dtype=torch.int32)
    for rank,row in enumerate(raw):
        assert len(set(row.tolist()))==q
        mapping[rank,row.tolist()]=torch.arange(q,dtype=torch.int32)
    st=binding(mapping,source_rank,ep)
    t=tab.build_layer_tables(mapping,st,q)
    v=nv.build_npu_view(t)
    if v is None: return None
    mv=nv.build_map_view(t,v)
    if mv is None: return None
    env={'map_view':mv,'torch':torch};exec(block,env)
    table=env['table'].numpy().copy()
    g,d=v.r2o.shape
    n=g*d
    ow=mv.ow_idx[torch.argsort(v.ratio_idx)].int().numpy().copy()
    if len(ow)!=n or len(np.unique(ow))!=n: return None
    plan=planfn(v.r2o).numpy()
    out={'table':table,'r2o':v.r2o.int().numpy(),'phy':v.phy2log.int().numpy().reshape(g,-1),'src':v.wk_src.int().numpy(),'idx':v.wk_idx.int().numpy(),'scale':v.wk_scale.numpy(),'slots':ow,'plan':plan}
    phy=out['phy'];capacity=nv._KERNEL_GEOMETRY[g]['n_logical']
    src=np.zeros(capacity,np.int32);scale=np.zeros(capacity,np.float32)
    src[out['idx']]=out['src'];scale[out['idx']]=out['scale']
    lanes=np.arange(d,dtype=np.int32)
    copy=(out['r2o']*d+lanes).copy();copy.sort(axis=1)
    assert np.array_equal(plan[:n],copy.flatten())
    out.update(virtual_src=src,virtual_scale=scale,copy_edges=copy)
    ne=table.shape[1]
    ex=np.full(n,-1,np.int32)
    for e in range(ne):
        if table[2,e]>=0: ex[table[2,e]]=e
    assert np.all(ex>=0)
    out['weight_expert']=ex
    return out

def calc(a,hist):
    g,d=a['r2o'].shape
    n=g*d
    nc=g+n;nv=g+2*n+2;phy=a['phy']
    work=(hist[a['virtual_src']].astype(np.float32)*a['virtual_scale']).astype(np.int32).astype(np.float32)
    vmax=work.max()
    if vmax>0: work*=np.float32(1)/vmax
    dup=work[phy[:,:d]].copy()
    fixed=phy[:,d:-d]
    b=np.ones(nc,np.float32)
    fixed_sum=np.zeros(g,np.float32)
    for j in range(fixed.shape[1]): fixed_sum+=work[fixed[:,j]]
    b[:g]=-fixed_sum
    offset=((n+7)//8)*8;stride=((nv+7)//8)*8
    mat=a['plan'][offset:].view(np.float32).reshape(nc,stride)[:,:nv].copy()
    group=np.arange(g);s=np.zeros(g,np.float32)
    for lane in range(d):
        e=group*d+lane;mat[group,e]=dup[:,lane];s+=dup[:,lane]
    for lane in range(d):
        e=a['copy_edges'][:,lane];z=dup.ravel()[e];mat[group,n+e]=z;s+=z
    s+=np.float32(1);s-=np.float32(1)
    mat[:g,-1]=b[:g]-s
    c=np.zeros(nv,np.float32);c[-2:]=[1,1000]
    return mat,b,c

if __name__=='__main__':
    x=np.load(ROOT/'capture/cases.npz'); cache={}; flags=[]
    for i,raw in enumerate(x['placement']):
        key=raw.tobytes()
        if key not in cache:cache[key]=geo(raw)
        a=cache[key]
        flags.append(a is not None)
        if a is not None:
            mat,b,c=calc(a,x['global_counts'][i])
            assert np.isfinite(mat).all() and np.isfinite(b).all()
    print('native',sum(flags),len(flags),'unique',len(cache),'step',sum(flags[:52]),flush=True)
