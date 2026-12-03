from gate import *
sys.path.insert(0,str(ROOT/'quality'))
from relief_gold import schedule,gold
from collections import defaultdict
base=Path('/mnt/share/l00951478/lplb-work')
placement=base/'dsv2lite/serve/expert_map_local_hescboot.json'
rawl=json.loads(placement.read_text())['layer_list']
checks=base/'isolated-natural-ep8-1128-a/base/checks'
terms=[]
for step in (1,2):
    for layer in range(len(rawl)):
        raw=np.array([dev['device_expert'] for dev in rawl[layer]['device_list']],np.int32)
        ep,q=raw.shape
        parts=[torch.load(checks/f'check{step}-r{rank}-l{layer}-i0.pt',weights_only=True,map_location='cpu').int().contiguous() for rank in range(ep)]
        e=int(raw.max())+1;h=np.zeros(e,np.int32)
        for part in parts:h+=np.bincount(part.numpy().ravel(),minlength=e).astype(np.int32)
        hdev=nd(h)
        for rank,part in enumerate(parts):
            a=geo(raw,rank);assert a is not None
            tab=a['table'];s=schedule(raw,tab);cpu=gold(s,h,(16,))[1][16][1]
            plan=build_relief_plan(torch.from_numpy(tab),ep,q).npu();av=torch.zeros(1,dtype=torch.int32,device='npu');ids=part.npu();_,prefix=torch.ops.lplb_npu.route_prepare(ids,e)
            y,w=torch.ops.lplb_npu.relief_finish(ids,prefix,hdev,nd(tab),plan,av,ep,a['r2o'].size,16)
            got=y.cpu().numpy().ravel();ow=w.cpu().numpy();assert np.array_equal(ow.view(np.uint32),cpu.view(np.uint32)) and av.item()==1
            logical=part.numpy().ravel();expected=np.empty_like(logical)
            for ex in range(e):
                wh=np.flatnonzero(logical==ex);o,r,slot=tab[:,ex];expected[wh]=o
                if len(wh) and slot>=0:
                    n=len(wh);cut=int(np.float32(cpu[slot])*np.float32(n));expected[wh[(np.arange(n)*499+41)%n>=cut]]=r
            assert np.array_equal(expected,got) and np.array_equal(raw.ravel()[got],logical)
            terms.append([step,layer,rank,len(logical),len(ow)])
j=dict(cases=len(terms),physical_id_count=sum(x[3] for x in terms),weight_count=sum(x[4] for x in terms),weights_unequal=0,physical_unequal=0,available=len(terms),ep=ep,passes=16,placement=str(placement),capture=str(checks))
(OUT/'ep8-gate.json').write_text(json.dumps(j,indent=2));print('ep8',j,flush=True)
