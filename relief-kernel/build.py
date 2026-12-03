"""Rebuild the small add-on with the frozen release's compiler flags and unchanged mapping DSO."""
from pathlib import Path
import json,os,shlex,shutil,subprocess
import hashlib
K=Path(__file__).resolve().parent
R=K.parent;src=R/'lplb-native'; pkg=src/'lplb_npu'
base=Path('/mnt/share/l00951478/lplb-work/isolated-live-map-gj-1128-c/joint/src-gms-safe')
commands=json.loads((base/'build/compile_commands.json').read_text())
folder=K/'build';folder.mkdir(exist_ok=True)
native=pkg/'_C.abi3.so'
assert hashlib.sha256(native.read_bytes()).hexdigest()=='045b4c18aa2f1707698db60ffc8f482babd1c6fc15bb843c4e2cbe403474544c'
chosen=[]
for own,model in [('relief_kernel.cpp','lplb_kernel.cpp'),('relief_plugin.cpp','lplb_plugin.cpp')]:
    cmd=shlex.split(next(j['command'] for j in commands if Path(j['file']).name==model))
    cmd=[s.replace(str(base),str(src)) for s in cmd]
    cmd[cmd.index('-o')+1]=str(folder/(own+'.o'));cmd[cmd.index('-c')+1]=str(K/own)
    chosen.append(cmd)
    subprocess.run(cmd,cwd=folder,check=True)
s=shlex.split((base/'build/CMakeFiles/_C.dir/link.txt').read_text())
s=[a.replace(str(base),str(src)) for a in s if not a.endswith('.cpp.o')]
s[s.index('-o')+1]=str(folder/'liblplb_relief.so')
s=[a.replace('-soname,_C.abi3.so','-soname,liblplb_relief.so') for a in s]
i=s.index('-shared')+1
s[i:i]=[str(folder/'relief_kernel.cpp.o'),str(folder/'relief_plugin.cpp.o'),'-L'+str(pkg),'-Wl,-rpath,$ORIGIN','-l:_C.abi3.so']
chosen.append(s)
(folder/'commands.json').write_text(json.dumps(chosen,indent=2));subprocess.run(s,cwd=folder,check=True)
shutil.copyfile(folder/'liblplb_relief.so',pkg/'liblplb_relief.so')
shutil.copyfile(K/'relief_plan.py',pkg/'relief_plan.py')
print('BUILT',pkg/'liblplb_relief.so',hashlib.sha256((pkg/'liblplb_relief.so').read_bytes()).hexdigest(),flush=True)
