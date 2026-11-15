[root@controller vllm-ascend-vq2a8]# python - <<'PY'
import json
from pathlib import Path

root = Path("benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo")
p = next(root.rglob("full-ep-ffn-profile.json"))
samples = json.loads(p.read_text())["replay_stability"]["samples"]
base = samples[0]["allocated_bytes"]
print(f"report={p}")
print("单位：bytes")
for s in samples:
    print(
        f"step={s['step']:3d} "
        f"allocated={s['allocated_bytes']} "
        f"delta={s['allocated_bytes'] - base:+d} "
        f"reserved={s['reserved_bytes']}"
    )
PY
report=benchmark-results/npu-ci-tp4-scale13zero/vq2a8-npu-ci-20261115_152750-c6oc6awo/full-ep-ffn-profile.json
单位：bytes
step=  0 allocated=3751498240 delta=+0 reserved=4286578688
step= 20 allocated=3717918208 delta=-33580032 reserved=4286578688
step= 40 allocated=3717918208 delta=-33580032 reserved=4286578688
step= 60 allocated=3684338176 delta=-67160064 reserved=4286578688
step= 80 allocated=3684338176 delta=-67160064 reserved=4286578688
step=100 allocated=3650508288 delta=-100989952 reserved=4286578688
