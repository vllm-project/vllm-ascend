"""Rebuild the validated add-on using only the isolated tree and the system toolchain."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

kernel=Path(__file__).resolve().parent
root=kernel.parent
package=root/'src/lplb-native/lplb_npu'
build=kernel/'build'
base_hash=hashlib.sha256((package/'_C.abi3.so').read_bytes()).hexdigest()
if base_hash!='597dac50a584ed3f0a9784ae6d3e5b449ca9790dc6ee84aff7b1ef991622c3be':
    raise ValueError("The base extension ABI differs from the version used to validate this add-on")
build.mkdir(exist_ok=True)
for template in json.loads((kernel/'toolchain.json').read_text()):
    argv=[item.replace('{isolated_root}',str(root)) for item in template]
    subprocess.run(argv,cwd=build,check=True)
shutil.copyfile(build/'liblplb_relief.so',package/'liblplb_relief.so')
shutil.copyfile(kernel/'relief_plan.py',package/'relief_plan.py')
