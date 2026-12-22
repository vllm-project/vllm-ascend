import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
import torch_npu

assert not torch.npu.is_initialized()
root = Path(__file__).resolve().parent
torch_root = Path(torch.__file__).resolve().parent
npu_root = Path(torch_npu.__file__).resolve().parent
ascend = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
parser = argparse.ArgumentParser()
sources = {"va0_async": "va0_async_copy.cpp", "static_d2d": "static_d2d.cpp", "va0_bound": "va0_bound_copy.cpp"}
parser.add_argument("target", choices=sources, default="va0_async", nargs="?")
target = parser.parse_args().target
source = root / sources[target]
output = root / f"libk31_{target}.so"
assert not output.exists(), "Build output already exists; use a new build directory"
args = [
    "g++",
    "-std=c++17",
    "-O2",
    "-shared",
    "-fPIC",
    f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
    "-I" + str(torch_root / "include"),
    "-I" + str(npu_root / "include"),
    "-I" + str(ascend / "include"),
    str(source),
    "-L" + str(npu_root / "lib"),
    "-L" + str(torch_root / "lib"),
    "-L" + str(ascend / "lib64"),
    "-Wl,-rpath," + str(npu_root / "lib"),
    "-Wl,-rpath," + str(torch_root / "lib"),
    "-ltorch_npu",
    "-lc10",
    "-lascendcl",
    "-o",
    str(output),
]
result = subprocess.run(args, capture_output=True, text=True)
(root / f"build_{target}.log").write_text(result.stdout + result.stderr)
assert result.returncode == 0, result.stderr
receipt = {
    "command": args,
    "returncode": result.returncode,
    "library_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "torch_version": torch.__version__,
    "torch_npu_version": torch_npu.__version__,
    "torch_npu_root": str(npu_root),
    "npu_initialized": torch.npu.is_initialized(),
}
(root / f"build_{target}.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
