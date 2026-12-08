"""Build tensor Mul bindings adapted from PR #16339 without replacing an installed core extension."""

import argparse
import os
import shutil
from pathlib import Path

import torch_npu
from torch.utils.cpp_extension import load

repo = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--build-directory", type=Path, default=repo / "build/tensor_mul_binding")
build = parser.parse_args().build_directory
build.mkdir(parents=True, exist_ok=True)
cann = Path(os.environ["ASCEND_HOME_PATH"])
npu_root = Path(torch_npu.__file__).parent
library = load(
    name="tensor_mul_C",
    sources=[
        str(repo / "csrc/tensor_mul_extension/tensor_mul_extension.cpp"),
        str(repo / "csrc/aclnn_torch_adapter/NPUBridge.cpp"),
        str(repo / "csrc/aclnn_torch_adapter/NPUStorageImpl.cpp"),
    ],
    extra_include_paths=[
        str(repo / "csrc"),
        str(npu_root / "include"),
        str(npu_root / "include/torch_npu/csrc/core"),
        str(cann / "include"),
    ],
    extra_cflags=["-O2", "-fvisibility=hidden"],
    extra_ldflags=[f"-L{Path(torch_npu.__file__).parent / 'lib'}", "-ltorch_npu", f"-L{cann / 'lib64'}", "-lascendcl"],
    build_directory=str(build),
    is_python_module=False,
    verbose=True,
)
shutil.copy2(library, repo / "vllm_ascend/_tensor_mul_C.so")
print("Installed tensor Mul add-on:", library)
