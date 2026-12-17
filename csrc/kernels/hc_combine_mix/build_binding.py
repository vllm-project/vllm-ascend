# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Build the torch-npu binding next to the optional AscendC binary."""

import importlib.util
import os
import subprocess
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths

here = Path(__file__).resolve().parent
target = here.parents[2] / "vllm_ascend/models/qwen4_exp"
npu = Path(importlib.util.find_spec("torch_npu").origin).parent
cann = Path(os.environ["ASCEND_HOME_PATH"])
incs = [*include_paths(), sysconfig.get_path("include"), npu / "include", cann / "include"]
libs = [*library_paths(), npu / "lib", cann / "lib64", target]
cmd = [
    "g++",
    "-O2",
    "-std=c++17",
    "-shared",
    "-fPIC",
    f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
    *(f"-I{p}" for p in incs),
    *(f"-L{p}" for p in libs),
    str(here / "binding.cpp"),
    "-Wl,-rpath,$ORIGIN",
    "-lhc_combine_mix",
    "-ltorch_npu",
    "-ltorch",
    "-ltorch_cpu",
    "-lc10",
    "-o",
    str(target / "libhc_torch.so"),
]
if __name__ == "__main__":
    subprocess.run(cmd, check=True)
