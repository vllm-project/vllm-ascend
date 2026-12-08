"""Build RopeCacheIndex bindings without replacing an installed core extension."""

import argparse
import os
import shutil
import sysconfig
from pathlib import Path

import torch_npu
from torch.utils.cpp_extension import load

repo = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--build-directory", type=Path, default=repo / "build/rope_cache_index_binding")
build = parser.parse_args().build_directory
build.mkdir(parents=True, exist_ok=True)
cann = Path(os.environ["ASCEND_HOME_PATH"])
npu_root = Path(torch_npu.__file__).parent
library = load(
    name="rope_cache_index_C",
    sources=[
        str(repo / "csrc/rope_cache_index_extension/rope_cache_index_extension.cpp"),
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
shutil.copy2(library, repo / "vllm_ascend/_rope_cache_index_C.so")
print("Installed RopeCacheIndex add-on:", library)

# Publish the vendor before any torch_npu import in subsequent worker processes.
purelib = Path(sysconfig.get_path("purelib"))
shutil.copyfile(
    repo / "csrc/rope_cache_index_extension/early_opp_env.py", purelib / "vllm_ascend_rope_cache_index_env.py"
)
vendor = repo / "vllm_ascend/_cann_ops_rope_cache_index/vendors/custom_transformer"
(purelib / "000_vllm_ascend_rope_cache_index.pth").write_text(
    "import vllm_ascend_rope_cache_index_env; vllm_ascend_rope_cache_index_env.bootstrap(" + repr(str(vendor)) + ")\n"
)
