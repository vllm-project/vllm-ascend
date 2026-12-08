"""Build QuantOps bindings without replacing an installed core extension."""

import argparse
import os
import shutil
import sysconfig
from pathlib import Path

import torch_npu
from torch.utils.cpp_extension import load

repo = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--build-directory", type=Path, default=repo / "build/quant_ops_binding")
build = parser.parse_args().build_directory
build.mkdir(parents=True, exist_ok=True)
cann = Path(os.environ["ASCEND_HOME_PATH"])
npu_root = Path(torch_npu.__file__).parent
library = load(
    name="quant_ops_C",
    sources=[
        str(repo / "csrc/quant_ops_extension/quant_ops_extension.cpp"),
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
shutil.copy2(library, repo / "vllm_ascend/_quant_ops_C.so")
print("Installed QuantOps add-on:", library)

# Publish the vendor before any torch_npu import in subsequent worker processes.
purelib = Path(sysconfig.get_path("purelib"))
shutil.copyfile(repo / "csrc/quant_ops_extension/early_opp_env.py", purelib / "vllm_ascend_quant_ops_env.py")
vendor = repo / "vllm_ascend/_cann_ops_quant_ops/vendors/custom_transformer"
(purelib / "000_vllm_ascend_quant_ops.pth").write_text(
    "import vllm_ascend_quant_ops_env; vllm_ascend_quant_ops_env.bootstrap(" + repr(str(vendor)) + ")\n"
)
