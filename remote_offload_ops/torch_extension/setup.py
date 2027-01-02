import glob
import multiprocessing
import os

import torch_npu
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, verify_ninja_availability
from torch_npu.utils.cpp_extension import NpuExtension


BASE_DIR = os.path.dirname(os.path.realpath(__file__))
PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
ASCEND_HOME_PATH = os.getenv(
    "ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.T560/aarch64-linux"
)
# 与普通 OPP 构建共用开关；保留历史实现，默认不依赖修改版 Hcomm。
ENABLE_AICPU_KERNEL = os.getenv("ENABLE_AICPU_KERNEL", "0")
if ENABLE_AICPU_KERNEL not in ("0", "1"):
    raise ValueError("ENABLE_AICPU_KERNEL must be 0 or 1")
ENABLE_AICPU_KERNEL = ENABLE_AICPU_KERNEL == "1"
# 独立mirror AICPU不使用Hcomm，不能为它打开历史AICPU/Hcomm总开关。
ENABLE_MIRROR_AICPU = os.getenv("ENABLE_MIRROR_AICPU", "0")
if ENABLE_MIRROR_AICPU not in ("0", "1"):
    raise ValueError("ENABLE_MIRROR_AICPU must be 0 or 1")
ENABLE_MIRROR_AICPU = ENABLE_MIRROR_AICPU == "1"
# Point this at the aarch64-linux directory of a locally built Hcomm package
# when testing APIs that are newer than the Hcomm bundled in CANN.
HCOMM_HOME_PATH = os.getenv("HCOMM_HOME_PATH", ASCEND_HOME_PATH)
USE_NINJA = os.getenv("USE_NINJA") == "1"
MAX_JOBS = int(os.getenv("MAX_JOBS", multiprocessing.cpu_count()))
CPU_DU_PERF_BUILD = os.getenv("CPU_DU_PERF_BUILD") == "1"
CPU_DU_SKIP_SOURCE_IDS = os.getenv("CPU_DU_SKIP_SOURCE_IDS") == "1"
CPU_DU_COMPACT_ATTENTION = os.getenv("CPU_DU_COMPACT_ATTENTION") == "1"
CPU_DU_NONTEMPORAL_OUTPUT = os.getenv("CPU_DU_NONTEMPORAL_OUTPUT") == "1"
CPU_DU_STREAM_ATTENTION = os.getenv("CPU_DU_STREAM_ATTENTION") == "1"

compile_args = [
    "-I" + os.path.join(
        PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"
    ),
    "-O3",
    "-std=c++17",
    "-fvisibility=hidden",
    "-pthread",
    f"-DENABLE_AICPU_KERNEL={int(ENABLE_AICPU_KERNEL)}",
    f"-DENABLE_MIRROR_AICPU={int(ENABLE_MIRROR_AICPU)}",
]
if CPU_DU_PERF_BUILD:
    compile_args.extend(["-g", "-fno-omit-frame-pointer"])
if CPU_DU_SKIP_SOURCE_IDS:
    compile_args.append("-DCPU_DU_SKIP_SOURCE_IDS=1")
if CPU_DU_COMPACT_ATTENTION:
    compile_args.append("-DCPU_DU_COMPACT_ATTENTION=1")
if CPU_DU_NONTEMPORAL_OUTPUT:
    compile_args.append("-DCPU_DU_NONTEMPORAL_OUTPUT=1")
if CPU_DU_STREAM_ATTENTION:
    compile_args.append("-DCPU_DU_STREAM_ATTENTION=1")

if USE_NINJA:
    verify_ninja_availability()

source_files = glob.glob(os.path.join(BASE_DIR, "csrc", "*.cpp"))
if not ENABLE_AICPU_KERNEL:
    source_files = [path for path in source_files if not (
        os.path.basename(path).startswith("npu_hcomm_")
        or os.path.basename(path) == "npu_kvcache_scatter_copy.cpp"
    )]
print(f"[torch-extension] ENABLE_AICPU_KERNEL={int(ENABLE_AICPU_KERNEL)}")
print(f"[torch-extension] ENABLE_MIRROR_AICPU={int(ENABLE_MIRROR_AICPU)} (no Hcomm dependency)")
source_files.extend([
    os.path.join(BASE_DIR, "..", "host_offload", "remote_kv_store.cpp"),
    os.path.join(BASE_DIR, "..", "host_offload", "remote_store_control.cpp"),
    os.path.join(BASE_DIR, "..", "host_offload", "cpu_du.cpp"),
    os.path.join(BASE_DIR, "..", "host_offload", "offload_ring.cpp"),
    os.path.join(BASE_DIR, "..", "host_offload", "cpu_du_worker.cpp"),
    os.path.join(BASE_DIR, "..", "host_offload", "metadata_store.cpp"),
])

setup(
    name="kvcache_scatter_copy_custom_ops",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[
        NpuExtension(
            name="kvcache_scatter_copy_custom_ops.custom_ops_lib",
            sources=source_files,
            include_dirs=[
                os.path.join(BASE_DIR, "..", "host_offload"),
                *([os.path.join(HCOMM_HOME_PATH, "include")]
                  if ENABLE_AICPU_KERNEL else []),
                os.path.join(ASCEND_HOME_PATH, "include"),
            ],
            extra_compile_args=compile_args,
            extra_link_args=["-pthread"],
            library_dirs=[
                *([os.path.join(HCOMM_HOME_PATH, "lib64")]
                  if ENABLE_AICPU_KERNEL else []),
                os.path.join(ASCEND_HOME_PATH, "lib64"),
            ],
            libraries=(["hcomm"] if ENABLE_AICPU_KERNEL else []) + ["hccl", "dl"],
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=USE_NINJA, parallel=MAX_JOBS)},
)
