# SPDX-License-Identifier: Apache-2.0
"""Build the complete source-owned A3 BF16 Union resource family offline."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HOSTS = {
    "baseline_attention_host": "native_baseline/union_bf16_attention_host.cpp",
    "baseline_metadata_host": "native_baseline/union_bf16_metadata_host.cpp",
    "G1_host": "G1/g1_host.cpp",
}
DEVICES = {
    "baseline_attention": ("native_baseline/union_bf16_attention.cpp", 136),
    "baseline_metadata": ("native_baseline/union_bf16_metadata.cpp", 120),
    "D_metadata_R5": ("D_metadata/union_bf16_metadata_sort_r5.cpp", 120),
    "D_logical_fast_R2": ("D_logical_fast_R2/metadata_decode_fast.cpp", 120),
    "G1_split": ("G1/g1_split.cpp", 120),
    "G1_merge": ("G1/g1_merge.cpp", 32),
}
FAMILIES = [
    dict(
        namespace="qwen4_union_bf16_attention_native",
        host="baseline_attention_host",
        loads={"baseline_attention": ["baseline_attention"]},
    ),
    dict(
        namespace="qwen4_union_bf16_metadata_native",
        host="baseline_metadata_host",
        loads={role: [role] for role in ("baseline_metadata", "D_metadata_R5", "D_logical_fast_R2")},
    ),
    dict(namespace="qwen4_g1_attention_r1_private", host="G1_host", loads={"G1": ["G1_split", "G1_merge"]}),
]


def resource_plan(lookahead2=False):
    hosts, devices, families = dict(HOSTS), dict(DEVICES), list(FAMILIES)
    if lookahead2:
        hosts.update({"P_metadata_host": "P_metadata/fused_host.cpp", "P_Lookahead2_host": "P_reader/pieces_host.cpp"})
        devices.update(
            {
                "P_metadata_logical_R5": ("P_metadata/union_bf16_metadata_fused.cpp", 128),
                "P_Lookahead2": ("P_reader/union_bf16_attention.cpp", 136),
                "P_builder_load_dependency": ("P_reader/piece_builder.cpp", 40),
            }
        )
        families.extend(
            [
                dict(
                    namespace="qwen4_union_meta_pieces_only_private",
                    host="P_metadata_host",
                    loads={"P_metadata_logical_R5": ["P_metadata_logical_R5"]},
                ),
                dict(
                    namespace="qwen4_union_n128_pieces_private",
                    host="P_Lookahead2_host",
                    loads={"P_Lookahead2": ["P_Lookahead2", "P_builder_load_dependency"]},
                ),
            ]
        )
    return hosts, devices, families


def build(args):
    # Build-only imports. Never compile, invoke a shell, or discover paths in forward.
    import torch
    import torch_npu
    from torch.utils.cpp_extension import include_paths, library_paths

    if not args.soc.startswith("ascend910_93"):
        raise ValueError("Only the A3 ascend910_93 device target is qualified")
    sdk = args.cann / "aarch64-linux"
    bisheng = args.cann / "tools/bisheng_compiler/bin/bisheng"
    includes = [
        sdk / "asc/include",
        sdk / "asc/include/basic_api",
        sdk / "asc/include/interface",
        sdk / "asc",
        sdk / "include",
        args.catlass_include,
    ]
    if not bisheng.is_file() or not all(path.is_dir() for path in includes):
        raise FileNotFoundError("Supply the CANN toolkit and CATLASS include directory")
    out = args.output.resolve()
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    files = {}
    hosts, devices, families = resource_plan(args.lookahead2)
    torch_npu_root = Path(torch_npu.__file__).resolve().parent
    host_includes = include_paths() + [str(torch_npu_root / "include")]
    host_libraries = library_paths() + [str(torch_npu_root / "lib")]
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    for role, source in hosts.items():
        target = assets / (role + ".so")
        command = [
            args.cxx,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            str(ROOT / source),
            "-o",
            str(target),
        ]
        command += ["-I" + path for path in host_includes]
        command += ["-L" + path for path in host_libraries]
        command += ["-Wl,-rpath," + path for path in host_libraries]
        command += ["-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu", "-ldl"]
        subprocess.run(command, check=True)
        files[role] = dict(path=str(target.relative_to(out)), sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    for role, (source, abi_bytes) in devices.items():
        compiler_object = assets / (role + ".compiler.o")
        target = assets / (role + ".device.o")
        command = [
            str(bisheng),
            "-x",
            "cce",
            "--npu-arch=dav-2201",
            "-std=c++17",
            "-O2",
            "--offload-device-only",
            "--cce-auto-sync=off",
            "-c",
            str(ROOT / source),
            "-o",
            str(compiler_object),
        ]
        for include in includes:
            command += ["-I", str(include)]
        subprocess.run(command, check=True)
        subprocess.run(
            [sys.executable, str(ROOT / "native_baseline/extract_device_elf.py"), str(compiler_object), str(target)],
            check=True,
        )
        files[role] = dict(
            path=str(target.relative_to(out)),
            abi_bytes=abi_bytes,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
    manifest = dict(schema_version=1, arch="dav-2201", soc=args.soc, files=files, families=families)
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "roles": sorted(files)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cann", type=Path, default=os.getenv("ASCEND_HOME_PATH"))
    parser.add_argument("--catlass-include", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soc", default="ascend910_9391")
    parser.add_argument("--cxx", default=os.getenv("CXX", "c++"))
    parser.add_argument("--lookahead2", action="store_true", help="Build the optional SIMD metadata and Prefill reader")
    args = parser.parse_args()
    if args.cann is None:
        parser.error("Supply --cann or ASCEND_HOME_PATH")
    build(args)
