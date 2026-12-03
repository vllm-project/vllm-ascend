# SPDX-License-Identifier: Apache-2.0
"""Checked A3 lowering, offline build and lazy loading of precompiled bundles.

TileLang and native build tools are imported only by the offline compile path.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import regex as re
import torch
from vllm import envs

from .specification import Specification

RUNTIME_SOURCES = (
    "runtime.py",
    "integration.py",
    "compiler.py",
    "specification.py",
    "prepare.py",
    "prepare_primitives.h",
    "recurrent.py",
    "native_bridge.cpp",
)
BUNDLE_ENTRIES = ("prepare", "ho_core", "ho_norm")
BUNDLE_FORMAT = 3
# torch.library registers one native bridge namespace per process, across all bundles.
_BRIDGE_LOAD_LOCK = Lock()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bundle_directory(key_heads: int, value_heads: int, activation: str) -> Path:
    return (
        Path(envs.VLLM_CACHE_ROOT).expanduser()
        / "ascend"
        / "chunk_gdn"
        / "a3"
        / f"k{key_heads}-v{value_heads}-{activation}"
    )


def find_bundle(key_heads: int, value_heads: int, activation: str) -> Path | None:
    """Find the installed specialization; an existing invalid bundle is an error."""
    if activation not in ("silu", "sigmoid"):
        return None
    root = bundle_directory(key_heads, value_heads, activation)
    try:
        root.lstat()
    except FileNotFoundError:
        return None
    installed = load_specification(root)
    if (installed.key_heads, installed.value_heads, installed.activation) != (key_heads, value_heads, activation):
        raise ValueError(f"ChunkGDN bundle specialization does not match its installation directory: {root}")
    return root


def compile_one(func, name, output, readonly, auto_sync=True, cce_auto_sync=True):
    import tilelang
    from tilelang.engine.lower import lower
    from tilelang.jit.adapter.libgen import LibraryGenerator

    configs = {tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: auto_sync}
    with tilelang.tvm.transform.PassContext(opt_level=3, config=configs):
        artifact = lower(func, target="ascendc", platform="A3")
    code = artifact.kernel_source
    if func.attrs.get("gdn_solve16_pair", 0):
        # This TileLang build drops generic call_extern on Ascend. Use an
        # in-place marker with correct read/write liveness, and require exactly
        # one generated call site before adding the explicit vector extension.
        sites = [line for line in code.splitlines() if "AscendC::Abs" in line and "leaves[" in line]
        if len(sites) != 1 or "auto leaf_row =" not in code or "auto leaf_product =" not in code:
            raise RuntimeError("solve16 lowering marker/scratch missing: " + repr(sites))
        batch = int(func.attrs.get("gdn_solve16_pair", 0))
        if batch not in (8, 12):
            raise RuntimeError("Unsupported solve16 batch")
        helper_name = f"tl_gdn_solve16_batch<{batch}>"
        code = code.replace(sites[0], "        " + helper_name + "(leaves[0], leaf_row[0], leaf_product[0]);")
    if func.attrs.get("gdn_prefix3", 0):
        sites = [line for line in code.splitlines() if "AscendC::Abs" in line and "gate_raw[" in line]
        if len(sites) != 1:
            raise RuntimeError("Expected one prefix marker, got " + repr(sites))
        code = code.replace(sites[0], "              tl_gdn_prefix_row8(gate_raw[0]);")
    if func.attrs.get("gdn_prefetch_cube_schedule", 0):
        code = apply_schedule(
            code, int(func.attrs["gdn_prefetch_cube_schedule"]), int(func.attrs.get("gdn_prefetch_key_heads", 8))
        )
    match = re.search(r'extern "C" void call\((.*?)\)\s*\{', code, re.S)
    if not match:
        raise RuntimeError("unexpected TileLang call ABI")
    parameters = []
    for decl in match.group(1).split(","):
        decl = decl.strip()
        parameter_match = re.search(r"(\w+)$", decl)
        if parameter_match is None:
            raise RuntimeError(f"Invalid generated parameter: {decl}")
        parameter = parameter_match.group(1)
        if parameter == "stream":
            continue
        ctype = decl[: decl.rfind(parameter)].strip()
        if "*" in ctype:
            key = re.sub(r"_(handle|data)$", "", parameter)
            parameters.append(
                {
                    "kind": "tensor",
                    "key": key,
                    "ctype": ctype,
                    "readonly": key in readonly,
                }
            )
        else:
            if ctype not in ["int", "int32_t", "int64_t", "uint32_t", "uint64_t"]:
                raise RuntimeError(f"unsupported scalar ABI {decl}")
            parameters.append({"kind": "scalar", "key": parameter, "ctype": ctype})
    tensors = [p for p in parameters if p["kind"] == "tensor"]
    scalars = [p for p in parameters if p["kind"] == "scalar"]
    # The native op separates read-only inputs and mutable outputs; the shim
    # restores the compiler's original argument order.
    tensors.sort(key=lambda p: not p["readonly"])
    tensor_idx = {p["key"]: i for i, p in enumerate(tensors)}
    scalar_idx = {p["key"]: i for i, p in enumerate(scalars)}
    args = []
    for p in parameters:
        if p["kind"] == "tensor":
            args.append(f"reinterpret_cast<{p['ctype']}>(a[{tensor_idx[p['key']]}])")
        else:
            args.append(f"static_cast<{p['ctype']}>(s[{scalar_idx[p['key']]}])")
    shim = '\nextern "C" int gdn_launch(void** a, const int64_t* s, void* stream) {\n'
    shim += "  call(" + ", ".join(args + ["reinterpret_cast<aclrtStream>(stream)"]) + ");\n  return 0;\n}\n"
    source = code + shim
    key = hashlib.sha256((source + "ascendc:A3:cann9.3:O3:auto-sync:" + str(cce_auto_sync)).encode()).hexdigest()
    folder = output / key
    folder.mkdir(parents=True, exist_ok=True)
    cpp = folder / "kernel.cpp"
    binary = folder / "kernel.so"
    if not binary.exists():
        start = time.monotonic()
        generator = LibraryGenerator(
            "ascendc",
            "A3",
            ["-O3", "--cce-auto-sync=" + ("on" if cce_auto_sync else "off"), "-Wl,-Bsymbolic-functions"],
        )
        generator.update_lib_code(source)
        generator.compile_lib(timeout=600)
        cpp.write_text(source)
        (folder / "input.tir").write_text(func.script())
        (folder / "lowered.tir").write_text(artifact.device_mod.script())
        shutil.copy2(generator.libpath, binary)
        elapsed = time.monotonic() - start
    else:
        if cpp.read_text() != source:
            raise RuntimeError("artifact hash/source mismatch")
        elapsed = 0.0
    entry = {
        "name": name,
        "path": str(binary.relative_to(output)),
        "sha256": digest(binary),
        "kernel_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "inputs": [p["key"] for p in tensors if p["readonly"]],
        "outputs": [p["key"] for p in tensors if not p["readonly"]],
        "scalars": scalars,
        "compile_seconds": elapsed,
        "tilelang_auto_sync": auto_sync,
        "cce_auto_sync": cce_auto_sync,
        "buffers": {
            str(buf.name): {
                "shape": [str(x) for x in buf.shape],
                "dtype": str(buf.dtype),
            }
            for buf in func.buffer_map.values()
        },
    }
    (output / (name + ".json")).write_text(json.dumps(entry, indent=2))
    print(
        json.dumps({"compiled": name, "seconds": elapsed, "bytes": binary.stat().st_size}),
        flush=True,
    )
    return entry


def apply_schedule(code, ratio=3, key_heads=8):
    spec = Specification(key_heads=key_heads, value_heads=key_heads * ratio)
    first = code.index("if ASCEND_IS_AIC {")
    second = code.index("if ASCEND_IS_AIC {", first + 1)
    opening = code.index("{", second)
    level = 1
    end = opening + 1
    while level:
        if code[end] == "{":
            level += 1
        elif code[end] == "}":
            level -= 1
        end += 1
    original = code[opening + 1 : end - 1]
    expected = {
        "CrossCoreWaitFlag(0)": 1,
        "CrossCoreWaitFlag(2)": 1,
        "CrossCoreWaitFlag(3)": 1,
        "gemm_v0<": 1,
    }
    for token, count in expected.items():
        if original.count(token) != count:
            raise RuntimeError(f"Cube lowering anchor {token}: {original.count(token)} != {count}")
    # The reserved L1 banks start above all original compiler allocations.
    widths = {"float": 4, "bfloat16_t": 2, "int": 4, "uint32_t": 4, "int32_t": 4}
    for dtype, count, offset in re.findall(r"ascend_l1.GetWithOffset<(\w+)>\((\d+), (\d+)\)", code):
        if int(offset) + int(count) * widths[dtype] > 65536:
            raise RuntimeError("private L1 region would overlap compiler allocation")
    replacement = (
        "\n          gdn_prefetch::cube(block,work,nc,KP,Gram,Inv,Lower,Cross,CoefU,U,W,URaw,WRaw,"
        "ascend_l1,ascend_l0c,ascend_l0a,ascend_l0b);\n        "
    )
    code = code[: opening + 1] + replacement + code[end - 1 :]
    p = code.index('extern "C" __global__')
    helper = Path(__file__).with_name("prepare_primitives.h").read_text()
    marker = "// GDN_PREPARE_HEAD_LAYOUT"
    if helper.count(marker) != 1:
        raise RuntimeError("Missing schedule specialization marker")
    helper = helper.replace(
        marker,
        f"constexpr int kRatio = {spec.ratio};\n"
        f"constexpr int kKeyHeads = {spec.key_heads};\n"
        f"constexpr int kKeyHeadsPerTask = {spec.key_heads_per_task};",
    )
    code = code[:p] + helper + "\n" + code[p:]
    # Only the private scope is allowed to own Cube event instructions.
    start = code.index("if ASCEND_IS_AIC {", code.index('extern "C" __global__'))
    opening = code.index("{", start)
    level = 1
    end = opening + 1
    while level:
        if code[end] == "{":
            level += 1
        elif code[end] == "}":
            level -= 1
        end += 1
    outer = code[start:end]
    if re.search(r"AscendC::(?:SetFlag|WaitFlag)<", outer):
        raise RuntimeError("generated Cube event instructions escaped owned scope")
    return code


def checked_path(root, relative, checksum):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or digest(path) != checksum:
        raise ValueError(f"Invalid ChunkGDN artifact: {relative}")
    return path


def cann_fingerprint():
    root = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    info = root / "aarch64-linux/ascend_toolkit_install.info"
    return digest(info)


@cache
def _verified_manifest(root):
    checksum_file = root / "manifest.sha256"
    if not checksum_file.is_file():
        raise ValueError("Missing ChunkGDN manifest checksum; rebuild the offline bundle")
    manifest_path = checked_path(root, "manifest.json", checksum_file.read_text().strip())
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["format"] != BUNDLE_FORMAT:
        raise ValueError("Unsupported ChunkGDN bundle format; rebuild the offline bundle")
    for package in ("torch", "torch-npu"):
        if importlib.metadata.version(package) != manifest["abi"][package]:
            raise RuntimeError(f"Rebuild ChunkGDN for the installed {package}")
    if (
        Path(os.environ.get("ASCEND_HOME_PATH", "/missing")).resolve()
        != Path(manifest["toolchain"]["cann_root"]).resolve()
    ):
        raise RuntimeError("Activate the CANN toolchain used to build ChunkGDN, or rebuild")
    if cann_fingerprint() != manifest["toolchain"]["cann_fingerprint"]:
        raise RuntimeError("CANN installation changed: rebuild the bundle")
    source = Path(__file__).resolve().parent
    for name in RUNTIME_SOURCES:
        checked_path(source, name, manifest["runtime_sources"][name])
    bridge = manifest["bridge"]
    checked_path(root, bridge["path"], bridge["sha256"])
    if set(manifest["entries"]) != set(BUNDLE_ENTRIES):
        raise ValueError("Incomplete or unexpected ChunkGDN kernel entries")
    for entry in manifest["entries"].values():
        checked_path(root, entry["path"], entry["sha256"])
    return manifest


@cache
def load_specification(root):
    return Specification(**_verified_manifest(Path(root).expanduser().resolve())["specialization"])


@cache
def load_artifacts(root):
    root = Path(root).expanduser().resolve()
    manifest = _verified_manifest(root)
    entries = manifest["entries"]
    with _BRIDGE_LOAD_LOCK:
        if not hasattr(torch.ops.ascend_tilelang_gdn, "load_kernel"):
            torch.ops.load_library(str(root / manifest["bridge"]["path"]))
    handles = {}
    for name, entry in entries.items():
        path = root / entry["path"]
        handles[name] = torch.ops.ascend_tilelang_gdn.load_kernel(
            str(path), "fused_chunkgdn_" + name, len(entry["inputs"]) + len(entry["outputs"]), len(entry["scalars"])
        )
    return entries, handles


def _build_bridge(directory):
    import torch_npu
    from torch.utils.cpp_extension import load

    source = Path(__file__).resolve().parent
    npu = Path(torch_npu.__file__).resolve().parent
    load(
        name="fused_chunkgdn_bridge",
        sources=[str(source / "native_bridge.cpp")],
        extra_include_paths=[str(npu / "include")],
        extra_cflags=["-O2", "-std=c++17"],
        extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu", "-ldl"],
        build_directory=str(directory),
        is_python_module=False,
        verbose=True,
    )
    return directory / "fused_chunkgdn_bridge.so"


def _build_bundle(spec, root, bridge):
    from .prepare import prepare
    from .recurrent import recurrent

    entries = {}
    for name, post in (("prepare", None), ("ho_core", False), ("ho_norm", True)):
        if post is None:
            func = prepare(spec)
            readonly = {"Q", "K", "V", "G", "B", "MaskStrict", "GateIndex", "BetaIndex", "Desc"}
        else:
            func = recurrent(
                spec.value_heads,
                spec.max_chunks,
                spec.max_sequences,
                spec.max_tokens,
                "float32",
                True,
                post_norm=post,
                key_heads=spec.key_heads,
                activation=spec.activation,
            )
            readonly = {"QP", "KP", "U", "W", "GC", "Desc", "Off", "S0", "MaskIncl", "Z", "Weight"}
        entries[name] = compile_one(func, name, root, readonly)
    source = Path(__file__).resolve().parent
    shutil.copy2(bridge, root / "gdn_bridge.so")
    if torch.npu.is_initialized():
        raise RuntimeError("Offline build unexpectedly initialized an NPU")
    manifest = {
        "format": BUNDLE_FORMAT,
        "specialization": spec.to_dict(),
        "abi": {p: importlib.metadata.version(p) for p in ("torch", "torch-npu")},
        "toolchain": {
            "tilelang": importlib.metadata.version("tilelang"),
            "cann_root": os.environ.get("ASCEND_HOME_PATH"),
            "cann_fingerprint": cann_fingerprint(),
        },
        "entries": entries,
        "bridge": {"path": "gdn_bridge.so", "sha256": digest(root / "gdn_bridge.so")},
        "runtime_sources": {name: digest(source / name) for name in RUNTIME_SOURCES},
        "validation": "Compiled offline; run numerical and model checks before deployment",
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "manifest.sha256").write_text(digest(manifest_path) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Install all 16 Qwen model/TP bundles (default with no arguments)"
    )
    parser.add_argument("--output", type=Path, help="Single-bundle output directory (defaults to the vLLM cache)")
    parser.add_argument("--key-heads", type=int, help="Rank-local K head count")
    parser.add_argument("--value-heads", type=int, help="Rank-local V head count")
    parser.add_argument("--activation", choices=("silu", "sigmoid"))
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-chunks", type=int)
    options = vars(parser.parse_args())
    all_models = options.pop("all")
    output = options.pop("output")
    overrides = {key: value for key, value in options.items() if value is not None}
    if all_models and (output or overrides):
        parser.error("--all uses the standard install paths and capacities; omit single-bundle options")
    if output or overrides:
        specs = [Specification(**overrides)]
    else:
        specs = [
            Specification(key_heads=hk, value_heads=hk * ratio, activation=activation, max_tokens=16384, max_chunks=384)
            for hk in (2, 4, 8, 16)
            for ratio, activation in ((2, "silu"), (3, "silu"), (4, "silu"), (3, "sigmoid"))
        ]
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Set ASCEND_RT_VISIBLE_DEVICES=-1 for offline compilation")
    with TemporaryDirectory() as build_dir:
        bridge = None
        for spec in specs:
            target = (
                (output or bundle_directory(spec.key_heads, spec.value_heads, spec.activation)).expanduser().absolute()
            )
            if target.exists() and any(target.iterdir()):
                if output is None and load_specification(target) == spec:
                    print(f"ChunkGDN already installed: {target}", flush=True)
                    continue
                raise ValueError(f"Use an empty output directory for a new ChunkGDN build: {target}")
            if bridge is None:
                bridge = _build_bridge(Path(build_dir))
            target.parent.mkdir(parents=True, exist_ok=True)
            # Workers may be discovering this specialization during an offline build.
            # Publish the complete verified bundle in one rename on the target filesystem.
            with TemporaryDirectory(dir=target.parent) as stage:
                root = Path(stage) / "bundle"
                root.mkdir()
                _build_bundle(spec, root, bridge)
                load_specification(root)
                root.rename(target)
            print(f"ChunkGDN installed: {target}", flush=True)


if __name__ == "__main__":
    main()
