# SPDX-License-Identifier: Apache-2.0
"""Offline TileLang lowering and native compilation; not imported by workers."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import regex as re


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
        if batch != 12:
            raise RuntimeError("Unsupported solve16 batch")
        helper_name = "tl_gdn_solve16_batch12"
        header_name = "triangular_solve.h"
        code = code.replace(sites[0], "        " + helper_name + "(leaves[0], leaf_row[0], leaf_product[0]);")
        helper = Path(__file__).with_name(header_name).read_text()
        marker = code.index('extern "C" __global__')
        code = code[:marker] + helper + chr(10) + code[marker:]
        if code.count(helper_name + "(") != 2:
            raise RuntimeError("solve16 helper/call not emitted")
    if func.attrs.get("gdn_prefix3", 0):
        sites = [line for line in code.splitlines() if "AscendC::Abs" in line and "gate_raw[" in line]
        if len(sites) != 1:
            raise RuntimeError("Expected one prefix marker, got " + repr(sites))
        code = code.replace(sites[0], "              tl_gdn_prefix3(gate_raw[0]);")
        pos = code.index('extern "C" __global__')
        code = code[:pos] + Path(__file__).with_name("prefix_sum.h").read_text() + chr(10) + code[pos:]
    if func.attrs.get("gdn_coef_coef_l1", 0):
        # Explicit NZ batch copying avoids the pinned backend's ND flattening
        # of partial L0C views, and emits two DMA calls instead of four.
        diagonal_sites = [
            line for line in code.splitlines() if "copy_l0c_to_gm" in line and "small32[0]" in line and "Inv[" in line
        ]
        if len(diagonal_sites) != 1:
            raise RuntimeError("fused inverse tile marker changed: " + repr(diagonal_sites))
        match = re.search(r"Inv\[[^\]]+\]", diagonal_sites[0])
        inverse = match[0]
        coefficient = inverse.replace("Inv[", "CoefU[", 1)
        code = code.replace(
            diagonal_sites[0], "        gdn_coef_inverse_tiles(" + inverse + ", " + coefficient + ", small32[0]);"
        )
        sites = [line for line in code.splitlines() if "copy_l0c_to_gm" in line and "L1Marker[" in line]
        if len(sites) != 1 or "small32[0]" not in sites[0]:
            raise RuntimeError("fused coefficient Fixpipe marker changed: " + repr(sites))
        code = code.replace(sites[0], "        gdn_coef_coef_to_l1(al[0], small32[0]);")
        position = code.index('extern "C" __global__')
        helper = Path(__file__).with_name("coefficient.h").read_text()
        code = code[:position] + helper + "\n" + code[position:]
    if func.attrs.get("gdn_prefetch_cube_schedule", 0):
        from .lowering import apply_schedule

        code = apply_schedule(code)
    match = re.search(r'extern "C" void call\((.*?)\)\s*\{', code, re.S)
    if not match:
        raise RuntimeError("unexpected TileLang call ABI")
    parameters = []
    for decl in match.group(1).split(","):
        decl = decl.strip()
        parameter = re.search(r"(\w+)$", decl).group(1)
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
