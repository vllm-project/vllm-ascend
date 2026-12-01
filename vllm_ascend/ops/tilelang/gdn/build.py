# SPDX-License-Identifier: Apache-2.0
"""Build the complete A3 kernel bundle on CPU, before starting serving workers."""

import argparse
import importlib.metadata
import json
import os
import shutil
from pathlib import Path

from .compiler import compile_one, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Set ASCEND_RT_VISIBLE_DEVICES=-1 for offline compilation")
    import torch
    import torch_npu
    from torch.utils.cpp_extension import load

    from .prepare import prepare
    from .recurrent import recurrent

    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise ValueError("Use a new output directory; do not overwrite a serving bundle")
    entries = {}
    for name, post in (("prepare", None), ("ho_core", False), ("ho_norm", True)):
        if post is None:
            func = prepare(8, 24, 256, "bfloat16")
            readonly = {"Q", "K", "V", "G", "B", "MaskStrict", "GateIndex", "BetaIndex", "Desc"}
        else:
            func = recurrent(24, 256, 128, 8192, "float32", True, post_norm=post)
            readonly = {"QP", "KP", "U", "W", "GC", "Desc", "Off", "S0", "MaskIncl", "Z", "Weight"}
        entries[name] = compile_one(func, name, root, readonly)
    source = Path(__file__).resolve().parent
    bridge_build = root / "bridge_build"
    bridge_build.mkdir(exist_ok=True)
    npu = Path(torch_npu.__file__).resolve().parent
    load(
        name="fused_chunkgdn_bridge",
        sources=[str(source / "native_bridge.cpp")],
        extra_include_paths=[str(npu / "include")],
        extra_cflags=["-O2", "-std=c++17"],
        extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu", "-ldl"],
        build_directory=str(bridge_build),
        is_python_module=False,
        verbose=True,
    )
    shutil.copy2(bridge_build / "fused_chunkgdn_bridge.so", root / "gdn_bridge.so")
    if torch.npu.is_initialized():
        raise RuntimeError("Offline build unexpectedly initialized an NPU")
    manifest = {
        "format": 1,
        "abi": {p: importlib.metadata.version(p) for p in ("torch", "torch-npu")},
        "toolchain": {
            "tilelang": importlib.metadata.version("tilelang"),
            "cann_root": os.environ.get("ASCEND_HOME_PATH"),
        },
        "entries": entries,
        "bridge": {"path": "gdn_bridge.so", "sha256": digest(root / "gdn_bridge.so")},
        "runtime_sources": {
            p.name: digest(p)
            for p in source.glob("*.py")
            if p.name in ("runtime.py", "descriptors.py", "capabilities.py", "artifacts.py")
        },
        "validation": "Compiled offline; run numerical and model checks before deployment",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
