# SPDX-License-Identifier: Apache-2.0
"""Verify bundle and environment failures occur before loading any native code."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from vllm_ascend.ops.tilelang.gdn import compiler
from vllm_ascend.ops.tilelang.gdn.specification import Specification


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    cann = tmp_path / "toolkit"
    info = cann / "aarch64-linux" / "ascend_toolkit_install.info"
    info.parent.mkdir(parents=True)
    info.write_text("toolkit build A")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann))
    monkeypatch.setattr(compiler.importlib.metadata, "version", lambda name: f"test-{name}")
    root = tmp_path / "bundle"
    root.mkdir()
    source = Path(compiler.__file__).parent

    def library(name):
        path = root / f"{name}.so"
        path.write_bytes(name.encode())
        return {"path": path.name, "sha256": compiler.digest(path), "inputs": [], "outputs": [], "scalars": []}

    manifest = {
        "format": compiler.BUNDLE_FORMAT,
        "specialization": Specification().to_dict(),
        "abi": {p: f"test-{p}" for p in ("torch", "torch-npu")},
        "toolchain": {"cann_root": str(cann), "cann_fingerprint": compiler.digest(info)},
        "bridge": library("bridge"),
        "entries": {name: library(name) for name in compiler.BUNDLE_ENTRIES},
        "runtime_sources": {name: compiler.digest(source / name) for name in compiler.RUNTIME_SOURCES},
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    (root / "manifest.sha256").write_text(compiler.digest(manifest_path))
    return root, info


def test_matching_bundle_specification(bundle):
    root, _ = bundle
    assert compiler.load_specification(str(root)) == Specification()


@pytest.mark.parametrize(
    "name", ["manifest.json", "manifest.sha256", "bridge.so", "prepare.so", "ho_core.so", "ho_norm.so"]
)
def test_corruption_prevents_native_load(bundle, monkeypatch, name):
    root, _ = bundle
    loader = Mock()
    monkeypatch.setattr(compiler.torch.ops, "load_library", loader)
    (root / name).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Invalid ChunkGDN artifact"):
        compiler.load_artifacts(root)
    loader.assert_not_called()


@pytest.mark.parametrize("change", ["torch", "torch-npu", "cann_root", "cann_fingerprint", "runtime_source"])
def test_environment_drift_prevents_native_load(bundle, monkeypatch, change):
    root, info = bundle
    loader = Mock()
    monkeypatch.setattr(compiler.torch.ops, "load_library", loader)
    if change in ("torch", "torch-npu"):
        monkeypatch.setattr(
            compiler.importlib.metadata, "version", lambda p: "different" if p == change else f"test-{p}"
        )
    elif change == "cann_root":
        monkeypatch.setenv("ASCEND_HOME_PATH", str(info.parent))
    elif change == "cann_fingerprint":
        info.write_text("toolkit build B")
    else:
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["runtime_sources"]["runtime.py"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        (root / "manifest.sha256").write_text(compiler.digest(manifest_path))
    with pytest.raises((RuntimeError, ValueError), match="rebuild|Rebuild|Invalid ChunkGDN"):
        compiler.load_artifacts(root)
    loader.assert_not_called()
