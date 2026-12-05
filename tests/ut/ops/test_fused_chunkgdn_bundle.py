# SPDX-License-Identifier: Apache-2.0
"""Verify bundle and environment failures occur before loading any native code."""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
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


def test_discovery_distinguishes_missing_corrupt_and_misplaced_bundles(bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(compiler.envs, "VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    args = (8, 24, "sigmoid")
    root = compiler.bundle_directory(*args)
    assert compiler.find_bundle(*args) is None
    root.mkdir(parents=True)
    with pytest.raises(ValueError, match="Missing ChunkGDN manifest"):
        compiler.find_bundle(*args)
    shutil.copytree(bundle[0], root, dirs_exist_ok=True)
    assert compiler.find_bundle(*args) == root
    misplaced = compiler.bundle_directory(8, 24, "silu")
    shutil.copytree(root, misplaced)
    with pytest.raises(ValueError, match="specialization does not match"):
        compiler.find_bundle(8, 24, "silu")


def test_loading_two_bundles_shares_native_bridge(bundle, tmp_path, monkeypatch):
    first = bundle[0]
    second = tmp_path / "second"
    shutil.copytree(first, second)
    namespace = SimpleNamespace()
    handles = iter(range(6))
    load = Mock(side_effect=lambda path: setattr(namespace, "load_kernel", lambda *args: next(handles)))
    monkeypatch.setattr(compiler.torch.ops, "load_library", load)
    monkeypatch.setattr(compiler.torch.ops, "ascend_tilelang_gdn", namespace)
    _, h1 = compiler.load_artifacts(first)
    _, h2 = compiler.load_artifacts(second)
    assert set(h1.values()) | set(h2.values()) == set(range(6))
    load.assert_called_once_with(str(first / "bridge.so"))


def test_offline_default_installs_all_models_and_preserves_single_bundle_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(compiler.envs, "VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "-1")
    build_bridge = Mock(return_value=Path("bridge.so"))
    monkeypatch.setattr(compiler, "_build_bridge", build_bridge)

    def build(spec, root, bridge):
        # No partially constructed default bundle is visible to a concurrent worker.
        if spec.max_tokens == 16384:
            assert compiler.find_bundle(spec.key_heads, spec.value_heads, spec.activation) is None
        (root / "spec.json").write_text(json.dumps(spec.to_dict()))

    monkeypatch.setattr(compiler, "_build_bundle", build)
    monkeypatch.setattr(
        compiler, "load_specification", lambda root: Specification(**json.loads((root / "spec.json").read_text()))
    )
    monkeypatch.setattr(sys, "argv", ["compiler"])
    compiler.main()
    monkeypatch.setattr(sys, "argv", ["compiler", "--all"])
    compiler.main()
    build_bridge.assert_called_once()
    for hk in (2, 4, 8, 16):
        for ratio, activation in ((2, "silu"), (3, "silu"), (4, "silu"), (3, "sigmoid")):
            root = compiler.find_bundle(hk, hk * ratio, activation)
            spec = compiler.load_specification(root)
            assert (spec.max_tokens, spec.max_chunks) == (16384, 384)
    output = tmp_path / "standalone"
    monkeypatch.setattr(sys, "argv", ["compiler", "--output", str(output)])
    compiler.main()
    assert compiler.load_specification(output) == Specification()
    with pytest.raises(ValueError, match="empty output directory"):
        compiler.main()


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
