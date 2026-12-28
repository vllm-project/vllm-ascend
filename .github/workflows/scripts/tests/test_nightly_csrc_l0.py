# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import nightly_csrc_l0 as l0
import pytest
from csrc_hash import tracked_csrc_hash

ENGINE = Path(__file__).resolve().parents[4] / "csrc/scripts/build_cache.py"


def test_empty_index_is_only_allowed_for_l1(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    with pytest.raises(ValueError, match="No tracked"):
        tracked_csrc_hash(tmp_path)
    assert tracked_csrc_hash(tmp_path, allow_empty=True) == "adhoc"


@pytest.fixture
def checkouts(tmp_path, monkeypatch):
    # Use the real snapshot-key CLI and Git index. Substitute only the CANN
    # environment and the installed wheels on CPU developer machines.
    keys = l0.snapshot_keys
    monkeypatch.setattr(
        l0, "snapshot_keys", lambda engine, arch, soc, _, *args: keys(engine, arch, soc, "cann:ci", *args)
    )
    monkeypatch.setattr(
        l0.importlib.metadata, "distribution", lambda name: SimpleNamespace(version="1", read_text=lambda _: name)
    )
    monkeypatch.setenv("SOC_VERSION", "ascend910_9391")
    source = tmp_path / "source"
    image = tmp_path / "image"
    engine = source / "csrc/scripts/build_cache.py"
    engine.parent.mkdir(parents=True)
    shutil.copyfile(ENGINE, engine)
    package = source / "vllm_ascend"
    (package / "_cann_ops_custom").mkdir(parents=True)
    (package / "_cann_ops_custom/.gitkeep").touch()
    (package / "__init__.py").write_text("PR = True")
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    shutil.copytree(source, image)
    monkeypatch.setattr(l0, "ROOT", image)
    native = image / "vllm_ascend"
    lib = native / "_cann_ops_custom/vendors/custom_transformer/op_api/lib"
    lib.mkdir(parents=True)
    (lib / "libcust_opapi.so").write_bytes(b"ops")
    (native / "libvllm_ascend_kernels.so").write_bytes(b"kernels")
    (native / "vllm_ascend_C.so").write_bytes(b"extension")
    return source, image


@pytest.mark.parametrize("bundle", [False, True], ids=["image", "cpu-artifact"])
def test_handoff_loads_native_code_and_keeps_pr_python(checkouts, tmp_path, monkeypatch, bundle):
    source, image = checkouts
    native = image / "vllm_ascend"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", native / "vllm_ascend_C.so"],
        input=b"int answer(void) { return 42; }",
        check=True,
    )
    (native / "__init__.py").write_text("PR = False")
    archive = tmp_path / "csrc.tar" if bundle else None
    l0.record(image, archive)
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    argv = ["l0", "restore", "--source", str(source), "--soc", "a3-560t"]
    if bundle:
        shutil.rmtree(image)
        argv += ["--archive", str(archive)]
    monkeypatch.setattr(sys, "argv", argv)
    l0.main()
    assert output.read_text() == "hit=true\n"
    assert ctypes.CDLL(str(source / "vllm_ascend/vllm_ascend_C.so")).answer() == 42
    assert (source / "vllm_ascend/__init__.py").read_text() == "PR = True"


@pytest.mark.parametrize(
    "change", ["source", "soc", "abi", "flags", "damaged", "missing", "opapi", "link", "archive", "old-image"]
)
def test_miss_leaves_checkout_clean(checkouts, tmp_path, monkeypatch, change):
    source, image = checkouts
    l0.record(image)
    argv = ["l0", "restore", "--source", str(source), "--soc", "a3"]
    native = image / "vllm_ascend"
    if change == "source":
        (source / "setup.py").write_text("# changed")
        subprocess.run(["git", "add", "setup.py"], cwd=source, check=True)
    elif change == "soc":
        argv[-1] = "a2"
    elif change == "abi":
        monkeypatch.setattr(l0.sysconfig, "get_config_var", lambda _: "other-abi")
    elif change == "flags":
        monkeypatch.setenv("CXX_COMPILER", "/different/compiler")
    elif change == "opapi":
        next(native.rglob("libcust_opapi.so")).rename(native / "unrelated.so")
    elif change == "damaged":
        (native / "vllm_ascend_C.so").write_bytes(b"bad")
    elif change == "missing":
        (native / "libvllm_ascend_kernels.so").unlink()
    elif change == "link":
        (native / "_cann_ops_custom/link").symlink_to(source)
    elif change == "archive":
        (tmp_path / "bad.tar").write_bytes(b"partial")
        argv += ["--archive", str(tmp_path / "bad.tar")]
    else:
        (image / l0.MANIFEST).unlink()
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", argv)
    l0.main()
    assert not output.exists()
    assert not list((source / "vllm_ascend").rglob("*.so"))
    assert (source / "vllm_ascend/_cann_ops_custom/.gitkeep").is_file()


def test_a5_does_not_require_direct_kernels(checkouts, monkeypatch):
    source, image = checkouts
    monkeypatch.setenv("SOC_VERSION", "ascend950dt_9582")
    (image / "vllm_ascend/libvllm_ascend_kernels.so").unlink()
    l0.record(image)
    l0.restore(image, source, l0.identity(source, "a5"))
    assert (source / "vllm_ascend/vllm_ascend_C.so").is_file()


def test_partial_install_rolls_back(checkouts, monkeypatch):
    source, image = checkouts
    l0.record(image)
    rename = Path.rename
    installed = []

    def fail_second_file(path, target):
        if target.parent == source / "vllm_ascend" and path.name != "placeholder":
            installed.append(target)
            if len(installed) == 2:
                raise OSError("out of space")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_second_file)
    with pytest.raises(OSError, match="out of space"):
        l0.restore(image, source, l0.identity(source, "a3"))
    assert not list((source / "vllm_ascend").rglob("*.so"))
    assert (source / "vllm_ascend/_cann_ops_custom/.gitkeep").is_file()
