# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import nightly_csrc_l0 as l0
import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
ENGINE = REPO / "csrc/scripts/build_cache.py"
ACTIONS = REPO / ".github/actions"


def test_empty_index_cannot_hit(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    with pytest.raises(ValueError, match="No tracked"):
        l0.source_prefix(tmp_path, "a3")


@pytest.fixture
def checkouts(tmp_path, monkeypatch):
    # Use the real snapshot-key CLI and Git index. Substitute only the CANN
    # environment and the installed wheels on CPU developer machines.
    prefix = l0.source_prefix
    monkeypatch.setattr(l0, "source_prefix", lambda source, soc: prefix(source, soc, "cann:ci"))
    monkeypatch.setattr(l0, "distribution", lambda name: SimpleNamespace(version="1", read_text=lambda _: name))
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


def restore_pr(source, monkeypatch, soc="a3"):
    output = source.parent / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(sys, "argv", ["l0", "restore", "--source", str(source), "--soc", soc])
    l0.main()
    return output.read_text() if output.exists() else ""


def test_handoff_loads_native_code_and_keeps_pr_python(checkouts, monkeypatch):
    source, image = checkouts
    native = image / "vllm_ascend"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", native / "vllm_ascend_C.so"],
        input=b"int answer(void) { return 42; }",
        check=True,
    )
    (native / "__init__.py").write_text("PR = False")
    l0.record(image)
    assert restore_pr(source, monkeypatch, "a3-560t") == "hit=true\n"
    assert ctypes.CDLL(str(source / "vllm_ascend/vllm_ascend_C.so")).answer() == 42
    assert (source / "vllm_ascend/__init__.py").read_text() == "PR = True"


@pytest.mark.parametrize(
    "change", ["source", "soc", "abi", "flags", "damaged", "missing", "opapi", "link", "manifest", "old-image"]
)
def test_miss_leaves_checkout_clean(checkouts, monkeypatch, change):
    source, image = checkouts
    l0.record(image)
    native = image / "vllm_ascend"
    if change == "source":
        (source / "setup.py").write_text("# changed")
        subprocess.run(["git", "add", "setup.py"], cwd=source, check=True)
    elif change == "abi":
        monkeypatch.setattr(l0.sysconfig, "get_config_var", lambda _: "other-abi")
    elif change == "flags":
        monkeypatch.setenv("CXX_COMPILER", "/different/compiler")
    elif change == "opapi":
        next(native.rglob("libcust_opapi.so")).rename(native / "unrelated.so")
    elif change == "damaged":
        (native / "vllm_ascend_C.so").write_bytes(b"bad")
        (native / "_cann_ops_custom").chmod(0o555)
    elif change == "missing":
        (native / "libvllm_ascend_kernels.so").unlink()
    elif change == "link":
        (native / "_cann_ops_custom/link").symlink_to(source)
    elif change == "manifest":
        (image / l0.MANIFEST).write_text("{")
    elif change == "old-image":
        (image / l0.MANIFEST).unlink()
    assert not restore_pr(source, monkeypatch, "a2" if change == "soc" else "a3")
    assert not list(source.glob("tmp*"))
    assert not list((source / "vllm_ascend").rglob("*.so"))
    assert (source / "vllm_ascend/_cann_ops_custom/.gitkeep").is_file()


@pytest.mark.parametrize("soc", ["ascend950dt_9582", "Ascend950DT_9582"])
def test_a5_does_not_require_direct_kernels(checkouts, monkeypatch, soc):
    source, image = checkouts
    monkeypatch.setenv("SOC_VERSION", soc)
    (image / "vllm_ascend/libvllm_ascend_kernels.so").unlink()
    l0.record(image)
    l0.restore(source, "a5")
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
        l0.restore(source, "a3")
    assert not list((source / "vllm_ascend").rglob("*.so"))
    assert (source / "vllm_ascend/_cann_ops_custom/.gitkeep").is_file()


def run_installer_step(name, workspace, prelude):
    steps = {
        step["name"]: step["run"]
        for path in ACTIONS.glob("*-nightly-source/action.yaml")
        for step in yaml.safe_load(path.read_text())["runs"]["steps"]
        if "run" in step
    }
    script = steps[name].replace("/vllm-workspace/vllm-ascend", '"$IMAGE_DIR"')
    script = script.replace("/vllm-workspace/nightly-l1.", "./nightly-l1.")
    return subprocess.run(["bash", "-ec", prelude + "\n" + script], cwd=workspace, capture_output=True, text=True)


def test_runtime_requirements_keep_nested_paths(tmp_path):
    (tmp_path / "requirements.txt").write_text("torch==1\n-r extra.txt\n")
    (tmp_path / "extra.txt").touch()
    prelude = """
        pip() { :; }
        uv() {
          [[ "$4" == requirements-nightly.txt ]] && return 0
          [[ "$(cat "$4")" == "-r extra.txt" && -f "$(dirname "$4")/extra.txt" ]]
        }
    """
    result = run_installer_step("Install nightly dependencies", tmp_path, prelude)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.glob(".requirements-runtime.*"))
    (tmp_path / "requirements.txt").unlink()
    assert run_installer_step("Install nightly dependencies", tmp_path, prelude).returncode != 0


@pytest.mark.parametrize(
    "hit,obs,expected",
    [
        ("true", "skipped", ["0"]),
        ("false", "skipped", ["unset"]),
        ("false", "restored", ["Nightly L1 source: OBS", "unset"]),
        ("false", "failure", ["::warning::Nightly L1 restore from OBS failed", "unset"]),
    ],
)
def test_checkout_replacement(tmp_path, hit, obs, expected):
    dest = tmp_path / "image"
    dest.mkdir()
    inode = dest.stat().st_ino
    (dest / ".stale").touch()
    marker = tmp_path / "csrc/build_cache/.updated"
    marker.parent.mkdir(parents=True)
    marker.touch()
    src = tmp_path / "temp-vllm-ascend"
    src.mkdir()
    (src / "setup.py").touch()
    (src / ".git").mkdir()
    prelude = """
        pip() { :; }
        git() { :; }
        uv() { echo "${COMPILE_CUSTOM_KERNELS-unset}"; }
        unset COMPILE_CUSTOM_KERNELS
    """
    step = "Install the requested checkout"
    rejected = run_installer_step(step, tmp_path, prelude + "IMAGE_DIR=$PWD")
    assert rejected.returncode != 0 and (src / "setup.py").is_file()
    result = run_installer_step(step, tmp_path, prelude + f"IMAGE_DIR=$PWD/image L0_HIT={hit} OBS_RESULT={obs}")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == expected
    assert marker.exists() == (obs != "restored")
    assert dest.stat().st_ino == inode
    assert sorted(p.name for p in dest.iterdir()) == [".git", "setup.py"]


def test_image_l1_survives_checkout_replacement(tmp_path):
    step = "Stage incremental cache from the Nightly image"
    prelude = "IMAGE_DIR=$PWD/image GITHUB_ENV=$PWD/env GITHUB_OUTPUT=$PWD/out"
    cache = tmp_path / "image/csrc/build_cache"
    cache.mkdir(parents=True)
    assert run_installer_step(step, tmp_path, prelude).returncode == 0
    assert not (tmp_path / "out").exists()
    (cache / ".updated").touch()
    (cache / "manifest.json").write_text("{}")
    (cache / "protoc").symlink_to("protoc.bin")
    (cache / "protoc.bin").write_bytes(b"cached")
    result = run_installer_step(step, tmp_path, prelude)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out").read_text() == "staged=true\n"
    env = dict(line.split("=", 1) for line in (tmp_path / "env").read_text().splitlines())
    staged = tmp_path / env["VLLM_ASCEND_BUILD_CACHE_DIR"]
    assert not cache.exists()
    shutil.rmtree(tmp_path / "image")
    assert (staged / "protoc").is_symlink() and (staged / "protoc").read_bytes() == b"cached"
    assert not (staged / ".updated").exists()


def test_obs_restore_is_a_job_step_in_each_container():
    shared = yaml.safe_load((ACTIONS / "csrc-l1-restore/action.yaml").read_text())
    restore = next(step for step in shared["runs"]["steps"] if step.get("id") == "restore")
    for suffix in ("", "_560t", "_models"):
        workflow = REPO / f".github/workflows/_e2e_nightly_single_node{suffix}.yaml"
        jobs = yaml.safe_load(workflow.read_text())["jobs"]
        steps = [step for job in jobs.values() for step in job.get("steps", [])]
        [obs] = [step for step in steps if step.get("uses") == restore["uses"]]
        assert obs["env"] == restore["env"]
        assert obs["with"]["path"] == "csrc/build_cache"
        assert obs["if"] == "steps.source.outputs.obs-key != ''"


def test_l1_report_distinguishes_snapshot_from_unit_hits(tmp_path):
    events = [("custom_operator", status) for status in ("HIT", "MISS", "SAVED")]
    events.append(("third_party", "HIT"))
    (tmp_path / "events").write_text(
        "".join(json.dumps(dict(event="cache_result", domain=d, status=s)) + "\n" for d, s in events)
    )
    result = run_installer_step(
        "Report Nightly L1 reuse", tmp_path, "export VLLM_ASCEND_BUILD_CACHE_EVENT_LOG=$PWD/events"
    )
    assert result.returncode == 0, result.stderr
    assert "custom_operator HIT=1 MISS=1" in result.stdout
    assert "third_party HIT=1 MISS=0" in result.stdout
