# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
ACTIONS = REPO / ".github/actions"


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


@pytest.mark.parametrize("obs", ["skipped", "restored", "success", "failure"])
def test_checkout_always_installs_pr_source(tmp_path, obs):
    dest = tmp_path / "image"
    dest.mkdir()
    inode = dest.stat().st_ino
    (dest / "old.so").touch()
    marker = tmp_path / "csrc/build_cache/.updated"
    marker.parent.mkdir(parents=True)
    marker.touch()
    src = tmp_path / "temp-vllm-ascend"
    src.mkdir()
    (src / "setup.py").touch()
    (src / ".git").mkdir()
    (src / "requirements.txt").write_text("torch==1\n-r extra.txt\n")
    (src / "extra.txt").touch()
    prelude = """
        pip() { :; }
        git() { :; }
        unset COMPILE_CUSTOM_KERNELS
        uv() {
          case "$*" in
            "pip install -r requirements-nightly.txt") return 0 ;;
            "pip install -r ./.requirements-runtime."*)
              [[ "$(cat "$4")" == "-r extra.txt" && -f "$(dirname "$4")/extra.txt" ]] ;;
            "pip install -e . --no-deps")
              [[ -f setup.py && -d .git && ! -e old.so && -z "$COMPILE_CUSTOM_KERNELS" ]]
              echo installed ;;
            *) return 1 ;;
          esac
        }
    """
    step = "Install the requested checkout"
    rejected = run_installer_step(step, tmp_path, prelude + "IMAGE_DIR=$PWD")
    assert rejected.returncode != 0 and (src / "setup.py").is_file()
    result = run_installer_step(step, tmp_path, prelude + f"IMAGE_DIR=$PWD/image OBS_RESULT={obs}")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "installed"
    assert ("Nightly L1 source: OBS" in result.stdout) == (obs == "restored")
    assert marker.exists() == (obs != "restored")
    assert dest.stat().st_ino == inode
    assert not list(dest.glob(".requirements-runtime.*"))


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
