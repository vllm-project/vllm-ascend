# SPDX-License-Identifier: Apache-2.0
"""A delayed nightly pod must start with the scripts staged by its own job."""

import os
import subprocess
from pathlib import Path

import yaml
from jinja2 import Template

REPO = Path(__file__).resolve().parents[3]
MULTI_NODE = Path("tests/e2e/common/multi_node")


def test_delayed_pods_use_their_jobs_scripts(tmp_path):
    workflow = yaml.safe_load((REPO / ".github/workflows/_e2e_nightly_multi_node.yaml").read_text(encoding="utf-8"))
    prepare = next(step["run"] for step in workflow["jobs"]["e2e"]["steps"] if step.get("id") == "prepare-scripts")
    prepare = prepare.replace("/root/.cache/tests", "./shared")
    prepare = prepare.replace("${{ startsWith(inputs.request_id, 'daily-') }}", "false")
    template = Template((REPO / MULTI_NODE / "lws.yaml.jinja2").read_text(encoding="utf-8"))

    for helper in (
        MULTI_NODE / "download_archive.sh",
        Path("tests/e2e/nightly/scripts/bisect_args.sh"),
        Path(".github/workflows/scripts/collect_download.py"),
    ):
        (tmp_path / helper).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / helper).write_bytes((REPO / helper).read_bytes())

    manifests = []
    for job in ("first", "second"):
        (tmp_path / MULTI_NODE / "run.sh").write_text(f"echo {job}\n", encoding="utf-8")
        output = f"{job}-output"
        subprocess.run(
            ["bash", "-ec", prepare],
            cwd=tmp_path,
            env={**os.environ, "GITHUB_OUTPUT": output, "GITHUB_RUN_ID": "123"},
            check=True,
        )
        outputs = dict(line.split("=", 1) for line in (tmp_path / output).read_text().splitlines())
        script_dir = tmp_path / outputs["script_dir"]
        staged_files = {path.name for path in script_dir.iterdir() if path.is_file()}
        assert {"run.sh", "download_archive.sh", "bisect_args.sh", "collect_download.py"} <= staged_files
        manifest = template.render(script_dir=outputs["script_dir"], profile_env={}, log_prefix="/logs")
        lws, _service = yaml.safe_load_all(manifest)
        manifests.append((job, lws["spec"]["leaderWorkerTemplate"]))

    # Both jobs have staged different entrypoints before any of the pods start.
    for job, group in manifests:
        for role in ("leaderTemplate", "workerTemplate"):
            command = group[role]["spec"]["containers"][0]["command"]
            result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
            assert result.stdout.strip() == job
