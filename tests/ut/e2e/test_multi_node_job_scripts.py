# SPDX-License-Identifier: Apache-2.0
"""Check multi-node nightly pod setup and script staging."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Template

REPO = Path(__file__).resolve().parents[3]
MULTI_NODE = Path("tests/e2e/common/multi_node")


def _load_leader_worker_set(manifest):
    matches = [
        doc for doc in yaml.safe_load_all(manifest) if isinstance(doc, dict) and doc.get("kind") == "LeaderWorkerSet"
    ]
    assert len(matches) == 1, f"Expected one LeaderWorkerSet, found {len(matches)}"
    return matches[0]


@pytest.mark.parametrize(
    "is_pr,ref,enabled,use_squid",
    [
        ("true", "", "true", True),
        ("false", "main", "true", True),
        ("false", "", "true", False),
        ("true", "", "false", False),
        ("false", "main", "false", False),
    ],
)
def test_squid_mounts_only_for_dependency_setup(is_pr, ref, enabled, use_squid):
    template = Template((REPO / MULTI_NODE / "lws.yaml.jinja2").read_text(encoding="utf-8"))
    manifest = template.render(
        is_pr_test=is_pr, vllm_ref=ref, squid_enabled=enabled, runner_no_proxy="internal", profile_env={}
    )
    lws = _load_leader_worker_set(manifest)
    for role in ("leaderTemplate", "workerTemplate"):
        pod = lws["spec"]["leaderWorkerTemplate"][role]["spec"]
        volumes = {v["name"]: v for v in pod["volumes"]}
        container = pod["containers"][0]
        mounts = {m["name"]: m for m in container["volumeMounts"]}
        env = {item["name"]: item["value"] for item in container["env"]}
        assert not {"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"}.intersection(env)
        assert env.get("SQUID_ENABLED") == ("true" if use_squid else None)
        assert env.get("SQUID_NO_PROXY") == ("internal" if use_squid else None)
        for name in ("squid-ca", "ca-bundle"):
            assert (name in volumes) == (name in mounts) == use_squid
        if use_squid:
            assert volumes["squid-ca"]["secret"]["optional"] is True
            assert mounts["squid-ca"]["readOnly"] is True


def _run_dependency_setup(tmp_path, checks, env, has_ca=True):
    # Load the setup helpers without sourcing the NPU runtime or invoking main.
    script = (REPO / MULTI_NODE / "run.sh").read_text(encoding="utf-8")
    setup = script[script.index("checkout_and_install_vllm() {") : script.index("show_triton_ascend_info() {")]
    setup = setup.replace("/etc/squid-ca/", "./").replace("/etc/ca-bundle/", "./")
    setup = setup.replace("/etc/ssl/certs/ca-certificates.crt", "system.pem")
    (tmp_path / "system.pem").write_text("system", encoding="utf-8")
    if has_ca:
        (tmp_path / "squid-ca.pem").write_text("squid", encoding="utf-8")
    return subprocess.run(["bash", "-euo", "pipefail", "-s"], input=(setup + checks).encode(), cwd=tmp_path, env=env)


@pytest.mark.parametrize(
    "enabled,has_ca,reachable", [(True, True, True), (True, False, True), (True, True, False), (False, True, True)]
)
def test_squid_environment_is_local_to_install(tmp_path, enabled, has_ca, reachable):
    checks = r"""
        export HTTP_PROXY=original NO_PROXY=original PIP_CERT=original
        IS_PR_TEST=true VLLM_REF="" SQUID_NO_PROXY=internal
        curl() { touch probed; [[ "$REACHABLE" == yes ]]; }
        check_and_config() { :; }
        checkout_src() { :; }
        install_vllm_ascend() { run_download mock_download; }
        mock_download() {
            touch installed
            if [[ "$EXPECT_SQUID" == yes ]]; then
                [[ "$HTTP_PROXY" == http://squid-cache.squid.svc.cluster.local:3128 ]] || return 1
                [[ "$NO_PROXY" == internal,* && "$no_proxy" == "$NO_PROXY" ]] || return 1
                [[ "$(cat "$PIP_CERT")" == $'system\nsquid' ]]
            else
                [[ "$HTTP_PROXY:$NO_PROXY:$PIP_CERT" == original:original:original ]]
            fi
        }
        install_aisbench() { :; }
        prepare_dependencies
        [[ "$HTTP_PROXY:$NO_PROXY:$PIP_CERT" == original:original:original ]]
    """
    env = dict(
        os.environ,
        SQUID_ENABLED=str(enabled).lower(),
        REACHABLE="yes" if reachable else "no",
        EXPECT_SQUID="yes" if enabled and has_ca and reachable else "no",
    )
    _run_dependency_setup(tmp_path, checks, env, has_ca).check_returncode()
    assert (tmp_path / "probed").exists() == (enabled and has_ca)
    assert (tmp_path / "installed").exists()


@pytest.mark.parametrize(
    "diagnostic,first_rc,retry_rc",
    [
        ("ERROR: ProxyError: tunnel connection failed", 1, 0),
        ("fatal: unable to access repository: Could not resolve proxy: squid", 128, 0),
        ("WARNING: Retrying after ReadTimeoutError\nERROR: No matching distribution found", 1, 0),
        ("ERROR: Connection reset by peer", 1, 7),
        ("fatal: CONNECT tunnel failed, response 503", 128, 128),
        ("ERROR: No matching distribution found", 1, None),
        ("WARNING: Retrying after ReadTimeoutError\nERROR: Failed building wheel", 1, None),
        ("Connection reset by peer", 143, None),
    ],
)
def test_squid_retries_only_network_failures(tmp_path, diagnostic, first_rc, retry_rc):
    checks = r"""
        export HTTP_PROXY=original PIP_CERT=original
        unset https_proxy GIT_SSL_CAINFO
        IS_PR_TEST=true SQUID_ENABLED=true VLLM_REF=""
        curl() { :; }
        check_and_config() { :; }
        checkout_src() { echo checkout >> attempts; }
        install_vllm_ascend() { run_download transfer wheel; }
        install_aisbench() { run_download transfer benchmark; }
        transfer() {
            if [[ "$HTTP_PROXY:$PIP_CERT" == original:original && ! -v https_proxy && ! -v GIT_SSL_CAINFO ]]; then
                echo "$1 original" >> attempts
                return "$RETRY_RC"
            fi
            echo "$1 squid" >> attempts
            echo "$DIAGNOSTIC" >&2
            return "$FIRST_RC"
        }
        prepare_dependencies
    """
    env = dict(os.environ, DIAGNOSTIC=diagnostic, FIRST_RC=str(first_rc), RETRY_RC=str(retry_rc or 0))
    result = _run_dependency_setup(tmp_path, checks, env)
    assert result.returncode == (first_rc if retry_rc is None else retry_rc)
    attempts = ["checkout", "wheel squid"]
    if retry_rc is not None:
        attempts.append("wheel original")
    if retry_rc == 0:
        attempts.append("benchmark original")
    assert (tmp_path / "attempts").read_text().splitlines() == attempts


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
        lws = _load_leader_worker_set(manifest)
        manifests.append((job, lws["spec"]["leaderWorkerTemplate"]))

    # Both jobs have staged different entrypoints before any of the pods start.
    for job, group in manifests:
        for role in ("leaderTemplate", "workerTemplate"):
            command = group[role]["spec"]["containers"][0]["command"]
            result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
            assert result.stdout.strip() == job
