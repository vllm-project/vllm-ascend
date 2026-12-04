# Copyright (c) 2026 Huawei Technologies Co., Ltd.

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .build_cache_test_utils import ENGINE, build_cache_command, run_command

# Bound subprocess hangs without treating shared-runner throughput as lock time.
LOCK_TEST_PROCESS_TIMEOUT_SECONDS = 30


def _builder(tmp_path: Path) -> Path:
    path = tmp_path / "builder.py"
    path.write_text(
        """from pathlib import Path
import sys

output = Path(sys.argv[1])
counter = Path(sys.argv[2])
artifact = sys.argv[3]
output.mkdir(parents=True, exist_ok=True)
count = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(count + 1))
(output / artifact).write_text("artifact")
""",
        encoding="utf-8",
    )
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    (source / "kernel.cpp").write_text("int x = 1;\n", encoding="utf-8")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "kernel.cpp").write_text("int y = 1;\n", encoding="utf-8")
    return source, prepared


def _command(
    *,
    cache: Path,
    source: Path,
    prepared: Path,
    publish: Path,
    state: Path,
    stage: Path,
    builder: Path,
    counter: Path,
    action: str,
    artifact: str,
    recipe: str,
) -> list[str]:
    return build_cache_command(
        cache_root=cache,
        domain="custom_operator",
        unit="test_unit",
        output_dir=stage,
        environment_profile="ascendc",
        prepared_inputs=[prepared],
        recipe_values=[recipe],
        environment_values=["abi=test"],
        environment_tools=[sys.executable],
        soc="ascend910b",
        operator="test_operator",
        action=action,
        operator_source=source,
        publish_dir=publish,
        publish_state_dir=state,
        build_command=[
            sys.executable,
            str(builder),
            str(stage),
            str(counter),
            artifact,
        ],
    )


def _seed_one(tmp_path: Path):
    source, prepared = _inputs(tmp_path)
    builder = _builder(tmp_path)
    cache = tmp_path / "cache"
    publish = tmp_path / "publish"
    state = tmp_path / "state"
    stage = tmp_path / "stage"
    counter = tmp_path / "counter"
    command = _command(
        cache=cache,
        source=source,
        prepared=prepared,
        publish=publish,
        state=state,
        stage=stage,
        builder=builder,
        counter=counter,
        action="TestOperator-0",
        artifact="A.o",
        recipe="recipe=A",
    )
    first = run_command(command)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "[build-cache] MISS" in first.stdout
    assert counter.read_text() == "1"
    return source, prepared, builder, cache, publish, state, stage, counter, command


def _hold_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
    return stream


def _read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("lock_kind", ["entry", "publish", "action"])
def test_contended_lock_respects_deadline(tmp_path: Path, monkeypatch, lock_kind: str):
    spec = importlib.util.spec_from_file_location("build_cache_lock_deadline", ENGINE)
    assert spec is not None and spec.loader is not None
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)

    # Advance time deterministically while exercising a real contended flock.
    # Isolate the clock from pytest and other modules using the time module.
    clock = SimpleNamespace(
        monotonic=Mock(side_effect=[0.0, 0.0, 0.05, 0.10, 0.15, 0.20]),
        sleep=Mock(),
    )
    emit_event = Mock()
    monkeypatch.setattr(engine, "time", clock)
    monkeypatch.setattr(engine, "_emit_event", emit_event)

    lock_path = tmp_path / "contended.lock"
    lock = _hold_lock(lock_path)
    try:
        with lock_path.open("a+") as stream, pytest.raises(engine._LockTimeoutError) as error:
            engine._acquire_timed_lock(stream, lock_path, kind=lock_kind, timeout_seconds=0.2)
    finally:
        lock.close()

    assert error.value.kind == lock_kind
    assert error.value.path == lock_path
    assert error.value.waited_seconds == pytest.approx(0.2)
    assert clock.sleep.call_count == 4
    for call in clock.sleep.call_args_list:
        assert call.args[0] == pytest.approx(0.05)
    emit_event.assert_called_once_with("lock_timeout", lock=lock_kind, path=str(lock_path), waited_seconds=0.2)


def test_entry_lock_timeout_bypasses_cache(tmp_path: Path):
    _, _, _, cache, _, _, _, counter, command = _seed_one(tmp_path)
    manifest = next((cache / "custom_operator").rglob("manifest.json"))
    entry = manifest.parent
    lock_name = hashlib.sha256(str(entry).encode("utf-8")).hexdigest()
    lock_path = cache / "custom_operator" / ".locks" / f"{lock_name}.lock"
    event_log = tmp_path / "events.jsonl"
    lock = _hold_lock(lock_path)
    try:
        bypass = run_command(
            command,
            {
                "VLLM_ASCEND_BUILD_CACHE_EVENT_LOG": str(event_log),
                "VLLM_ASCEND_BUILD_CACHE_ENTRY_LOCK_TIMEOUT_SECONDS": "0.2",
            },
            timeout=LOCK_TEST_PROCESS_TIMEOUT_SECONDS,
        )
    finally:
        lock.close()

    assert bypass.returncode == 0, bypass.stdout + bypass.stderr
    assert "[build-cache] BYPASS" in bypass.stdout
    assert counter.read_text() == "2"
    events = _read_events(event_log)
    timeouts = [e for e in events if e["event"] == "lock_timeout" and e["lock"] == "entry"]
    assert len(timeouts) == 1
    assert timeouts[0]["path"] == str(lock_path)
    assert any(e["event"] == "cache_result" and e["status"] == "BYPASS" for e in events)


@pytest.mark.parametrize("lock_kind", ["publish", "action"])
def test_publication_lock_timeout_fails_fast(tmp_path: Path, lock_kind: str):
    _, _, _, _, _, state, _, counter, command = _seed_one(tmp_path)
    event_log = tmp_path / "events.jsonl"
    if lock_kind == "publish":
        lock_path = state / ".publish.lock"
    else:
        action_identity = "test_unit/TestOperator-0"
        action_hash = hashlib.sha256(action_identity.encode("utf-8")).hexdigest()
        lock_path = state / ".action_locks" / f"{action_hash}.lock"
    lock = _hold_lock(lock_path)
    try:
        failed = run_command(
            command,
            {
                "VLLM_ASCEND_BUILD_CACHE_EVENT_LOG": str(event_log),
                f"VLLM_ASCEND_BUILD_CACHE_{lock_kind.upper()}_LOCK_TIMEOUT_SECONDS": "0.2",
            },
            timeout=LOCK_TEST_PROCESS_TIMEOUT_SECONDS,
        )
    finally:
        lock.close()

    assert failed.returncode == 75, failed.stdout + failed.stderr
    assert f"[build-cache] ERROR lock timeout kind={lock_kind}" in failed.stdout
    assert counter.read_text() == "1"


def test_many_parallel_hits_complete_without_hang(tmp_path: Path):
    source, prepared = _inputs(tmp_path)
    builder = _builder(tmp_path)
    cache = tmp_path / "cache"
    publish = tmp_path / "publish"
    state = tmp_path / "state"
    commands: list[tuple[list[str], Path]] = []

    action_count = 32
    for index in range(action_count):
        counter = tmp_path / f"counter-{index}"
        command = _command(
            cache=cache,
            source=source,
            prepared=prepared,
            publish=publish,
            state=state,
            stage=tmp_path / "seed-stages" / str(index),
            builder=builder,
            counter=counter,
            action=f"TestOperator-{index}",
            artifact=f"{index}.o",
            recipe=f"recipe={index}",
        )
        seeded = run_command(command)
        assert seeded.returncode == 0, seeded.stdout + seeded.stderr
        commands.append((command, counter))

    # Recreate the disposable build-tree side of publication state. Only the
    # persistent content-addressed cache survives, matching a fresh CI runner.
    #
    # Keep the same logical stage paths for the HIT wave. The stage path is part
    # of the wrapped command and therefore participates in recipe_hash unless it
    # is normalized. The real CMake integration recreates the same relative
    # action-stage path in a fresh build tree, so changing "seed-stages" to
    # "hit-stages" here would incorrectly manufacture a cache MISS.
    import shutil

    shutil.rmtree(publish, ignore_errors=True)
    shutil.rmtree(state, ignore_errors=True)
    shutil.rmtree(tmp_path / "seed-stages", ignore_errors=True)

    # All 32 hits serialize publication. Allow contention on shared CI
    # runners; the dedicated lock-timeout tests above cover fail-fast behavior.
    lock_timeout_seconds = 30
    batch_timeout_seconds = 60
    env = os.environ.copy()
    env.update(
        {
            "VLLM_ASCEND_BUILD_CACHE_ACTION_LOCK_TIMEOUT_SECONDS": str(lock_timeout_seconds),
            "VLLM_ASCEND_BUILD_CACHE_PUBLISH_LOCK_TIMEOUT_SECONDS": str(lock_timeout_seconds),
        }
    )

    processes = []
    outputs = []
    deadline = time.monotonic() + batch_timeout_seconds
    try:
        for command, _ in commands:
            processes.append(
                subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )

        # Bound the whole wave, rather than giving each child a fresh timeout.
        for proc in processes:
            stdout, stderr = proc.communicate(timeout=max(0, deadline - time.monotonic()))
            outputs.append((proc.returncode, stdout, stderr))
    finally:
        # A timeout or spawn failure must not leave publishers running after
        # pytest starts cleaning up the temporary build tree.
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
        for proc in processes:
            proc.communicate()

    failures = [output for output in outputs if output[0] != 0]
    assert not failures, failures
    assert all("[build-cache] HIT" in stdout for _, stdout, _ in outputs)
    assert all(counter.read_text() == "1" for _, counter in commands)
    assert len(list(publish.glob("*.o"))) == action_count
