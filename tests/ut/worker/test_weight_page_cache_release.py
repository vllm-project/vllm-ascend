# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker integration of vLLM's --release-weight-page-cache option."""

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.model_executor.model_loader import weight_utils
from vllm.v1.worker import gpu_worker as vllm_gpu_worker

from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.worker import NPUWorker

requires_release_helper = pytest.mark.skipif(
    not hasattr(weight_utils, "release_checkpoint_page_cache"),
    reason="the installed vLLM does not have --release-weight-page-cache",
)


def _make_worker(*, release_weight_page_cache=False, load_config=None):
    worker = NPUWorker.__new__(NPUWorker)
    if load_config is None:
        load_config = SimpleNamespace(release_weight_page_cache=release_weight_page_cache)
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False),
        load_config=load_config,
        weight_transfer_config=None,
    )
    worker.model_runner = MagicMock()
    worker.model_runner.extensible_kv_cache = None
    worker._kv_cache_reclaimable = False
    worker.worker_sentinel = None
    return worker


def _patch_load_model_env(monkeypatch, events, *, patch_release=True, barrier=None):
    @contextmanager
    def current_config(_config):
        events.append("config_enter")
        yield
        events.append("config_exit")

    monkeypatch.setattr(worker_module, "set_current_vllm_config", current_config)
    monkeypatch.setattr(worker_module, "shared_expert_tp_enable", lambda: False)
    monkeypatch.setattr(worker_module, "has_ec_transfer", lambda: False)
    if barrier is None:
        barrier = lambda: events.append("barrier")
    monkeypatch.setattr(
        worker_module,
        "get_world_group",
        lambda: SimpleNamespace(barrier=barrier),
    )
    if patch_release:
        _patch_release_helper(monkeypatch, lambda: events.append("release"))


def _patch_release_helper(monkeypatch, fn):
    # load_model imports the helper lazily from weight_utils, while
    # GPUWorker.reload_weights uses its module-level import.
    monkeypatch.setattr(weight_utils, "release_checkpoint_page_cache", fn, raising=False)
    monkeypatch.setattr(vllm_gpu_worker, "release_checkpoint_page_cache", fn, raising=False)


def _patch_reload_refresh(monkeypatch, events=None):
    if events is None:
        monkeypatch.setattr(NPUWorker, "_refresh_after_weight_update", lambda self: None)
    else:
        monkeypatch.setattr(
            NPUWorker,
            "_refresh_after_weight_update",
            lambda self: events.append("refresh"),
        )


@requires_release_helper
def test_load_model_releases_once_after_barrier_and_both_models(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=True)
    _patch_load_model_env(monkeypatch, events)

    def load_model(**_kwargs):
        # model_runner.load_model loads the target and its speculator/drafter.
        events.append("target")
        events.append("drafter")

    worker.model_runner.load_model.side_effect = load_model

    worker.load_model()

    assert events == ["config_enter", "target", "drafter", "config_exit", "barrier", "release"]
    assert worker.model_runner.load_model.call_count == 1


def test_load_model_option_off_does_no_io_or_barrier(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=False)
    _patch_load_model_env(monkeypatch, events)
    worker.model_runner.load_model.side_effect = lambda **_kwargs: events.append("load")

    worker.load_model()

    assert events == ["config_enter", "load", "config_exit"]


@requires_release_helper
def test_load_model_dummy_weights_skip_barrier_and_release(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=True)
    _patch_load_model_env(monkeypatch, events)
    worker.model_runner.load_model.side_effect = lambda **kwargs: events.append(
        f"load_dummy={kwargs['load_dummy_weights']}"
    )

    worker.load_model(load_dummy_weights=True)

    assert events == ["config_enter", "load_dummy=True", "config_exit"]


@pytest.mark.skipif(
    hasattr(weight_utils, "release_checkpoint_page_cache"),
    reason="v0.35.0 compatibility lane; on main reload release is delegated to upstream vLLM",
)
def test_option_absent_is_noop_for_load_and_reload(monkeypatch):
    """The v0.35.0 lane has neither the LoadConfig field nor the helper."""
    events: list[str] = []
    worker = _make_worker(load_config=SimpleNamespace())
    _patch_load_model_env(monkeypatch, events, patch_release=False)
    monkeypatch.delattr(weight_utils, "release_checkpoint_page_cache", raising=False)
    worker.model_runner.load_model.side_effect = lambda **_kwargs: events.append("load")

    worker.load_model()

    assert events == ["config_enter", "load", "config_exit"]

    events.clear()
    _patch_reload_refresh(monkeypatch, events)
    worker.model_runner.reload_weights.side_effect = lambda *_args, **_kwargs: events.append("reload")
    worker.reload_weights()

    assert events == ["reload", "refresh"]


@requires_release_helper
@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs Linux posix_fadvise")
def test_load_model_releases_recorded_target_and_draft_files_once(tmp_path, monkeypatch):
    target_files = []
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        path = target_dir / name
        path.write_bytes(b"weights")
        target_files.append(str(path))

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    draft_file = draft_dir / "draft.safetensors"
    draft_file.write_bytes(b"weights")

    advised_inodes: list[int] = []

    def fadvise(fd, offset, length, advice):
        assert (offset, length, advice) == (0, 0, os.POSIX_FADV_DONTNEED)
        advised_inodes.append(os.fstat(fd).st_ino)

    monkeypatch.setattr(os, "posix_fadvise", fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(weight_utils, "_checkpoint_files", {})

    events: list[str] = []

    def barrier():
        events.append("barrier")
        assert advised_inodes == []

    worker = _make_worker(release_weight_page_cache=True)
    _patch_load_model_env(monkeypatch, events, patch_release=False, barrier=barrier)

    def load_model(**_kwargs):
        events.append("load")
        # The target loader and an MTP drafter read the same shards; a
        # separate draft checkpoint directory adds its own files.
        weight_utils.record_checkpoint_files(target_files)
        weight_utils.record_checkpoint_files(target_files)
        weight_utils.record_checkpoint_files([str(draft_file)])

    worker.model_runner.load_model.side_effect = load_model

    worker.load_model()

    assert events == ["config_enter", "load", "config_exit", "barrier"]
    assert advised_inodes == [os.stat(path).st_ino for path in [*target_files, str(draft_file)]]
    assert weight_utils._checkpoint_files == {}


@requires_release_helper
def test_reload_weights_releases_without_barrier_and_keeps_refreshes(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=True)
    worker.model_runner.reload_weights.side_effect = lambda *_args, **_kwargs: events.append("reload")
    _patch_reload_refresh(monkeypatch, events)
    barrier = MagicMock()
    monkeypatch.setattr(
        worker_module,
        "get_world_group",
        lambda: SimpleNamespace(barrier=barrier),
    )
    _patch_release_helper(monkeypatch, lambda: events.append("release"))

    worker.reload_weights(is_checkpoint_format=False)

    assert events == ["reload", "release", "refresh"]
    barrier.assert_not_called()


@requires_release_helper
def test_reload_weights_option_off_keeps_refreshes_without_release(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=False)
    worker.model_runner.reload_weights.side_effect = lambda *_args, **_kwargs: events.append("reload")
    _patch_reload_refresh(monkeypatch, events)
    _patch_release_helper(monkeypatch, lambda: events.append("release"))

    worker.reload_weights()

    assert events == ["reload", "refresh"]


@requires_release_helper
def test_failed_reload_does_not_release(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=True)
    worker.model_runner.reload_weights.side_effect = RuntimeError("reload failed")
    _patch_reload_refresh(monkeypatch, events)
    _patch_release_helper(monkeypatch, lambda: events.append("release"))

    with pytest.raises(RuntimeError, match="reload failed"):
        worker.reload_weights()

    assert events == []


@requires_release_helper
@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs Linux posix_fadvise")
def test_failed_disk_reload_discards_new_checkpoint_records(tmp_path, monkeypatch):
    stale = tmp_path / "stale.safetensors"
    stale.write_bytes(b"weights")
    newly_recorded = tmp_path / "new.safetensors"
    newly_recorded.write_bytes(b"weights")
    monkeypatch.setattr(weight_utils, "_checkpoint_files", {str(stale): None})
    advised_inodes: list[int] = []

    def fadvise(fd, offset, length, advice):
        assert (offset, length, advice) == (0, 0, os.POSIX_FADV_DONTNEED)
        advised_inodes.append(os.fstat(fd).st_ino)

    monkeypatch.setattr(os, "posix_fadvise", fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    _patch_reload_refresh(monkeypatch)
    worker = _make_worker(release_weight_page_cache=True)

    def failed_disk_reload(*_args, **_kwargs):
        weight_utils.record_checkpoint_files([str(newly_recorded)])
        raise RuntimeError("disk reload failed")

    worker.model_runner.reload_weights.side_effect = failed_disk_reload

    with pytest.raises(RuntimeError, match="disk reload failed"):
        worker.reload_weights()

    assert set(weight_utils._checkpoint_files) == {str(stale)}

    # A later successful in-memory reload must not release the failed attempt's file.
    worker.model_runner.reload_weights.side_effect = None
    worker.reload_weights(is_checkpoint_format=False)

    assert advised_inodes == [os.stat(stale).st_ino]
    assert weight_utils._checkpoint_files == {}


@requires_release_helper
@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs Linux posix_fadvise")
def test_reload_release_is_noop_without_recorded_files(monkeypatch):
    events: list[str] = []
    worker = _make_worker(release_weight_page_cache=True)
    monkeypatch.setattr(weight_utils, "_checkpoint_files", {})
    fadvise = MagicMock()
    monkeypatch.setattr(os, "posix_fadvise", fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    _patch_reload_refresh(monkeypatch, events)
    barrier = MagicMock()
    monkeypatch.setattr(
        worker_module,
        "get_world_group",
        lambda: SimpleNamespace(barrier=barrier),
    )

    worker.reload_weights()

    fadvise.assert_not_called()
    barrier.assert_not_called()
    assert events == ["refresh"]


@requires_release_helper
@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs Linux posix_fadvise")
def test_reload_releases_recorded_disk_files_without_barrier(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    advised_inodes: list[int] = []

    def fadvise(fd, offset, length, advice):
        assert (offset, length, advice) == (0, 0, os.POSIX_FADV_DONTNEED)
        advised_inodes.append(os.fstat(fd).st_ino)

    monkeypatch.setattr(weight_utils, "_checkpoint_files", {str(path): None})
    monkeypatch.setattr(os, "posix_fadvise", fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    _patch_reload_refresh(monkeypatch)
    barrier = MagicMock()
    monkeypatch.setattr(
        worker_module,
        "get_world_group",
        lambda: SimpleNamespace(barrier=barrier),
    )
    worker = _make_worker(release_weight_page_cache=True)

    worker.reload_weights()

    assert advised_inodes == [os.stat(path).st_ino]
    assert weight_utils._checkpoint_files == {}
    barrier.assert_not_called()


@requires_release_helper
def test_reload_release_skips_missing_and_failing_files(tmp_path, monkeypatch):
    missing = tmp_path / "missing.safetensors"
    failing = tmp_path / "failing.safetensors"
    failing.write_bytes(b"weights")
    remaining = tmp_path / "remaining.safetensors"
    remaining.write_bytes(b"weights")
    monkeypatch.setattr(
        weight_utils,
        "_checkpoint_files",
        {str(missing): None, str(failing): None, str(remaining): None},
    )
    attempted_inodes: list[int] = []
    failing_inode = os.stat(failing).st_ino

    def fadvise(fd, offset, length, advice):
        assert (offset, length, advice) == (0, 0, os.POSIX_FADV_DONTNEED)
        inode = os.fstat(fd).st_ino
        attempted_inodes.append(inode)
        if inode == failing_inode:
            raise OSError("fadvise failed")

    monkeypatch.setattr(os, "posix_fadvise", fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    _patch_reload_refresh(monkeypatch)
    worker = _make_worker(release_weight_page_cache=True)

    worker.reload_weights()

    assert attempted_inodes == [failing_inode, os.stat(remaining).st_ino]
    assert weight_utils._checkpoint_files == {}


@requires_release_helper
def test_reload_release_is_noop_without_posix_fadvise(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    monkeypatch.setattr(weight_utils, "_checkpoint_files", {str(path): None})
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    _patch_reload_refresh(monkeypatch)
    worker = _make_worker(release_weight_page_cache=True)

    worker.reload_weights()

    assert weight_utils._checkpoint_files == {}
