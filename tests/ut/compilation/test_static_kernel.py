# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.compilation.static_kernel import (
    initialize_static_kernel_runtime,
    prepare_static_kernels,
)


def _install_fake_static_kernel_module(monkeypatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def _set_blacklist(ops):
        captured["blacklist"] = list(ops)

    def _compile_static_kernel(collect_fn, config):
        captured["config"] = dict(config)
        collect_fn()

    sk_mod: Any = ModuleType("npugraph_ex._acl_concrete_graph.static_kernel")
    sk_mod._set_static_kernel_blacklist = _set_blacklist
    sk_mod.compile_static_kernel = _compile_static_kernel
    sk_mod._use_process_isolation = True

    monkeypatch.setitem(sys.modules, "npugraph_ex", ModuleType("npugraph_ex"))
    monkeypatch.setitem(sys.modules, "npugraph_ex._acl_concrete_graph", ModuleType("npugraph_ex._acl_concrete_graph"))
    monkeypatch.setitem(sys.modules, "npugraph_ex._acl_concrete_graph.static_kernel", sk_mod)
    return captured


def _fake_vllm_config() -> Any:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            local_world_size=2,
            data_parallel_size_local=1,
            data_parallel_external_lb=False,
        ),
        speculative_config=None,
    )


def test_initialize_static_kernel_runtime_creates_ascend_cache_path(monkeypatch, tmp_path):
    captured = _install_fake_static_kernel_module(monkeypatch)
    cache_dir = tmp_path / "nested" / "ascend_cache"
    monkeypatch.setenv("ASCEND_CACHE_PATH", str(cache_dir))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)

    assert cache_dir.is_dir()
    assert "blacklist" in captured


@pytest.mark.parametrize("raw_value", [None, "", "   "])
def test_initialize_static_kernel_runtime_ignores_blank_ascend_cache_path(monkeypatch, tmp_path, raw_value):
    _install_fake_static_kernel_module(monkeypatch)
    monkeypatch.chdir(tmp_path)
    if raw_value is None:
        monkeypatch.delenv("ASCEND_CACHE_PATH", raising=False)
    else:
        monkeypatch.setenv("ASCEND_CACHE_PATH", raw_value)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("enable_super_kernel", [False, True])
def test_prepare_static_kernels_creates_cache_dir_and_forwards_super_kernel_flag(
    monkeypatch, tmp_path, enable_super_kernel
):
    captured = _install_fake_static_kernel_module(monkeypatch)
    cache_dir = tmp_path / "prepare_cache"
    monkeypatch.setenv("ASCEND_CACHE_PATH", str(cache_dir))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=MagicMock()), raising=False)

    forward_fn = MagicMock()
    ascend_cfg: Any = SimpleNamespace(enable_super_kernel=enable_super_kernel)

    prepare_static_kernels(forward_fn, ascend_cfg)

    assert cache_dir.is_dir()
    forward_fn.assert_called_once()
    assert captured["config"]["super_kernel_optimize"] is enable_super_kernel
    assert "super_kernel_optimize_options" not in captured["config"]


def test_initialize_static_kernel_runtime_handles_relative_symlink_and_file_conflict(monkeypatch, tmp_path):
    _install_fake_static_kernel_module(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    # Relative path is created under cwd.
    monkeypatch.setenv("ASCEND_CACHE_PATH", "rel_cache/sub")
    initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)
    assert (tmp_path / "rel_cache" / "sub").is_dir()

    # Pre-existing directory is accepted idempotently.
    initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)

    # Regular-file conflict raises FileExistsError.
    conflict_file = tmp_path / "not_a_dir"
    conflict_file.write_text("x", encoding="utf-8")
    monkeypatch.setenv("ASCEND_CACHE_PATH", str(conflict_file))
    with pytest.raises(FileExistsError):
        initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)

    # Symlink cases: symlink to existing directory (plus nested child), symlink to file, and dangling symlink.
    target_dir = tmp_path / "real_cache_dir"
    target_dir.mkdir()
    dir_link = tmp_path / "dir_symlink"
    file_link = tmp_path / "file_symlink"
    dangling_link = tmp_path / "dangling_symlink"
    try:
        os.symlink(target_dir, dir_link, target_is_directory=True)
        os.symlink(conflict_file, file_link)
        os.symlink(tmp_path / "nonexistent_target", dangling_link)
    except OSError:
        if os.name == "posix":
            raise
        pytest.skip("os.symlink requires elevated privileges on this non-POSIX platform")

    monkeypatch.setenv("ASCEND_CACHE_PATH", str(dir_link))
    initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)
    monkeypatch.setenv("ASCEND_CACHE_PATH", str(dir_link / "nested_child"))
    initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)
    assert (target_dir / "nested_child").is_dir()

    monkeypatch.setenv("ASCEND_CACHE_PATH", str(file_link))
    with pytest.raises(FileExistsError):
        initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)

    monkeypatch.setenv("ASCEND_CACHE_PATH", str(dangling_link))
    with pytest.raises(FileExistsError):
        initialize_static_kernel_runtime(_fake_vllm_config(), capture=False)
