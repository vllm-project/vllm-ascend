# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from io import BytesIO

import pytest
import select_merge_group_ut as selector


@pytest.mark.parametrize("path", ["setup.py", "requirements.txt", "tests/ut/conftest.py"])
def test_shared_input_runs_cpu_batch(path):
    assert selector.select_targets([path]) == ["cpu-ut"]


def test_combined_diff_includes_old_source_path_and_new_test(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    new_test = tmp_path / "tests/ut/test_new.py"
    new_test.parent.mkdir(parents=True)
    new_test.touch()
    paths = ["tests/ut/test_old.py", "tests/ut/test_new.py", "tests/e2e/pull_request/one_card/test_new.py"]
    assert selector.select_targets(paths) == ["tests/ut/test_new.py"]

    def coverage(*args, **kwargs):
        return BytesIO(b'{"cpu-ut":{"files":{"worker/old.py":[1]}}}')

    monkeypatch.setattr(selector.urllib.request, "urlopen", coverage)
    paths.append("vllm_ascend/worker/new.py")
    assert selector.select_targets(paths) == ["tests/ut/test_new.py"]
    paths.append("vllm_ascend/worker/old.py")
    assert selector.select_targets(paths) == ["cpu-ut"]


def test_missing_cpu_coverage_fails_selection(monkeypatch):
    monkeypatch.setattr(selector.urllib.request, "urlopen", lambda *args, **kwargs: BytesIO(b"{}"))
    with pytest.raises(KeyError, match="cpu-ut"):
        selector.select_targets(["vllm_ascend/config.py"])
