#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import os
from types import SimpleNamespace

from vllm_ascend.ops.triton import triton_utils


def test_ensure_writable_triton_cache_dir_respects_explicit_env(monkeypatch):
    explicit = "/custom/triton/cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", explicit)
    monkeypatch.setattr(
        triton_utils,
        "_is_dir_writable",
        lambda _p: (_ for _ in ()).throw(AssertionError("unexpected")),
    )

    assert triton_utils.ensure_writable_triton_cache_dir() == explicit
    assert os.environ["TRITON_CACHE_DIR"] == explicit


def test_ensure_writable_triton_cache_dir_noop_when_default_writable(tmp_path, monkeypatch):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert triton_utils.ensure_writable_triton_cache_dir() is None
    assert "TRITON_CACHE_DIR" not in os.environ
    assert (tmp_path / ".triton" / "cache").is_dir()


def test_ensure_writable_triton_cache_dir_falls_back_to_vllm_cache_root(tmp_path, monkeypatch):
    ro_home = tmp_path / "ro_home"
    vllm_cache = tmp_path / "vllm_cache"
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_HOME", raising=False)
    monkeypatch.setenv("HOME", str(ro_home))
    monkeypatch.setattr("vllm.envs.VLLM_CACHE_ROOT", str(vllm_cache), raising=False)

    real_writable = triton_utils._is_dir_writable

    def _fake_writable(path: str) -> bool:
        if path.startswith(str(ro_home)):
            return False
        return real_writable(path)

    monkeypatch.setattr(triton_utils, "_is_dir_writable", _fake_writable)
    chosen = triton_utils.ensure_writable_triton_cache_dir()
    expected = os.path.join(str(vllm_cache), "triton", f"pid_{os.getpid()}")
    assert chosen == expected
    assert os.environ["TRITON_CACHE_DIR"] == expected
    assert os.path.isdir(expected)


def test_ensure_writable_triton_cache_dir_falls_back_to_tempdir(tmp_path, monkeypatch):
    ro_home = tmp_path / "ro_home"
    ro_vllm_cache = tmp_path / "ro_vllm_cache"
    fallback_tmp = tmp_path / "writable_tmp"
    fallback_tmp.mkdir()
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_HOME", raising=False)
    monkeypatch.setenv("HOME", str(ro_home))
    monkeypatch.setattr("vllm.envs.VLLM_CACHE_ROOT", str(ro_vllm_cache), raising=False)
    monkeypatch.setattr(triton_utils.tempfile, "gettempdir", lambda: str(fallback_tmp))

    real_writable = triton_utils._is_dir_writable

    def _fake_writable(path: str) -> bool:
        if path.startswith(str(ro_home)) or path.startswith(str(ro_vllm_cache)):
            return False
        return real_writable(path)

    monkeypatch.setattr(triton_utils, "_is_dir_writable", _fake_writable)
    chosen = triton_utils.ensure_writable_triton_cache_dir()
    uid = getattr(os, "getuid", lambda: 0)()
    expected = os.path.join(str(fallback_tmp), f"vllm_ascend_triton_cache_{uid}_{os.getpid()}")
    assert chosen == expected
    assert os.environ["TRITON_CACHE_DIR"] == expected
    assert os.path.isdir(expected)


def test_init_device_properties_triton_calls_cache_guard(monkeypatch):
    calls: list[str] = []

    def _guard():
        calls.append("guard")
        return None

    def _props(_dev):
        calls.append("props")
        return {"num_aicore": 20, "num_vectorcore": 40, "ub_size": 192 * 1024}

    fake_triton = SimpleNamespace(
        runtime=SimpleNamespace(
            driver=SimpleNamespace(active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=_props)))
        )
    )
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(triton_utils, "_NUM_AICORE", -1)
    monkeypatch.setattr(triton_utils, "_NUM_VECTORCORE", -1)
    monkeypatch.setattr(triton_utils, "_UB_SIZE_BYTES", -1)
    monkeypatch.setattr(triton_utils, "ensure_writable_triton_cache_dir", _guard)
    monkeypatch.setattr(triton_utils, "triton", fake_triton)
    monkeypatch.setattr(triton_utils.torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)

    triton_utils.init_device_properties_triton()
    assert calls == ["guard", "props"]
    assert triton_utils.get_aicore_num() == 20
    assert triton_utils.get_vectorcore_num() == 40
