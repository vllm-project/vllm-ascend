# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest

repo = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("build_deepselect", repo / "cmake/external_projects/build_deepselect.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_build_stages_ascend_wheel_without_installing_it(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "LICENSE").write_text("license", encoding="utf-8")

    def fake_build(command, *, cwd, check, env=None):
        assert cwd != source
        assert (cwd / "LICENSE").is_file()
        assert check
        if command[:2] == ["git", "apply"]:
            assert Path(command[2]).name == "deepselect_host_compat.patch"
            return
        assert command[1:4] == ["setup.py", "bdist_wheel", "--dist-dir"]
        assert env["DEEP_SELECT_BUILD_TARGET_PLATFORM"] == "ASCEND"
        wheelhouse = Path(command[-1])
        wheelhouse.mkdir()
        with ZipFile(wheelhouse / "deep_select-1.0-cp312-cp312-linux_aarch64.whl", "w") as wheel:
            for filename in ("__init__.py", "__version__.py", "interface.py", "deep_select_npu.cpython-312.so"):
                wheel.writestr(f"deep_select/{filename}", filename)
            wheel.writestr("deep_select-1.0.dist-info/WHEEL", "metadata")

    monkeypatch.setattr(builder.subprocess, "run", fake_build)
    output = tmp_path / "output"
    builder.build(source, output)
    assert sorted(path.name for path in (output / "deep_select").iterdir()) == [
        "LICENSE",
        "__init__.py",
        "__version__.py",
        "deep_select_npu.cpython-312.so",
        "interface.py",
    ]


def test_rejects_cuda_only_wheel(tmp_path):
    wheel = tmp_path / "deep_select.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("deep_select/__init__.py", "")
        archive.writestr("deep_select/deep_select_cuda.so", "")
    with pytest.raises(RuntimeError, match="missing its Ascend"):
        builder.stage_wheel(wheel, tmp_path / "package")
