# SPDX-License-Identifier: Apache-2.0
"""Exercise actual bounds, tensor descriptors and the queued ACLNN macro without CANN."""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class TestFrameworkBounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = os.environ.get("CXX")
        cls.compiler = shlex.split(compiler) if compiler else []
        if not cls.compiler:
            for name in ("c++", "g++", "clang++", "cl"):
                if shutil.which(name):
                    cls.compiler = [shutil.which(name)]
                    break
        if not cls.compiler:
            raise unittest.SkipTest("A host C++17 compiler is required; no device kernel is compiled")
        cls.temp = tempfile.TemporaryDirectory(prefix="mixed-ffn-host-")
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(__file__).resolve().parents[1]
        cls.binary = Path(cls.temp.name) / ("bounds.exe" if os.name == "nt" else "bounds")
        cls._compile(root / "tests/framework_bounds.cpp", cls.binary)
        # Isolate the real macro, not a rewritten model of its ownership rules.
        header = (root.parents[1] / "aclnn_torch_adapter/op_api_common.h").read_text(encoding="utf-8")
        macro = header[header.index("#define EXEC_NPU_CMD(") : header.rindex("#endif")]
        (Path(cls.temp.name) / "exec_npu_cmd_under_test.h").write_text(macro, encoding="utf-8")
        cls.lifetime_binary = Path(cls.temp.name) / ("lifetime.exe" if os.name == "nt" else "lifetime")
        cls._compile(root / "tests/workspace_lifetime.cpp", cls.lifetime_binary)
        convert_start = header.index("template <typename... Ts>\nconstexpr auto ConvertTypes(")
        convert_end = header.index("\n}", convert_start) + len("\n}")
        (Path(cls.temp.name) / "convert_types_under_test.h").write_text(
            header[convert_start:convert_end], encoding="utf-8"
        )
        cls.descriptor_binary = Path(cls.temp.name) / ("descriptor.exe" if os.name == "nt" else "descriptor")
        cls._compile(root / "tests/tensor_descriptor.cpp", cls.descriptor_binary)

    @classmethod
    def _compile(cls, source, binary):
        if Path(cls.compiler[0]).stem.lower() == "cl":
            command = [
                *cls.compiler,
                "/nologo",
                "/std:c++17",
                "/EHsc",
                f"/I{cls.temp.name}",
                str(source),
                f"/Fe:{binary}",
            ]
        else:
            command = [
                *cls.compiler,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{cls.temp.name}",
                str(source),
                "-o",
                str(binary),
            ]
        result = subprocess.run(command, cwd=cls.temp.name, capture_output=True, text=True, errors="replace")
        if result.returncode:
            raise AssertionError(f"Host contract compilation failed:\n{result.stdout}\n{result.stderr}")

    def test_storage_bounds(self):
        subprocess.run([str(self.binary), "storage"], check=True)

    def test_device_route_bounds(self):
        subprocess.run([str(self.binary), "routes"], check=True)

    def test_queued_workspace_lifetime(self):
        subprocess.run([str(self.lifetime_binary)], check=True)

    def test_dense_nd_tensor_descriptors(self):
        subprocess.run([str(self.descriptor_binary)], check=True)


if __name__ == "__main__":
    unittest.main()
