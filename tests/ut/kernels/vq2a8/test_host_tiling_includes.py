# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preprocess the real Host tiling include tree, without claiming CANN compilation.

Only external SDK headers are empty stubs. All repository headers, including
the imported common tiling base and native tiling builders, remain real files.
"""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import regex as re

SDK_HEADERS = (
    "log/log.h",
    "op_host/util/op_const_def.h",
    "exe_graph/runtime/tiling_context.h",
    "graph/utils/type_utils.h",
    "platform/platform_infos_def.h",
    "register/op_def_registry.h",
    "register/op_impl_registry.h",
    "tiling/platform/platform_ascendc.h",
)


class TestHostTilingIncludes(unittest.TestCase):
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
            raise unittest.SkipTest("A host C++17 preprocessor is required; this is not CANN compilation")
        cls.temp = tempfile.TemporaryDirectory(prefix="mixed-ffn-includes-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.sdk = Path(cls.temp.name) / "sdk"
        for name in SDK_HEADERS:
            header = cls.sdk / name
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_text("// External SDK placeholder: preprocessing only.\n", encoding="utf-8")
        repo = Path(__file__).resolve().parents[4]
        cls.common = repo / "csrc/common/include"
        operator = "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz"
        cls.source = repo / "csrc/gmm" / operator / "op_host/op_tiling/arch35" / f"{operator}_tiling.cpp"

    def _preprocess(self, common, op_test=False):
        if Path(self.compiler[0]).stem.lower() == "cl":
            command = [*self.compiler, "/nologo", "/std:c++17", "/EP", "/TP"]
            command += [f"/I{common}", f"/I{self.sdk}"]
            if op_test:
                command.append("/DASCENDC_OP_TEST")
        else:
            command = [*self.compiler, "-std=c++17", "-E", "-P", f"-I{common}", f"-I{self.sdk}"]
            if op_test:
                command.append("-DASCENDC_OP_TEST")
        return subprocess.run(
            [*command, str(self.source)],
            cwd=self.temp.name,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )

    def test_real_host_tiling_includes_and_linkage(self):
        for op_test in (False, True):
            with self.subTest(ASCENDC_OP_TEST=op_test):
                result = self._preprocess(self.common, op_test)
                self.assertEqual(result.returncode, 0, f"Host include preprocessing failed:\n{result.stderr}")
                declaration = re.search(
                    r'(extern\s+"C"\s+)?ge::graphStatus\s+TilingPrepareForMixedW2W4\s*\(', result.stdout
                )
                self.assertIsNotNone(declaration, "The real Host tiling entrypoint must survive preprocessing")
                self.assertEqual(bool(declaration.group(1)), op_test)

    def test_missing_common_tiling_base_is_rejected(self):
        common = Path(self.temp.name) / "common-without-tiling-base"
        shutil.copytree(self.common, common)
        (common / "op_host/tiling_base.h").unlink(missing_ok=True)
        result = self._preprocess(common)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("op_host/tiling_base.h", result.stderr.replace("\\", "/"))


if __name__ == "__main__":
    unittest.main()
