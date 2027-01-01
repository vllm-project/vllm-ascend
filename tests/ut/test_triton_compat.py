import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestGluonCompatibility(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def package(self, name, source=""):
        path = self.root.joinpath(*name.split("."))
        path.mkdir(parents=True, exist_ok=True)
        (path / "__init__.py").write_text(source)

    def run_probe(self, probe):
        # Fresh imports without site-packages avoid mutating the test runner's Triton modules.
        script = """
import sys
from types import ModuleType
sys.path[:0] = sys.argv[1:]
sys.modules["vllm_ascend.logger"] = ModuleType("vllm_ascend.logger")
import vllm_ascend
"""
        return subprocess.run(
            [sys.executable, "-I", "-S", "-c", script + probe, str(self.root), str(ROOT)],
            capture_output=True,
            errors="replace",
        )

    def test_no_triton_leaves_modules_untouched(self):
        result = self.run_probe('assert not any(name.startswith("triton.") for name in sys.modules)')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unavailable_triton_runtime_skips_gluon_setup(self):
        # The CPU test harness provides a triton.runtime mock without runtime.jit.
        self.package("triton", "from .runtime.jit import jit")
        (self.root / "triton" / "runtime.py").write_text("")
        result = self.run_probe('assert "triton.experimental.gluon" not in sys.modules')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_gluon_gets_legacy_stubs(self):
        for module in ("triton", "triton.experimental"):
            with self.subTest(module=module):
                self.package(module)
                result = self.run_probe("from triton.experimental.gluon import language")
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_keeps_native_gluon(self):
        self.package("triton")
        self.package("triton.experimental")
        self.package("triton.experimental.gluon", "native = True")
        result = self.run_probe("from triton.experimental.gluon import native; assert native")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_broken_gluon_is_not_replaced(self):
        self.package("triton")
        self.package("triton.experimental")
        for source, error in (
            ("import missing_gluon_dependency", "No module named 'missing_gluon_dependency'"),
            ("raise ImportError('incompatible ABI')", "incompatible ABI"),
        ):
            with self.subTest(source=source):
                self.package("triton.experimental.gluon", source)
                result = self.run_probe("")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
