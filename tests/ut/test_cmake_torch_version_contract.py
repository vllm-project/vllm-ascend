import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestTorchDiscovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        torch = self.root / "torch"
        config = torch / "share" / "cmake" / "Torch"
        config.mkdir(parents=True)
        (torch / "__init__.py").write_text("raise RuntimeError('Torch backend initialized')")
        (config / "TorchConfig.cmake").write_text('message(STATUS "Found fixture Torch")')

        # Run both real configure probes and the version gate without CANN or a C++ compiler.
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        discovery = cmake.split("find_package(pybind11 REQUIRED)", 1)[1].split("set(RUN_MODE", 1)[0]
        self.required = discovery.split('set(TORCH_REQUIRED_VERSION "', 1)[1].split('"', 1)[0]
        script = f'include("{ROOT.as_posix()}/cmake/utils.cmake")\n{discovery}'
        (self.root / "probe.cmake").write_text(script, encoding="utf-8")

    def probe(self, version):
        dist = self.root / f"torch-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: torch\nVersion: {version}\n")
        return subprocess.run(
            ["cmake", f"-DPYTHON_EXECUTABLE={sys.executable}", "-P", "probe.cmake"],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(self.root), "CMAKE_PREFIX_PATH": "", "Torch_DIR": ""},
            capture_output=True,
            text=True,
        )

    def test_discovery_without_backend_import(self):
        result = self.probe(self.required)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Found fixture Torch", result.stdout)

    def test_rejects_incompatible_torch(self):
        result = self.probe("0.0.1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected PyTorch version", result.stderr)
