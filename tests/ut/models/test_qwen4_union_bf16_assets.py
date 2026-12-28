# SPDX-License-Identifier: Apache-2.0
"""CPU-only native resource ownership checks; run directly without NPU imports."""

import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


native = source_module("union_bf16_native_asset_test", ROOT / "vllm_ascend/models/qwen4_exp/union_bf16/native.py")
builder = source_module("union_bf16_build_test", ROOT / "csrc/qwen4_union_bf16/build.py")


class Backend:
    def __init__(self):
        self.registration_key = object()
        self.loads = []
        self.calls = []

    def initialize(self, device, soc):
        return 24

    def registered_namespace(self, namespace):
        return False

    def load_library(self, path):
        self.loads.append(path)

    def call(self, namespace, function, *args):
        self.calls.append((namespace, function, args))
        return len(self.calls)


class NativeAssetsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "assets").mkdir()
        files = {}
        for role in [*builder.HOSTS, *builder.DEVICES]:
            target = self.root / "assets" / role
            target.write_bytes((role + "-fixture").encode())
            item = dict(path="assets/" + role, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            if role in builder.DEVICES:
                item["abi_bytes"] = builder.DEVICES[role][1]
            files[role] = item
        self.manifest = dict(
            schema_version=1, arch="dav-2201", soc="ascend910_9391", files=files, families=builder.FAMILIES
        )
        self.write_manifest()

    def write_manifest(self):
        (self.root / "assets/manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_initialize_once_per_device_and_backend(self):
        backend = Backend()
        assets = native.NativeAssets(self.root, backend=backend)
        first = assets.initialize(0)
        self.assertIs(first, assets.initialize(0))
        self.assertEqual(len(backend.loads), 3)
        self.assertEqual(len(backend.calls), 5)
        assets.initialize(1)
        self.assertEqual(len(backend.loads), 3)
        self.assertEqual(len(backend.calls), 10)

    def test_modified_binary_rejected_before_registration(self):
        (self.root / "assets/G1_split").write_bytes(b"changed")
        backend = Backend()
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            native.NativeAssets(self.root, backend=backend).initialize(0)
        self.assertEqual(backend.loads, [])

    def test_path_traversal_rejected(self):
        self.manifest["files"]["G1_split"]["path"] = "../outside"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "nonportable"):
            native.NativeAssets(self.root, backend=Backend()).verify()

    def test_abi_mismatch_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["files"]["G1_split"]["abi_bytes"] = 119
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            native.validate_schema(manifest)


class CaptureDiagnosticsTests(unittest.TestCase):
    def test_native_capture_does_not_require_optional_diagnostic_callbacks(self):
        import types

        package = types.ModuleType("union_bf16_capture_test")
        package.__path__ = []
        sys.modules[package.__name__] = package
        sys.modules[package.__name__ + ".native"] = native
        runtime = source_module(
            package.__name__ + ".runtime", ROOT / "vllm_ascend/models/qwen4_exp/union_bf16/runtime.py"
        )
        calls = []
        backend = types.SimpleNamespace(
            is_capturing=lambda: True,
            core_count=lambda _: 24,
            launch_metadata=lambda *args, **kwargs: calls.append(args[0]),
        )
        tensors = types.SimpleNamespace(int32="int32", empty=lambda *a, **k: object(), empty_like=lambda x: object())
        core = runtime.UnionCore(backend, registry={}, tensor_api=tensors)
        core._ready.add(0)
        device = types.SimpleNamespace(index=0)
        groups = types.SimpleNamespace(device=device, shape=(4, 512))
        table = types.SimpleNamespace(shape=(2, 1))
        result = core.prepare_native_metadata(groups, object(), object(), object(), table, 1)
        self.assertEqual(len(result), 3)
        self.assertEqual(calls, ["D_metadata_R5"])
        self.assertEqual(core.d_capture_counts, {})
        core.registry.update(capture_scope=lambda: True, capture_key=lambda: 4)
        core.prepare_native_metadata(groups, object(), object(), object(), table, 1)
        self.assertEqual(core.d_capture_counts, {(4, "D_metadata_R5"): 1})


class PrefillAssetsTests(unittest.TestCase):
    def test_optional_build_roles_match_runtime_schema(self):
        hosts, devices, families = builder.resource_plan(True)
        files = {name: {"path": "assets/" + name, "sha256": "0" * 64} for name in hosts}
        files.update(
            {
                name: {"path": "assets/" + name, "sha256": "0" * 64, "abi_bytes": size}
                for name, (_, size) in devices.items()
            }
        )
        manifest = dict(schema_version=1, arch="dav-2201", files=files, families=families)
        native.validate_schema(manifest)
        self.assertEqual(len(files), 14)
        self.assertEqual(len(families), 5)
        bad = copy.deepcopy(manifest)
        bad["files"]["P_Lookahead2"]["abi_bytes"] = 135
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            native.validate_schema(bad)
        # Optional configuration must not mutate the baseline plan.
        self.assertEqual(len(builder.resource_plan(False)[0]), 3)
        self.assertTrue(all((ROOT / "csrc/qwen4_union_bf16" / source).is_file() for source in hosts.values()))
        self.assertTrue(all((ROOT / "csrc/qwen4_union_bf16" / source).is_file() for source, _ in devices.values()))

    def test_prefill_reader_selection_preserves_capture_fallback(self):
        from types import SimpleNamespace

        prefill = source_module("union_bf16_prefill_test", ROOT / "vllm_ascend/models/qwen4_exp/union_bf16/prefill.py")
        implementation = prefill.Prefill(SimpleNamespace(is_capturing=lambda: False), min_rows=768)
        self.assertFalse(implementation.eligible(None, SimpleNamespace(shape=(767, 512))))
        self.assertTrue(implementation.eligible(None, SimpleNamespace(shape=(768, 512))))
        self.assertFalse(implementation.eligible(None, SimpleNamespace(shape=(15000, 512)), capturing=True))
        with self.assertRaises(ValueError):
            prefill.Prefill(None, min_rows=0)


if __name__ == "__main__":
    unittest.main()
