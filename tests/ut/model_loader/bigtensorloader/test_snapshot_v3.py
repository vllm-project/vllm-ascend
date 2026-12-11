# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""v3 snapshot schema: container capture, alias dedup, schema gate, fallback.

These tests pin the reviewer-driven correctness upgrades of PR #16734:

* containers (list/tuple/dict, also nested / inside carrier objects) are
  captured with JSON-serializable access chains and recreated on restore --
  v2 silently skipped them;
* aliased tensors (tied weights, re-referenced derived tensors) are stored
  once and re-shared on restore -- v2 duplicated them and broke tying; stride
  is part of the dedup identity so a transposed view of a square weight is
  stored separately instead of aliasing its base;
* manifests older than schema v3 are rejected (regenerated via fallback);
* per-tensor spot hashes catch in-bounds tampering of small tensors;
* restore failures make load_model delete the snapshot and fall back to a
  fresh load + process instead of crashing or serving garbage.
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from vllm.config import LoadConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.reload.direct import direct_reload_active, direct_reload_enabled
from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading
from vllm.model_executor.model_loader.reload.lifecycle import finish_reload, start_reload
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import (
    get_live_param,
    kernel_parameters,
    move_parameter,
    replace_parameter,
    retire_parameter,
    set_kernel_parameter,
)

from vllm_ascend.model_loader.bigtensorloader.bigtensorloader import BigTensorLoader
from vllm_ascend.model_loader.bigtensorloader.config import BigTensorConfig


class _Carrier:
    """Plain-object tensor carrier (MLA impl-style)."""

    def __init__(self, w):
        self.w_uv = w
        self._scratch = torch.randn(1)


class _ContainerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))
        self.caches = [torch.randn(2, 3), {"a.b": torch.randn(3, 2)}]
        self.frozen = (torch.randn(5),)


class _TiedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(8, 4)
        self.head = torch.nn.Linear(4, 8, bias=False)
        self.head.weight = self.emb.weight  # tied


class _CarrierModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))
        self.impl = _Carrier(torch.randn(6, 2))


class _BareModel(torch.nn.Module):
    """Restore target: only the param; all extra attrs must be recreated."""

    def __init__(self):
        super().__init__()
        self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))


class TestSnapshotV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if not torch.npu.is_available():
                raise unittest.SkipTest("NPU not available")
            torch.npu.config.allow_internal_format = True
            torch.npu.set_device(0)
            torch.zeros(1, device="npu")  # probe real device access
        except unittest.SkipTest:
            raise
        except Exception as e:
            raise unittest.SkipTest(f"NPU not available: {e}") from e

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp(prefix="snapshot_v3_ut_")
        self.loader = self._make_loader()

    def tearDown(self):
        for fname in os.listdir(self._tmpdir):
            os.remove(os.path.join(self._tmpdir, fname))
        os.rmdir(self._tmpdir)

    def _make_loader(self, **overrides: Any) -> BigTensorLoader:
        extra = {"checkpoint_path": self._tmpdir, **overrides}
        return BigTensorLoader(LoadConfig(load_format="bigtensorloader", model_loader_extra_config=extra))

    # -- helpers -----------------------------------------------------------

    def _save(self, model):
        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            self.loader._save_snapshot_async(model)

    def _restore(self, model):
        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            self.loader.restore_snapshot(model, torch.device("npu"))

    def _manifest(self) -> dict:
        with open(os.path.join(self._tmpdir, "0.json")) as f:
            return json.load(f)

    def _blob_size(self) -> int:
        return os.path.getsize(os.path.join(self._tmpdir, "0.snapshot"))

    # -- container capture -------------------------------------------------

    def test_containers_captured_with_paths_and_defs(self):
        model = _ContainerModel().to("npu")
        self._save(model)
        manifest = self._manifest()

        self.assertEqual(manifest["schema_version"], 4)
        tensors = manifest["tensors"]
        self.assertIn("caches.0", tensors)
        self.assertIn("caches.1.a.b", tensors)
        self.assertIn("frozen.0", tensors)
        # dotted dict keys must survive the (dotted) name and the path
        self.assertEqual(tensors["caches.1.a.b"]["path"], [{"i": 1}, {"k": "a.b"}])
        self.assertEqual(tensors["caches.0"]["path"], [{"i": 0}])
        self.assertEqual(tensors["frozen.0"]["path"], [{"i": 0}])
        # container defs: type + length, keyed module|chain
        defs = manifest["containers"]
        self.assertIn('|[{"a": "caches"}]', defs)
        self.assertEqual(defs['|[{"a": "caches"}]'], {"type": "list", "len": 2})
        self.assertIn('|[{"a": "frozen"}]', defs)
        self.assertEqual(defs['|[{"a": "frozen"}]'], {"type": "tuple", "len": 1})
        self.assertEqual(defs['|[{"a": "caches"}, {"i": 1}]'], {"type": "dict"})

    def test_container_roundtrip_recreates_missing_containers(self):
        model = _ContainerModel().to("npu")
        self._save(model)
        # the (tiny) tensors make the spot-hash threshold irrelevant here
        restored = _BareModel().to("npu")
        self._restore(restored)

        self.assertTrue(torch.equal(restored.caches[0], model.caches[0]))
        self.assertTrue(torch.equal(restored.caches[1]["a.b"], model.caches[1]["a.b"]))
        # tuples were recreated as lists and sealed back to tuples
        self.assertIsInstance(restored.frozen, tuple)
        self.assertTrue(torch.equal(restored.frozen[0], model.frozen[0]))
        self.assertTrue(torch.equal(restored.w.data, model.w.data))

    def test_container_restored_into_existing_containers(self):
        model = _ContainerModel().to("npu")
        self._save(model)
        restored = _ContainerModel().to("npu")  # containers already exist
        self._restore(restored)
        self.assertTrue(torch.equal(restored.caches[0], model.caches[0]))
        self.assertTrue(torch.equal(restored.caches[1]["a.b"], model.caches[1]["a.b"]))
        self.assertTrue(torch.equal(restored.frozen[0], model.frozen[0]))
        self.assertIsInstance(restored.frozen, tuple)  # existing tuple untouched

    def test_nested_container_recreation(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(2, 2), requires_grad=False))
                self.grid = [[torch.randn(1), torch.randn(1)], torch.randn(1)]

        model = M().to("npu")
        self._save(model)
        manifest = self._manifest()
        self.assertEqual(manifest["tensors"]["grid.0.1"]["path"], [{"i": 0}, {"i": 1}])
        self.assertIn('|[{"a": "grid"}, {"i": 0}]', manifest["containers"])

        restored = _BareModel().to("npu")
        self._restore(restored)
        self.assertTrue(torch.equal(restored.grid[0][1], model.grid[0][1]))
        self.assertTrue(torch.equal(restored.grid[1], model.grid[1]))

    def test_nested_tuple_sealed_innermost_first(self):
        """Nested tuple containers are sealed innermost-first; inner tuples must not stay lists."""

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))
                self.pair = ((torch.randn(1), torch.randn(1)),)

        model = M().to("npu")
        self._save(model)
        restored = _BareModel().to("npu")
        self._restore(restored)
        self.assertIsInstance(restored.pair, tuple)
        # The inner tuple must survive the roundtrip instead of degrading to a list.
        self.assertIsInstance(restored.pair[0], tuple)
        self.assertTrue(torch.equal(restored.pair[0][0], model.pair[0][0]))
        self.assertTrue(torch.equal(restored.pair[0][1], model.pair[0][1]))

    def test_private_attrs_skipped_like_netloader(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(2, 2), requires_grad=False))
                self._runtime_cache = [torch.randn(2)]

        self._save(M().to("npu"))
        manifest = self._manifest()
        self.assertNotIn("_runtime_cache.0", manifest["tensors"])

    # -- carrier objects ----------------------------------------------------

    def test_carrier_tensor_roundtrip(self):
        model = _CarrierModel().to("npu")
        self._save(model)
        manifest = self._manifest()
        self.assertIn("impl.w_uv", manifest["tensors"])
        self.assertEqual(manifest["tensors"]["impl.w_uv"]["path"], [{"a": "w_uv"}])
        # netloader policy: private members of scanned objects are skipped
        self.assertNotIn("impl._scratch", manifest["tensors"])

        restored = _CarrierModel().to("npu")
        self._restore(restored)
        self.assertTrue(torch.equal(restored.impl.w_uv, model.impl.w_uv))
        # _scratch untouched by restore
        self.assertFalse(torch.equal(restored.impl._scratch, model.impl._scratch))

    def test_missing_carrier_fails_loud(self):
        model = _CarrierModel().to("npu")
        self._save(model)
        restored = _BareModel().to("npu")  # no impl carrier
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self._restore(restored)

    # -- alias dedup --------------------------------------------------------

    def test_tied_weights_dedup_and_restay_tied(self):
        model = _TiedModel().to("npu")
        self._save(model)
        manifest = self._manifest()

        emb_entry = manifest["tensors"]["emb.weight"]
        head_entry = manifest["tensors"]["head.weight"]
        self.assertGreater(emb_entry["nbytes"], 0)
        self.assertEqual(head_entry.get("alias_of"), "emb.weight")
        self.assertEqual(head_entry["nbytes"], 0)
        # the tied tensor is stored exactly once
        self.assertEqual(self._blob_size(), emb_entry["nbytes"] + emb_entry["offset"])

        restored = _TiedModel().to("npu")
        # break the tie so restore is what re-establishes it
        with torch.no_grad():
            restored.head.weight = torch.nn.Parameter(
                torch.randn_like(restored.head.weight.data),
                requires_grad=False,
            )
        self._restore(restored)
        self.assertTrue(torch.equal(restored.emb.weight.data, model.emb.weight.data))
        self.assertTrue(torch.equal(restored.head.weight.data, restored.emb.weight.data))
        self.assertEqual(restored.head.weight.data_ptr(), restored.emb.weight.data_ptr())

    def test_alias_tensor_in_two_containers_stored_once(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(2, 2), requires_grad=False))
                shared = torch.randn(3)
                self.left = [shared]
                self.right = {"key": shared}

        model = M().to("npu")
        self._save(model)
        manifest = self._manifest()
        self.assertGreater(manifest["tensors"]["left.0"]["nbytes"], 0)
        self.assertEqual(manifest["tensors"]["right.key"]["alias_of"], "left.0")

        restored = _BareModel().to("npu")
        self._restore(restored)
        self.assertTrue(torch.equal(restored.left[0], model.left[0]))
        self.assertTrue(torch.equal(restored.right["key"], model.left[0]))
        # aliasing (shared storage) survives the roundtrip
        self.assertEqual(restored.right["key"].data_ptr(), restored.left[0].data_ptr())

    def test_transposed_square_view_stored_separately(self):
        """A square transposed view must not dedup onto its base tensor.

        data_ptr/dtype/shape/format are identical between a square weight and
        its transpose; only the stride differs. Without stride in the dedup
        key the transpose is recorded as an alias and silently restored as a
        copy of the base, changing the weight.
        """

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))

        model = M().to("npu")
        with torch.no_grad():
            model.w_t = model.w.data.t()  # same ptr/dtype/shape/format, different stride
        self.assertFalse(torch.equal(model.w_t, model.w.data))  # non-symmetric base

        self._save(model)
        manifest = self._manifest()
        # the transpose is its own entry, not an alias of the base
        self.assertNotIn("alias_of", manifest["tensors"]["w_t"])
        self.assertGreater(manifest["tensors"]["w_t"]["nbytes"], 0)

        restored = M().to("npu")  # fresh model: no w_t attribute
        self._restore(restored)
        self.assertTrue(torch.equal(restored.w_t, model.w_t))
        self.assertFalse(torch.equal(restored.w_t, restored.w.data))
        # standalone storage: not the base's tensor installed a second time
        self.assertNotEqual(restored.w_t.data_ptr(), restored.w.data_ptr())

    # -- schema gate ----------------------------------------------------------

    def test_schema_gate_rejects_v2(self):
        model = _BareModel().to("npu")
        self._save(model)
        manifest_path = os.path.join(self._tmpdir, "0.json")
        manifest = self._manifest()
        manifest["schema_version"] = 2
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

        with self.assertRaisesRegex(RuntimeError, "schema_version"):
            self._restore(_BareModel().to("npu"))

    def test_missing_schema_version_rejected(self):
        model = _BareModel().to("npu")
        self._save(model)
        manifest_path = os.path.join(self._tmpdir, "0.json")
        manifest = self._manifest()
        del manifest["schema_version"]
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

        with self.assertRaisesRegex(RuntimeError, "schema_version"):
            self._restore(_BareModel().to("npu"))

    # -- drift detection --------------------------------------------------------

    def test_attr_drift_shape_mismatch_fails_loud(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))
                self.scale = torch.randn(8)

        model = M().to("npu")
        self._save(model)

        class Drifted(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("w", torch.nn.Parameter(torch.randn(4, 4), requires_grad=False))
                self.scale = torch.randn(16)  # shape drifted

        with self.assertRaisesRegex(RuntimeError, "shape/dtype mismatch"):
            self._restore(Drifted().to("npu"))

    # -- spot hash ------------------------------------------------------------

    def test_spot_hash_small_tensor_only(self):
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter(
                    "small",
                    torch.nn.Parameter(torch.randn(4), requires_grad=False),
                )
                self.register_parameter(
                    "big",
                    torch.nn.Parameter(
                        torch.empty(BigTensorLoader._SPOT_HASH_MAX_BYTES + 1, dtype=torch.int8),
                        requires_grad=False,
                    ),
                )

        self._save(M().to("npu"))
        manifest = self._manifest()
        self.assertIn("sha256", manifest["tensors"]["small"])
        self.assertNotIn("sha256", manifest["tensors"]["big"])

    def test_alias_entries_are_not_spot_hashed_twice(self):
        model = _TiedModel().to("npu")
        self._save(model)
        manifest = self._manifest()
        self.assertNotIn("sha256", manifest["tensors"]["head.weight"])

    # -- bulk mode with containers -----------------------------------------------

    def test_bulk_restore_with_containers(self):
        model = _ContainerModel().to("npu")
        self._save(model)
        self.loader = self._make_loader(bulk_h2d=True, bulk_chunk_mb=1)
        restored = _BareModel().to("npu")
        self._restore(restored)
        self.assertTrue(torch.equal(restored.caches[0], model.caches[0]))
        self.assertTrue(torch.equal(restored.frozen[0], model.frozen[0]))
        self.assertTrue(torch.equal(restored.w.data, model.w.data))

    # -- delete + fallback ---------------------------------------------------------

    def test_delete_snapshot_removes_all_files(self):
        model = _BareModel().to("npu")
        self._save(model)
        manifest_path = os.path.join(self._tmpdir, "0.json")
        blob_path = os.path.join(self._tmpdir, "0.snapshot")
        open(blob_path + ".tmp", "w").close()  # stale tmp from an interrupted convert
        self.assertTrue(os.path.exists(manifest_path))
        self.assertTrue(os.path.exists(blob_path))

        with patch("torch.distributed.get_rank", return_value=0):
            self.loader._delete_snapshot()
        for path in (manifest_path, blob_path, blob_path + ".tmp"):
            self.assertFalse(os.path.exists(path), path)

    @patch("torch.distributed.get_world_size", return_value=1)
    @patch("torch.distributed.get_rank", return_value=0)
    def test_load_model_falls_back_on_truncated_blob(self, _r, _w):
        model = _BareModel().to("npu").to("npu")
        self._save(model)
        blob_path = os.path.join(self._tmpdir, "0.snapshot")
        size = os.path.getsize(blob_path)
        with open(blob_path, "r+b") as f:
            f.truncate(size // 10)

        self.loader = self._make_loader(fast_restore=True)

        created = []
        processed = []

        def fake_process(model, model_config, target_device):
            processed.append(model)

        vllm_config = SimpleNamespace(
            device_config=SimpleNamespace(device="npu"),
            load_config=SimpleNamespace(device=None),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                enable_expert_parallel=False,
                data_parallel_size=1,
            ),
            additional_config={},
        )
        # a registration owned by a live co-resident model: must survive the fallback
        foreign_module = object()
        forward_context = {"live.layers.0.self_attn.attn": foreign_module}
        moe_layers = ["live.layers.0.mlp.experts"]
        vllm_config.compilation_config = SimpleNamespace(
            static_forward_context=forward_context,
            static_all_moe_layers=moe_layers,
        )
        model_config = SimpleNamespace(model="test-model", dtype=torch.float32, quantization=None)

        def fake_initialize_model(**kwargs):
            created.append(_BareModel().to("npu").to("npu"))
            # simulate attention/MoE layers registering themselves as built
            forward_context["model.layers.0.self_attn.attn"] = created[-1]
            moe_layers.append("model.layers.0.mlp.experts")
            return created[-1]

        with (
            patch(
                "vllm_ascend.model_loader.bigtensorloader.bigtensorloader.initialize_model",
                side_effect=fake_initialize_model,
            ),
            patch(
                "vllm_ascend.model_loader.bigtensorloader.bigtensorloader.process_weights_after_loading",
                side_effect=fake_process,
            ),
            patch.object(BigTensorLoader, "load_weights", return_value=None),
        ):
            returned = self.loader.load_model(vllm_config, model_config)

        # restore attempt + fallback fresh load
        self.assertEqual(len(created), 2)
        self.assertIs(returned, created[1])
        # the abandoned model's registration was dropped (and the fresh model
        # re-registered the same prefix after the reset -- no "Duplicate layer
        # name"), while the live model's registration survived untouched
        self.assertIs(forward_context["model.layers.0.self_attn.attn"], created[1])
        self.assertIs(forward_context["live.layers.0.self_attn.attn"], foreign_module)
        # MoE registry rolled back to the pre-load baseline, then the fresh
        # model appended its own entry
        self.assertEqual(moe_layers, ["live.layers.0.mlp.experts", "model.layers.0.mlp.experts"])
        # fresh path ran process_weights exactly once, on the fresh model
        self.assertEqual(processed, [created[1]])
        # the corrupt snapshot was deleted and regenerated as v4
        manifest_path = os.path.join(self._tmpdir, "0.json")
        deadline = time.monotonic() + 10
        while not os.path.exists(manifest_path) and time.monotonic() < deadline:
            time.sleep(0.1)
        with open(manifest_path) as manifest_file:
            self.assertEqual(json.load(manifest_file)["schema_version"], 4)
        # fallback path returns fresh weights (not the corrupt snapshot's)
        self.assertTrue(torch.equal(returned.w.data, created[1].w.data))

    @patch("torch.distributed.get_world_size", return_value=1)
    @patch("torch.distributed.get_rank", return_value=0)
    def test_load_model_restores_without_process_when_snapshot_valid(self, _r, _w):
        model = _BareModel().to("npu").to("npu")
        self._save(model)
        self.loader = self._make_loader(fast_restore=True)

        created = []
        processed = []

        def fake_initialize_model(**kwargs):
            created.append(_BareModel().to("npu").to("npu"))
            return created[-1]

        def fake_process(model, model_config, target_device):
            processed.append(model)

        vllm_config = SimpleNamespace(
            device_config=SimpleNamespace(device="npu"),
            load_config=SimpleNamespace(device=None),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                enable_expert_parallel=False,
                data_parallel_size=1,
            ),
            additional_config={},
        )
        model_config = SimpleNamespace(model="test-model", dtype=torch.float32, quantization=None)

        with (
            patch(
                "vllm_ascend.model_loader.bigtensorloader.bigtensorloader.initialize_model",
                side_effect=fake_initialize_model,
            ),
            patch(
                "vllm_ascend.model_loader.bigtensorloader.bigtensorloader.process_weights_after_loading",
                side_effect=fake_process,
            ),
            patch.object(BigTensorLoader, "load_weights", return_value=None),
        ):
            returned = self.loader.load_model(vllm_config, model_config)

        # restore-only: one init, no process, snapshot weights installed
        self.assertEqual(len(created), 1)
        self.assertEqual(processed, [])
        self.assertTrue(torch.equal(returned.w.data, model.w.data))


def _make_module(params: dict[str, torch.Tensor], buffers: dict[str, torch.Tensor] | None = None, loader=None):
    mod = torch.nn.Module()
    for name, tensor in params.items():
        param = torch.nn.Parameter(tensor.clone(), requires_grad=False)
        if loader is not None:
            param.weight_loader = loader
        mod.register_parameter(name, param)
    for name, tensor in (buffers or {}).items():
        mod.register_buffer(name, tensor.clone())
    return mod


class TestSnapshotParamLifecycle(unittest.TestCase):
    """CPU roundtrip tests for move_parameter aliases, retired params, and empty params."""

    _BTL = "vllm_ascend.model_loader.bigtensorloader.bigtensorloader"

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp(prefix="snapshot_v3_param_lifecycle_")
        self.addCleanup(shutil.rmtree, self._tmpdir)
        for target, value in (("torch.distributed.get_rank", 0), ("torch.distributed.get_world_size", 1)):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.loader = self._make_loader()

    def _make_loader(self, directory: str | None = None, fast_restore: bool = False) -> BigTensorLoader:
        loader = BigTensorLoader(LoadConfig(load_format="bigtensorloader"))
        loader._config = BigTensorConfig(
            fast_restore=fast_restore, checkpoint_path=directory or self._tmpdir, bulk_h2d=True, bulk_chunk_mb=1
        )
        return loader

    def _write_manifest(self, manifest: dict, directory: str | None = None) -> None:
        with open(os.path.join(directory or self._tmpdir, "0.json"), "w") as f:
            json.dump(manifest, f)

    def _read_manifest(self, directory: str | None = None) -> dict:
        with open(os.path.join(directory or self._tmpdir, "0.json")) as f:
            return json.load(f)

    def _save_and_restore(self, src: torch.nn.Module, dst: torch.nn.Module) -> dict:
        self.loader._save_snapshot_async(src)
        manifest = self._read_manifest()
        self.loader.restore_snapshot(dst, torch.device("cpu"))
        return manifest

    @staticmethod
    def _configs(model_name: str) -> tuple[SimpleNamespace, SimpleNamespace, dict]:
        vc = SimpleNamespace(
            device_config=SimpleNamespace(device="cpu"),
            load_config=SimpleNamespace(device=None),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=False, data_parallel_size=1
            ),
            additional_config={},
            compilation_config=None,
        )
        mc = SimpleNamespace(
            model=model_name, dtype=torch.float32, quantization="ascend", word_embeddings_untied_by_checkpoint=False
        )
        return vc, mc, BigTensorLoader._fingerprint(vc, mc)

    def _rebuild_and_hit(
        self,
        vc: SimpleNamespace,
        mc: SimpleNamespace,
        init_fn,
        ckpt: dict[str, torch.Tensor],
        directory: str | None = None,
    ) -> tuple[torch.nn.Module, torch.nn.Module, dict]:
        target_dir = directory or self._tmpdir
        manifest_path = os.path.join(target_dir, "0.json")
        self.loader = self._make_loader(target_dir, fast_restore=True)
        items = list(ckpt.items())
        with (
            patch(f"{self._BTL}.initialize_model", side_effect=init_fn),
            patch.object(BigTensorLoader, "load_weights", side_effect=lambda m, _: m.load_weights(items)),
        ):
            fallback = self.loader.load_model(vc, mc)
            deadline = time.monotonic() + 10
            while not os.path.exists(manifest_path) and time.monotonic() < deadline:
                time.sleep(0.05)
            regenerated = self._read_manifest(target_dir)
            restored = self.loader.load_model(vc, mc)
        return fallback, restored, regenerated

    @staticmethod
    def _make_reloadable_model_factory(processed: list[torch.nn.Module]):
        base_specs = {
            "weight": torch.zeros((2, 4), dtype=torch.float32),
            "absorbed_scale_inv": torch.zeros((2,), dtype=torch.float32),
            "weight_scale_inv": torch.zeros((1, 3), dtype=torch.float32),
            "alt_scale": torch.ones((3, 1), dtype=torch.int32),
        }

        class _Method(QuantizeMethodBase):
            def create_weights(self, layer, *args, **kwargs):
                pass

            def apply(self, layer, *args, **kwargs):
                return layer.weight

            def process_weights_after_loading(self, layer):
                processed.append(layer)
                replace_parameter(layer, "weight", layer.weight.data * layer.absorbed_scale_inv.data[:, None])
                retire_parameter(layer, "absorbed_scale_inv")
                move_parameter(layer, "weight_scale_inv", "weight_scale")
                set_kernel_parameter(layer, "weight_scale", layer.weight_scale_inv.data.t().contiguous().clone())

        quant_method = _Method()

        class _Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = _make_module(base_specs, loader=default_weight_loader)
                self.layer.quant_method = quant_method

            def load_weights(self, weights):
                params = dict(self.named_parameters(remove_duplicate=False))
                for name, tensor in weights:
                    params[name].weight_loader(params[name], tensor)
                return {name for name, _ in weights}

        return _Model

    @staticmethod
    def _make_ckpt(base: float, scale: float, inv: float) -> dict[str, torch.Tensor]:
        return {
            "layer.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4) + base,
            "layer.absorbed_scale_inv": torch.tensor([scale, scale + 1.0], dtype=torch.float32),
            "layer.weight_scale_inv": torch.arange(3, dtype=torch.float32).reshape(1, 3) + inv,
        }

    def test_roundtrip_move_parameter_alias_and_retired_param(self):
        specs = {
            "weight": torch.arange(32, dtype=torch.int8).reshape(4, 8),
            "weight_scale_inv": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "absorbed_scale_inv": torch.tensor([1.5, 2.5], dtype=torch.float32),
        }
        src, dst, loader = torch.nn.Module(), torch.nn.Module(), object()
        src.linear, dst.linear = _make_module(specs), _make_module(specs, loader=loader)
        packed = torch.tensor([[11], [22], [33], [44]], dtype=torch.int32)
        transposed = src.linear.weight_scale_inv.data.t().contiguous().clone()
        move_parameter(src.linear, "weight", "weight_packed")
        src.linear.weight_packed.data = packed
        move_parameter(src.linear, "weight_scale_inv", "weight_scale")
        set_kernel_parameter(src.linear, "weight_scale", transposed)
        retire_parameter(src.linear, "absorbed_scale_inv")

        manifest = self._save_and_restore(src, dst)
        entry = manifest["tensors"]["linear.weight_packed"]
        self.assertEqual((entry["same_param"], entry["alias_of"]), (True, "linear.weight"))
        self.assertIs(dst.linear.weight_packed.weight_loader, loader)
        for src_name, dst_name, expected in (
            ("weight", "weight_packed", packed),
            ("weight_scale_inv", "weight_scale", transposed),
        ):
            param = getattr(dst.linear, dst_name)
            self.assertIs(param, getattr(dst.linear, src_name))
            self.assertEqual(param.runtime_name, dst_name)
            self.assertTrue(torch.equal(param.data, expected))
        self.assertTrue(getattr(dst.linear.absorbed_scale_inv, "retired", False))
        self.assertIsNone(get_live_param(dst.linear, "absorbed_scale_inv"))
        self.assertTrue(torch.equal(dst.linear.absorbed_scale_inv.data, specs["absorbed_scale_inv"]))
        self.assertEqual(set(kernel_parameters(dst.linear)), {"weight_packed", "weight_scale"})

    def test_roundtrip_independent_and_aliased_empty_params(self):
        moe_specs = {
            "w13_weight": torch.ones(2, 4, 4, dtype=torch.bfloat16),
            "w2_weight": torch.full((2, 4, 4), 2.0, dtype=torch.bfloat16),
        }
        packed_specs = {
            "w13_weight_packed": torch.ones(2, 4, dtype=torch.uint8),
            "w2_weight_packed": torch.full((2, 4), 2, dtype=torch.uint8),
        }
        src, dst = torch.nn.Module(), torch.nn.Module()
        for root in (src, dst):
            root.moe, root.packed_moe = _make_module(moe_specs), _make_module(packed_specs)
        src.moe.w13_weight_list = [t.clone() for t in src.moe.w13_weight.data.unbind(dim=0)]
        for name in ("w13_weight", "w2_weight"):
            replace_parameter(src.moe, name, getattr(src.moe, name).new_empty(0))
            move_parameter(src.packed_moe, f"{name}_packed", name)
            replace_parameter(src.packed_moe, name, getattr(src.packed_moe, name).new_empty(0))
        orig = {name: getattr(dst.moe, name) for name in ("w13_weight", "w2_weight")}

        manifest = self._save_and_restore(src, dst)
        for name in ("w13_weight", "w2_weight"):
            self.assertNotIn("alias_of", manifest["tensors"][f"moe.{name}"])
            self.assertIs(getattr(dst.moe, name), orig[name])
            self.assertEqual(getattr(dst.moe, name).numel(), 0)
            self.assertIsNone(get_live_param(dst.moe, name))
            self.assertIs(getattr(dst.packed_moe, name), getattr(dst.packed_moe, f"{name}_packed"))
            self.assertEqual(getattr(dst.packed_moe, name).numel(), 0)
        self.assertIsNot(dst.moe.w13_weight, dst.moe.w2_weight)
        self.assertIsNot(dst.packed_moe.w13_weight, dst.packed_moe.w2_weight)
        self.assertEqual((kernel_parameters(dst.moe), len(dst.moe.w13_weight_list)), ({}, 2))

    def test_roundtrip_same_param_alias_on_shared_storage(self):
        buf = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        zeros = {"weight_scale_inv": torch.zeros_like(buf), "retired_shared": torch.zeros_like(buf)}
        src, dst = torch.nn.Module(), torch.nn.Module()
        for root in (src, dst):
            root.anchor, root.layer = _make_module({}, {"shared_buf": buf}), _make_module(zeros)
        src.layer.weight_scale_inv.data = src.anchor.shared_buf
        move_parameter(src.layer, "weight_scale_inv", "weight_scale")
        src.layer.retired_shared.data = src.anchor.shared_buf
        retire_parameter(src.layer, "retired_shared")

        manifest = self._save_and_restore(src, dst)
        inv_entry = manifest["tensors"]["layer.weight_scale_inv"]
        scale_entry = manifest["tensors"]["layer.weight_scale"]
        self.assertEqual(inv_entry["alias_of"], "anchor.shared_buf")
        self.assertNotIn("same_param", inv_entry)
        self.assertEqual((scale_entry["alias_of"], scale_entry["same_param"]), ("layer.weight_scale_inv", True))
        self.assertIs(dst.layer.weight_scale, dst.layer.weight_scale_inv)
        self.assertIsNot(dst.layer.weight_scale, dst.layer.retired_shared)
        self.assertEqual(dst.layer.weight_scale.data_ptr(), dst.anchor.shared_buf.data_ptr())
        self.assertEqual(dst.layer.weight_scale.runtime_name, "weight_scale")
        self.assertTrue(getattr(dst.layer.retired_shared, "retired", False))
        self.assertIsNone(get_live_param(dst.layer, "retired_shared"))
        self.assertTrue(torch.equal(dst.layer.weight_scale.data, buf))
        self.assertEqual(kernel_parameters(dst.layer), {"weight_scale": dst.layer.weight_scale})

    def test_same_param_alias_descriptor_mismatch_rejected_and_rebuilt(self):
        processed: list[torch.nn.Module] = []
        model_cls = self._make_reloadable_model_factory(processed)
        ckpt = self._make_ckpt(1.0, 2.0, 10.0)
        vc, mc, fp = self._configs("alias-descriptor-check")

        src = model_cls()
        src.load_weights(list(ckpt.items()))
        src.layer.quant_method.process_weights_after_loading(src.layer)
        processed.clear()
        self.loader._save_snapshot_async(src, fingerprint=fp)
        valid_json = json.dumps(self._read_manifest())

        for label, fields in (
            ("shape_mismatch", {"shape": [1, 3]}),
            ("bool_shape_dim", {"shape": [3, True]}),
            ("float_shape_dim", {"shape": [3, 1.0]}),
            ("dtype_mismatch", {"dtype": "int32"}),
            ("wrong_primary_target", {"alias_of": "layer.alt_scale"}),
        ):
            with self.subTest(case=label):
                tampered = json.loads(valid_json)
                tampered["tensors"]["layer.weight_scale"].update(fields)
                self._write_manifest(tampered)
                target = model_cls()
                with self.assertRaisesRegex(RuntimeError, "manifest has"):
                    self.loader.restore_snapshot(target, torch.device("cpu"), fingerprint=fp)
                self.assertNotIn("weight_scale", target.layer._parameters)

        fallback, restored, regen = self._rebuild_and_hit(vc, mc, lambda **_: model_cls(), ckpt)
        self.assertEqual(processed, [fallback.layer])
        self.assertEqual(regen["tensors"]["layer.weight_scale"]["alias_of"], "layer.weight_scale_inv")
        expected = ckpt["layer.weight_scale_inv"].t().contiguous()
        for model in (fallback, restored):
            self.assertIs(model.layer.weight_scale_inv, model.layer.weight_scale)
            self.assertTrue(torch.equal(model.layer.weight_scale.data, expected))

    def test_v3_manifest_rejected_rebuilt_and_refit_twice(self):
        processed: list[torch.nn.Module] = []
        model_cls = self._make_reloadable_model_factory(processed)
        ckpt_a, ckpt_b, ckpt_c = (
            self._make_ckpt(1.0, 2.0, 10.0),
            self._make_ckpt(100.0, 4.0, 20.0),
            self._make_ckpt(200.0, 6.0, 30.0),
        )

        def assert_state(model, ckpt, orig_scale=None, orig_ptr=None):
            ly = model.layer
            self.assertIs(ly.weight_scale_inv, ly.weight_scale)
            if orig_scale is not None:
                self.assertIs(ly.weight_scale, orig_scale)
                self.assertEqual(ly.weight_scale.data_ptr(), orig_ptr)
            self.assertIs(ly.weight_scale_inv.weight_loader, default_weight_loader)
            self.assertEqual(ly.weight_scale.runtime_name, "weight_scale")
            self.assertTrue(getattr(ly.absorbed_scale_inv, "retired", False))
            self.assertIsNone(get_live_param(ly, "absorbed_scale_inv"))
            self.assertEqual(set(kernel_parameters(ly)), {"weight", "weight_scale", "alt_scale"})
            self.assertTrue(torch.equal(ly.weight_scale.data, ckpt["layer.weight_scale_inv"].t().contiguous()))
            expected_w = ckpt["layer.weight"] * ckpt["layer.absorbed_scale_inv"][:, None]
            self.assertTrue(torch.equal(ly.weight.data, expected_w))

        def refit_twice(model, mc, expect_direct: bool):
            orig_scale, orig_ptr, snaps = model.layer.weight_scale, model.layer.weight_scale.data_ptr(), []
            for ckpt in (ckpt_b, ckpt_c):
                start_reload(model)
                self.assertEqual(direct_reload_active(model), expect_direct)
                model.load_weights(list(ckpt.items()))
                finish_reload(model, mc, torch.device("cpu"))
                assert_state(model, ckpt, orig_scale, orig_ptr)
                snaps.append((model.layer.weight.data.clone(), model.layer.weight_scale.data.clone()))
            self.assertFalse(torch.equal(snaps[0][0], snaps[1][0]))
            self.assertFalse(torch.equal(snaps[0][1], snaps[1][1]))

        def init_model(**_):
            model = model_cls()
            record_metadata_for_reloading(model)
            return model

        for mode in ("layerwise", "direct"):
            is_direct = mode == "direct"
            with self.subTest(reload_mode=mode), tempfile.TemporaryDirectory() as mode_dir:
                processed.clear()
                vc, mc, fp = self._configs(f"retired-alias-{mode}")
                self.loader = self._make_loader(mode_dir, fast_restore=True)
                legacy = model_cls()
                legacy.load_weights(list(ckpt_a.items()))
                del legacy.layer.absorbed_scale_inv, legacy.layer.weight_scale_inv
                legacy.layer.register_parameter(
                    "weight_scale", torch.nn.Parameter(ckpt_a["layer.weight_scale_inv"].t().contiguous(), False)
                )
                self.loader._save_snapshot_async(
                    legacy, fingerprint=fp, removed_params=["layer.absorbed_scale_inv", "layer.weight_scale_inv"]
                )
                self._write_manifest({**self._read_manifest(mode_dir), "schema_version": 3}, mode_dir)

                if not is_direct:
                    direct_target = model_cls()
                    with self.assertRaisesRegex(RuntimeError, "schema_version"):
                        self.loader.restore_snapshot(direct_target, torch.device("cpu"), fingerprint=fp)
                    self.assertIn("weight_scale_inv", direct_target.layer._parameters)
                    self.assertIs(direct_target.layer.weight_scale_inv.weight_loader, default_weight_loader)

                with patch.dict(os.environ, {"VLLM_RELOAD_MODE": mode}):
                    self.assertEqual(direct_reload_enabled(), is_direct)
                    fallback, restored, regen = self._rebuild_and_hit(vc, mc, init_model, ckpt_a, directory=mode_dir)
                    self.assertEqual((regen["schema_version"], regen["removed_params"]), (4, []))
                    entry = regen["tensors"]["layer.weight_scale"]
                    self.assertEqual((entry["same_param"], entry["alias_of"]), (True, "layer.weight_scale_inv"))
                    self.assertEqual(processed, [fallback.layer])
                    assert_state(fallback, ckpt_a)
                    assert_state(restored, ckpt_a)
                    self.assertEqual(hasattr(fallback, "_ckpt_param_names"), is_direct)
                    self.assertEqual(hasattr(fallback.layer.weight_scale_inv, "_ckpt"), is_direct)
                    refit_twice(fallback, mc, is_direct)
                    if not is_direct:
                        # Fast restore skips PWAL and omits direct-reload checkpoint layouts.
                        refit_twice(restored, mc, False)


if __name__ == "__main__":
    unittest.main()
