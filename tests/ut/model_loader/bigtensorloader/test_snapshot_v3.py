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


class TestSnapshotParamLifecycle(unittest.TestCase):
    """CPU roundtrip tests for move_parameter aliases, retired params, and empty params."""

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp(prefix="snapshot_v3_param_lifecycle_")
        # DefaultModelLoader.__init__ rejects BigTensorLoader-specific extra_config
        # keys on upstream main/v0.34.0 (pre-existing); construct with an empty
        # extra_config and assign BigTensorConfig directly for snapshot v3 tests.
        self.loader = BigTensorLoader(LoadConfig(load_format="bigtensorloader"))
        self.loader._config = BigTensorConfig(
            checkpoint_path=self._tmpdir,
            bulk_h2d=True,
            bulk_chunk_mb=1,
        )

    def tearDown(self):
        for fname in os.listdir(self._tmpdir):
            os.remove(os.path.join(self._tmpdir, fname))
        os.rmdir(self._tmpdir)

    def _save_and_restore(self, src_model: torch.nn.Module, dst_model: torch.nn.Module) -> dict:
        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_world_size", return_value=1),
        ):
            self.loader._save_snapshot_async(src_model)
            with open(os.path.join(self._tmpdir, "0.json")) as f:
                manifest = json.load(f)
            self.loader.restore_snapshot(dst_model, torch.device("cpu"))
        return manifest

    def test_roundtrip_move_parameter_alias_and_retired_param(self):
        def build_model() -> torch.nn.Module:
            root = torch.nn.Module()
            root.linear = torch.nn.Module()
            root.linear.register_parameter(
                "weight", torch.nn.Parameter(torch.arange(32, dtype=torch.int8).reshape(4, 8), requires_grad=False)
            )
            root.linear.register_parameter(
                "weight_scale_inv",
                torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3), requires_grad=False),
            )
            root.linear.register_parameter(
                "absorbed_scale_inv",
                torch.nn.Parameter(torch.tensor([1.5, 2.5], dtype=torch.float32), requires_grad=False),
            )
            return root

        src = build_model()
        packed = torch.tensor([[11], [22], [33], [44]], dtype=torch.int32)
        move_parameter(src.linear, "weight", "weight_packed")
        src.linear.weight_packed.data = packed
        transposed_scale = src.linear.weight_scale_inv.data.t().contiguous().clone()
        move_parameter(src.linear, "weight_scale_inv", "weight_scale")
        set_kernel_parameter(src.linear, "weight_scale", transposed_scale)
        retire_parameter(src.linear, "absorbed_scale_inv")

        dst = build_model()
        weight_loader = object()
        dst.linear.weight.weight_loader = weight_loader

        manifest = self._save_and_restore(src, dst)

        self.assertTrue(manifest["tensors"]["linear.weight_packed"]["same_param"])
        self.assertEqual(manifest["tensors"]["linear.weight_packed"]["alias_of"], "linear.weight")
        self.assertIs(dst.linear.weight_packed, dst.linear.weight)
        self.assertIs(dst.linear.weight_packed.weight_loader, weight_loader)
        self.assertEqual(dst.linear.weight_packed.runtime_name, "weight_packed")
        self.assertTrue(torch.equal(dst.linear.weight_packed.data, packed))

        self.assertIs(dst.linear.weight_scale, dst.linear.weight_scale_inv)
        self.assertEqual(dst.linear.weight_scale.runtime_name, "weight_scale")
        self.assertTrue(torch.equal(dst.linear.weight_scale.data, transposed_scale))

        self.assertTrue(getattr(dst.linear.absorbed_scale_inv, "retired", False))
        self.assertIsNone(get_live_param(dst.linear, "absorbed_scale_inv"))
        self.assertTrue(torch.equal(dst.linear.absorbed_scale_inv.data, src.linear.absorbed_scale_inv.data))
        self.assertEqual(set(kernel_parameters(dst.linear)), {"weight_packed", "weight_scale"})

    def test_roundtrip_independent_and_aliased_empty_params(self):
        def build_model() -> torch.nn.Module:
            root = torch.nn.Module()
            root.moe = torch.nn.Module()
            root.moe.register_parameter(
                "w13_weight", torch.nn.Parameter(torch.ones(2, 4, 4, dtype=torch.bfloat16), requires_grad=False)
            )
            root.moe.register_parameter(
                "w2_weight", torch.nn.Parameter(torch.full((2, 4, 4), 2.0, dtype=torch.bfloat16), requires_grad=False)
            )
            root.packed_moe = torch.nn.Module()
            root.packed_moe.register_parameter(
                "w13_weight_packed", torch.nn.Parameter(torch.ones(2, 4, dtype=torch.uint8), requires_grad=False)
            )
            root.packed_moe.register_parameter(
                "w2_weight_packed", torch.nn.Parameter(torch.full((2, 4), 2, dtype=torch.uint8), requires_grad=False)
            )
            return root

        src = build_model()
        src.moe.w13_weight_list = [t.clone() for t in src.moe.w13_weight.data.unbind(dim=0)]
        replace_parameter(src.moe, "w13_weight", src.moe.w13_weight.new_empty(0))
        replace_parameter(src.moe, "w2_weight", src.moe.w2_weight.new_empty(0))

        move_parameter(src.packed_moe, "w13_weight_packed", "w13_weight")
        move_parameter(src.packed_moe, "w2_weight_packed", "w2_weight")
        replace_parameter(src.packed_moe, "w13_weight", src.packed_moe.w13_weight.new_empty(0))
        replace_parameter(src.packed_moe, "w2_weight", src.packed_moe.w2_weight.new_empty(0))

        dst = build_model()
        orig_w13 = dst.moe.w13_weight
        orig_w2 = dst.moe.w2_weight

        manifest = self._save_and_restore(src, dst)

        self.assertNotIn("alias_of", manifest["tensors"]["moe.w13_weight"])
        self.assertNotIn("alias_of", manifest["tensors"]["moe.w2_weight"])
        self.assertIs(dst.moe.w13_weight, orig_w13)
        self.assertIs(dst.moe.w2_weight, orig_w2)
        self.assertIsNot(dst.moe.w13_weight, dst.moe.w2_weight)
        self.assertEqual(dst.moe.w13_weight.numel(), 0)
        self.assertEqual(dst.moe.w2_weight.numel(), 0)
        self.assertIsNone(get_live_param(dst.moe, "w13_weight"))
        self.assertIsNone(get_live_param(dst.moe, "w2_weight"))
        self.assertEqual(kernel_parameters(dst.moe), {})
        self.assertEqual(len(dst.moe.w13_weight_list), 2)

        self.assertIs(dst.packed_moe.w13_weight, dst.packed_moe.w13_weight_packed)
        self.assertIs(dst.packed_moe.w2_weight, dst.packed_moe.w2_weight_packed)
        self.assertIsNot(dst.packed_moe.w13_weight, dst.packed_moe.w2_weight)
        self.assertEqual(dst.packed_moe.w13_weight.numel(), 0)
        self.assertEqual(dst.packed_moe.w2_weight.numel(), 0)

    def test_roundtrip_same_param_alias_on_shared_storage(self):
        def build_model() -> torch.nn.Module:
            root = torch.nn.Module()
            root.anchor = torch.nn.Module()
            root.anchor.register_buffer("shared_buf", torch.arange(6, dtype=torch.float32).reshape(2, 3))
            root.layer = torch.nn.Module()
            root.layer.register_parameter(
                "weight_scale_inv",
                torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float32), requires_grad=False),
            )
            root.layer.register_parameter(
                "retired_shared",
                torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float32), requires_grad=False),
            )
            return root

        src = build_model()
        # Distinct nn.Parameter objects sharing storage with an earlier buffer entry.
        src.layer.weight_scale_inv.data = src.anchor.shared_buf
        move_parameter(src.layer, "weight_scale_inv", "weight_scale")
        src.layer.retired_shared.data = src.anchor.shared_buf
        retire_parameter(src.layer, "retired_shared")

        dst = build_model()
        manifest = self._save_and_restore(src, dst)

        self.assertEqual(manifest["tensors"]["layer.weight_scale_inv"]["alias_of"], "anchor.shared_buf")
        self.assertNotIn("same_param", manifest["tensors"]["layer.weight_scale_inv"])
        self.assertEqual(manifest["tensors"]["layer.weight_scale"]["alias_of"], "layer.weight_scale_inv")
        self.assertTrue(manifest["tensors"]["layer.weight_scale"]["same_param"])

        self.assertIs(dst.layer.weight_scale, dst.layer.weight_scale_inv)
        self.assertIsNot(dst.layer.weight_scale, dst.layer.retired_shared)
        self.assertEqual(dst.layer.weight_scale.data_ptr(), dst.anchor.shared_buf.data_ptr())
        self.assertEqual(dst.layer.weight_scale.runtime_name, "weight_scale")
        self.assertTrue(torch.equal(dst.layer.weight_scale.data, src.anchor.shared_buf))
        self.assertTrue(getattr(dst.layer.retired_shared, "retired", False))
        self.assertIsNone(get_live_param(dst.layer, "retired_shared"))
        self.assertEqual(kernel_parameters(dst.layer), {"weight_scale": dst.layer.weight_scale})

    @staticmethod
    def _flatquant_configs(model_name: str) -> tuple[SimpleNamespace, SimpleNamespace, dict]:
        vllm_config = SimpleNamespace(
            device_config=SimpleNamespace(device="cpu"),
            load_config=SimpleNamespace(device=None),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=False, data_parallel_size=1
            ),
            additional_config={},
            compilation_config=None,
        )
        model_config = SimpleNamespace(model=model_name, dtype=torch.float32, quantization="ascend")
        return vllm_config, model_config, BigTensorLoader._fingerprint(vllm_config, model_config)

    @staticmethod
    def _build_flatquant_model(scale: torch.Tensor | None = None) -> torch.nn.Module:
        root = torch.nn.Module()
        root.linear = torch.nn.Module()
        weight = torch.nn.Parameter(torch.arange(32, dtype=torch.int8).reshape(4, 8), requires_grad=False)
        weight.weight_loader = object()
        root.linear.register_parameter("weight", weight)
        if scale is not None:
            root.linear.register_parameter("weight_scale", torch.nn.Parameter(scale.clone(), requires_grad=False))
        return root

    @staticmethod
    def _apply_flatquant_pwal(model: torch.nn.Module, packed: torch.Tensor) -> None:
        move_parameter(model.linear, "weight", "weight_packed")
        model.linear.weight_packed.data = packed.clone()
        model.linear.weight_packed.__dict__.pop("retired", None)

    def _rebuild_and_reload_flatquant(
        self,
        vllm_config: SimpleNamespace,
        model_config: SimpleNamespace,
        packed: torch.Tensor,
        scale: torch.Tensor | None = None,
    ) -> tuple[torch.nn.Module, torch.nn.Module, list[object], dict]:
        manifest_path = os.path.join(self._tmpdir, "0.json")
        self.loader._config = BigTensorConfig(
            fast_restore=True, checkpoint_path=self._tmpdir, bulk_h2d=True, bulk_chunk_mb=1
        )
        created, loaders, processed = [], [], []

        def fake_init(**_):
            model = self._build_flatquant_model(scale)
            created.append(model)
            loaders.append(model.linear.weight.weight_loader)
            return model

        def fake_process(model, *_):
            processed.append(model)
            self._apply_flatquant_pwal(model, packed)

        btl = "vllm_ascend.model_loader.bigtensorloader.bigtensorloader"
        with (
            patch(f"{btl}.initialize_model", side_effect=fake_init),
            patch(f"{btl}.process_weights_after_loading", side_effect=fake_process),
            patch.object(BigTensorLoader, "load_weights", return_value=None),
        ):
            fallback = self.loader.load_model(vllm_config, model_config)
            deadline = time.monotonic() + 10
            while not os.path.exists(manifest_path) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(os.path.exists(manifest_path))
            with open(manifest_path) as f:
                regenerated = json.load(f)
            restored = self.loader.load_model(vllm_config, model_config)

        self.assertEqual((len(created), processed), (3, [created[1]]))
        return fallback, restored, loaders, regenerated

    @patch("torch.distributed.get_world_size", return_value=1)
    @patch("torch.distributed.get_rank", return_value=0)
    def test_pre_change_v3_flatquant_manifest_invalidated_and_regenerated(self, _r, _w):
        packed = torch.tensor([[11], [22], [33], [44]], dtype=torch.int32)
        vllm_config, model_config, fp = self._flatquant_configs("flatquant-test")

        # Persist a pre-change FlatQuant snapshot (schema v3, `weight` in removed_params).
        legacy_model = self._build_flatquant_model()
        delattr(legacy_model.linear, "weight")
        legacy_model.linear.register_parameter("weight_packed", torch.nn.Parameter(packed.clone(), requires_grad=False))
        self.loader._save_snapshot_async(legacy_model, fingerprint=fp, removed_params=["linear.weight"])
        manifest_path = os.path.join(self._tmpdir, "0.json")
        with open(manifest_path) as f:
            legacy_manifest = json.load(f)
        legacy_manifest["schema_version"] = 3
        with open(manifest_path, "w") as f:
            json.dump(legacy_manifest, f)

        # Direct restore rejects the stale v3 manifest without deleting `weight`.
        direct_target = self._build_flatquant_model()
        direct_loader = direct_target.linear.weight.weight_loader
        with self.assertRaisesRegex(RuntimeError, "schema_version"):
            self.loader.restore_snapshot(direct_target, torch.device("cpu"), fingerprint=fp)
        self.assertIn("weight", direct_target.linear._parameters)
        self.assertIs(direct_target.linear.weight.weight_loader, direct_loader)

        fallback, restored, loaders, regenerated = self._rebuild_and_reload_flatquant(vllm_config, model_config, packed)
        self.assertEqual(regenerated["schema_version"], 4)
        self.assertEqual(regenerated["removed_params"], [])
        self.assertTrue(regenerated["tensors"]["linear.weight_packed"]["same_param"])
        self.assertEqual(regenerated["tensors"]["linear.weight_packed"]["alias_of"], "linear.weight")
        for model, expected_loader in ((fallback, loaders[1]), (restored, loaders[2])):
            named = dict(model.named_parameters(remove_duplicate=False))
            self.assertIn("linear.weight", named)
            self.assertIn("linear.weight_packed", named)
            self.assertIs(model.linear.weight, model.linear.weight_packed)
            self.assertIs(model.linear.weight.weight_loader, expected_loader)
            self.assertEqual(model.linear.weight.runtime_name, "weight_packed")
            self.assertEqual(kernel_parameters(model.linear), {"weight_packed": model.linear.weight_packed})
            self.assertTrue(torch.equal(model.linear.weight_packed.data, packed))

    @patch("torch.distributed.get_world_size", return_value=1)
    @patch("torch.distributed.get_rank", return_value=0)
    def test_same_param_alias_descriptor_mismatch_rejected_and_rebuilt(self, _r, _w):
        packed = torch.tensor([[11], [22], [33], [44]], dtype=torch.int32)
        scale = torch.tensor([[0.5], [0.25], [0.75], [1.0]], dtype=torch.float32)
        vllm_config, model_config, fp = self._flatquant_configs("flatquant-alias-check")

        src = self._build_flatquant_model(scale)
        self._apply_flatquant_pwal(src, packed)
        self.loader._save_snapshot_async(src, fingerprint=fp)
        manifest_path = os.path.join(self._tmpdir, "0.json")
        with open(manifest_path) as f:
            valid_manifest = f.read()

        for label, fields in (
            ("shape_mismatch", {"shape": [2, 2]}),
            ("bool_shape_dim", {"shape": [4, True]}),
            ("float_shape_dim", {"shape": [4, 1.0]}),
            ("dtype_mismatch", {"dtype": "float32"}),
            ("wrong_primary_target", {"alias_of": "linear.weight_scale"}),
        ):
            with self.subTest(case=label):
                tampered = json.loads(valid_manifest)
                tampered["tensors"]["linear.weight_packed"].update(fields)
                with open(manifest_path, "w") as f:
                    json.dump(tampered, f)
                target = self._build_flatquant_model(scale)
                with self.assertRaisesRegex(RuntimeError, "manifest has"):
                    self.loader.restore_snapshot(target, torch.device("cpu"), fingerprint=fp)
                self.assertNotIn("weight_packed", target.linear._parameters)

        # Reuse the last tampered manifest (wrong_primary_target) to verify load_model() rebuild.
        fallback, restored, _, regenerated = self._rebuild_and_reload_flatquant(
            vllm_config, model_config, packed, scale
        )
        self.assertEqual(regenerated["tensors"]["linear.weight_packed"]["alias_of"], "linear.weight")
        for model in (fallback, restored):
            self.assertIs(model.linear.weight, model.linear.weight_packed)
            self.assertTrue(torch.equal(model.linear.weight_packed.data, packed))

    @patch("torch.distributed.get_world_size", return_value=1)
    @patch("torch.distributed.get_rank", return_value=0)
    def test_v3_rebuild_followed_by_two_production_refits_with_retired_and_alias(self, _r, _w):
        cpu = torch.device("cpu")
        btl = "vllm_ascend.model_loader.bigtensorloader.bigtensorloader"
        processed: list[torch.nn.Module] = []

        class _Method(QuantizeMethodBase):
            def create_weights(self, layer, *weight_args, **extra_weight_attrs):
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
                self.layer = torch.nn.Module()
                self.layer.quant_method = quant_method
                for name, shape in (("weight", (2, 4)), ("absorbed_scale_inv", (2,)), ("weight_scale_inv", (2, 3))):
                    p = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float32), requires_grad=False)
                    p.weight_loader = default_weight_loader
                    self.layer.register_parameter(name, p)

            def load_weights(self, weights):
                params = dict(self.named_parameters(remove_duplicate=False))
                for name, tensor in weights:
                    params[name].weight_loader(params[name], tensor)
                return {name for name, _ in weights}

        ckpt_a, ckpt_b, ckpt_c = (
            {
                "layer.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4) + base,
                "layer.absorbed_scale_inv": torch.tensor([s, s + 1.0], dtype=torch.float32),
                "layer.weight_scale_inv": torch.arange(6, dtype=torch.float32).reshape(2, 3) + inv,
            }
            for base, s, inv in ((1.0, 2.0, 10.0), (100.0, 4.0, 20.0), (200.0, 6.0, 30.0))
        )

        def assert_state(model, ckpt, orig_scale=None, orig_ptr=None):
            ly = model.layer
            self.assertIs(ly.weight_scale_inv, ly.weight_scale)
            self.assertIs(ly.weight_scale if orig_scale is None else orig_scale, ly.weight_scale)
            self.assertEqual(ly.weight_scale.data_ptr(), ly.weight_scale.data_ptr() if orig_ptr is None else orig_ptr)
            self.assertIs(ly.weight_scale_inv.weight_loader, default_weight_loader)
            self.assertEqual(
                (ly.weight_scale.runtime_name, getattr(ly.absorbed_scale_inv, "retired", False)), ("weight_scale", True)
            )
            self.assertIsNone(get_live_param(ly, "absorbed_scale_inv"))
            self.assertEqual(set(kernel_parameters(ly)), {"weight", "weight_scale"})
            self.assertTrue(torch.equal(ly.weight_scale.data, ckpt["layer.weight_scale_inv"].t().contiguous()))
            self.assertTrue(
                torch.equal(ly.weight.data, ckpt["layer.weight"] * ckpt["layer.absorbed_scale_inv"][:, None])
            )

        def refit_twice(model, model_config, expect_direct: bool):
            orig_scale, orig_ptr = model.layer.weight_scale, model.layer.weight_scale.data_ptr()
            snaps = []
            for ckpt in (ckpt_b, ckpt_c):
                start_reload(model)
                self.assertEqual(direct_reload_active(model), expect_direct)
                model.load_weights(list(ckpt.items()))
                finish_reload(model, model_config, cpu)
                assert_state(model, ckpt, orig_scale, orig_ptr)
                snaps.append((model.layer.weight.data.clone(), model.layer.weight_scale.data.clone()))
            self.assertFalse(torch.equal(snaps[0][0], snaps[1][0]))
            self.assertFalse(torch.equal(snaps[0][1], snaps[1][1]))

        def init_model(**_):
            m = _Model()
            record_metadata_for_reloading(m)
            return m

        for mode in ("layerwise", "direct"):
            is_direct = mode == "direct"
            with self.subTest(reload_mode=mode), tempfile.TemporaryDirectory() as mode_dir:
                processed.clear()
                vc, mc, fp = self._flatquant_configs(f"retired-alias-{mode}")
                mc.word_embeddings_untied_by_checkpoint = False
                self.loader._config = BigTensorConfig(
                    fast_restore=True, checkpoint_path=mode_dir, bulk_h2d=True, bulk_chunk_mb=1
                )
                legacy = _Model()
                legacy.load_weights(list(ckpt_a.items()))
                del legacy.layer.absorbed_scale_inv, legacy.layer.weight_scale_inv
                legacy.layer.register_parameter(
                    "weight_scale", torch.nn.Parameter(ckpt_a["layer.weight_scale_inv"].t().contiguous(), False)
                )
                self.loader._save_snapshot_async(
                    legacy, fingerprint=fp, removed_params=["layer.absorbed_scale_inv", "layer.weight_scale_inv"]
                )
                mp = os.path.join(mode_dir, "0.json")
                with open(mp, "r+") as f:
                    manifest = {**json.load(f), "schema_version": 3}
                    f.seek(0)
                    json.dump(manifest, f)
                    f.truncate()
                with (
                    patch.dict(os.environ, {"VLLM_RELOAD_MODE": mode}),
                    patch(f"{btl}.initialize_model", side_effect=init_model),
                    patch.object(
                        BigTensorLoader, "load_weights", side_effect=lambda m, _: m.load_weights(list(ckpt_a.items()))
                    ),
                ):
                    self.assertEqual(direct_reload_enabled(), is_direct)
                    fallback = self.loader.load_model(vc, mc)
                    deadline = time.monotonic() + 10
                    while not os.path.exists(mp) and time.monotonic() < deadline:
                        time.sleep(0.05)
                    with open(mp) as f:
                        self.assertEqual(json.load(f)["schema_version"], 4)
                    restored = self.loader.load_model(vc, mc)
                    self.assertEqual(processed, [fallback.layer])
                    assert_state(fallback, ckpt_a)
                    assert_state(restored, ckpt_a)
                    self.assertEqual(hasattr(fallback, "_ckpt_param_names"), is_direct)
                    self.assertEqual(hasattr(fallback.layer.weight_scale_inv, "_ckpt"), is_direct)
                    refit_twice(fallback, mc, is_direct)
                    # Fast restore skips PWAL and omits direct-reload checkpoint layouts.
                    if not is_direct:
                        refit_twice(restored, mc, False)


if __name__ == "__main__":
    unittest.main()
