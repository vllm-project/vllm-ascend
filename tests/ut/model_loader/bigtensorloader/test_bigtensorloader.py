# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU coverage for BigTensorLoader snapshot integrity and replay primitives."""

import hashlib
import json
import mmap
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from vllm_ascend.model_loader.bigtensorloader.bigtensorloader import (
    ACL_FORMAT_FRACTAL_NZ,
    BigTensorLoader,
)
from vllm_ascend.model_loader.bigtensorloader.config import BigTensorConfig

MODULE = "vllm_ascend.model_loader.bigtensorloader.bigtensorloader"


def _make_loader(**config_kwargs) -> BigTensorLoader:
    """Bypass LoadConfig/DefaultModelLoader init; the units below only read ``_config``."""
    loader = object.__new__(BigTensorLoader)
    loader._config = BigTensorConfig(**config_kwargs)
    return loader


class TestFingerprint(unittest.TestCase):
    def test_fields_reflect_model_and_parallel_layout(self):
        pc = SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            enable_expert_parallel=True,
        )
        vllm_config = SimpleNamespace(parallel_config=pc, additional_config={"weight_nz_mode": 0})
        model_config = SimpleNamespace(model="deepseek-ai/model", dtype=torch.bfloat16, quantization=None)
        with patch("torch.distributed.get_world_size", return_value=8):
            fp = BigTensorLoader._fingerprint(vllm_config, model_config)
        self.assertEqual(fp["model"], "deepseek-ai/model")
        self.assertEqual(fp["dtype"], "bfloat16")
        self.assertIsNone(fp["quantization"])
        self.assertEqual((fp["tp"], fp["pp"], fp["dp"]), (2, 1, 4))
        self.assertTrue(fp["ep"])
        self.assertEqual(fp["world_size"], 8)
        self.assertEqual(fp["weight_nz_mode"], 0)

    def test_absent_additional_config_uses_defaults(self):
        pc = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=False)
        vllm_config = SimpleNamespace(parallel_config=pc)
        model_config = SimpleNamespace(model="m", dtype=torch.float32, quantization=None)
        with patch("torch.distributed.get_world_size", return_value=1):
            fp = BigTensorLoader._fingerprint(vllm_config, model_config)
        self.assertEqual(fp["weight_nz_mode"], 1)
        self.assertEqual(fp["dp"], 1)


class TestResolveParam(unittest.TestCase):
    def setUp(self):
        self.loader = _make_loader()
        self.target = torch.device("cpu")

    def test_existing_param_returned_as_is(self):
        p = nn.Parameter(torch.ones(2, 2))
        out = self.loader._resolve_param("lin.weight", {"lin.weight": p}, {}, self.target, "F32")
        self.assertIs(out, p)

    def test_name_without_module_prefix_rejected(self):
        # "lin." leaves an empty local weight name -> stale/corrupt snapshot
        with self.assertRaisesRegex(RuntimeError, "has no module prefix"):
            self.loader._resolve_param("lin.", {}, {}, self.target, "F32")

    def test_unknown_module_returns_none_for_coverage_report(self):
        self.assertIsNone(self.loader._resolve_param("lin.weight", {}, {}, self.target, "F32"))

    def test_existing_module_attr_returned(self):
        layer = nn.Module()
        layer.weight = nn.Parameter(torch.zeros(3))
        out = self.loader._resolve_param("lin.weight", {}, {"lin": layer}, self.target, "F32")
        self.assertIs(out, layer.weight)

    def test_missing_attr_registers_detached_placeholder(self):
        layer = nn.Module()
        out = self.loader._resolve_param("lin.weight", {}, {"lin": layer}, self.target, "BF16")
        self.assertIsInstance(out, nn.Parameter)
        self.assertEqual(out.numel(), 0)
        self.assertFalse(out.requires_grad)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertIs(layer.weight, out)

    def test_unknown_dtype_str_falls_back_to_float32(self):
        layer = nn.Module()
        out = self.loader._resolve_param("lin.weight", {}, {"lin": layer}, self.target, "NOT_A_DTYPE")
        self.assertEqual(out.dtype, torch.float32)


class TestSnapshotPaths(unittest.TestCase):
    def test_unset_checkpoint_path_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "checkpoint_path is not"):
            _make_loader()._snapshot_paths()

    def test_checkpoint_path_must_be_a_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            file_path = os.path.join(tmp, "not_a_dir")
            with open(file_path, "wb"):
                pass
            loader = _make_loader(checkpoint_path=file_path)
            with self.assertRaisesRegex(RuntimeError, "not a directory"):
                loader._snapshot_paths()

    def test_paths_use_rank_and_strip_trailing_slash(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader = _make_loader(checkpoint_path=tmp + "/")
            with patch("torch.distributed.get_rank", return_value=3):
                manifest, blob = loader._snapshot_paths()
            self.assertEqual(manifest, os.path.join(tmp, "3.json"))
            self.assertEqual(blob, os.path.join(tmp, "3.snapshot"))

    def test_has_snapshot_requires_manifest_and_blob(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(_make_loader()._has_snapshot())
            loader = _make_loader(checkpoint_path=tmp)
            with patch("torch.distributed.get_rank", return_value=0):
                manifest, blob = loader._snapshot_paths()
                with open(manifest, "wb"):
                    pass
                self.assertFalse(loader._has_snapshot())
                with open(blob, "wb"):
                    pass
                self.assertTrue(loader._has_snapshot())


class TestAppendTensor(unittest.TestCase):
    def setUp(self):
        self.loader = _make_loader()

    def test_cpu_tensor_round_trip_and_entry(self):
        t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        parts: list = []
        entry, offset = self.loader._append_tensor(t, parts, 0)
        self.assertEqual(entry["dtype"], "float32")
        self.assertEqual(entry["shape"], [2, 3])
        self.assertEqual(entry["format"], 0)
        self.assertEqual(entry["offset"], 0)
        self.assertEqual(entry["nbytes"], 24)
        self.assertEqual(entry["sha256"], hashlib.sha256(b"".join(parts)).hexdigest())
        restored = torch.frombuffer(bytearray(b"".join(parts)), dtype=torch.float32).reshape(2, 3)
        self.assertTrue(torch.equal(restored, t))
        self.assertEqual(offset, 24)

    def test_start_offset_is_padded_to_16_bytes(self):
        t = torch.tensor([1.0, 2.0], dtype=torch.float32)  # 8 bytes
        parts: list = []
        entry, offset = self.loader._append_tensor(t, parts, 5)
        self.assertEqual(entry["offset"], 16)
        self.assertEqual(parts[0], b"\x00" * 11)
        self.assertEqual(len(parts[1]), 8)
        self.assertEqual(offset, 24)

    def test_large_tensor_skips_spot_hash(self):
        t = torch.empty(BigTensorLoader._SPOT_HASH_MAX_BYTES + 1, dtype=torch.uint8)
        entry, _ = self.loader._append_tensor(t, [], 0)
        self.assertNotIn("sha256", entry)
        self.assertEqual(entry["nbytes"], BigTensorLoader._SPOT_HASH_MAX_BYTES + 1)

    def test_small_tensor_boundary_is_spot_hashed(self):
        t = torch.empty(BigTensorLoader._SPOT_HASH_MAX_BYTES, dtype=torch.uint8)
        entry, _ = self.loader._append_tensor(t, [], 0)
        self.assertIn("sha256", entry)

    def test_bool_and_bf16_entries(self):
        entry_bool, _ = self.loader._append_tensor(torch.tensor([True, False, True], dtype=torch.bool), [], 0)
        self.assertEqual(entry_bool["dtype"], "bool")
        self.assertEqual(entry_bool["nbytes"], 3)

        t = torch.tensor([1.0, -2.5], dtype=torch.bfloat16)
        parts: list = []
        entry, _ = self.loader._append_tensor(t, parts, 0)
        self.assertEqual(entry["dtype"], "bfloat16")
        restored = torch.frombuffer(bytearray(b"".join(parts)), dtype=torch.bfloat16)
        self.assertTrue(torch.equal(restored, t))


class TestCaptureScalarState(unittest.TestCase):
    def test_scalars_captured_with_module_prefix(self):
        root = nn.Module()
        root.scale = 2
        root.label = "cfg"
        root.ratio = 0.5
        root.flag = True
        root.tensor = torch.zeros(2)  # not a scalar: skipped
        root.items = [1, 2]  # container: skipped
        root._hidden = 9  # underscore: skipped
        child = nn.Module()
        child.topk = 8
        root.child = child

        state = BigTensorLoader._capture_scalar_state(root)

        self.assertEqual(state["scale"], 2)
        self.assertEqual(state["label"], "cfg")
        self.assertEqual(state["ratio"], 0.5)
        self.assertIs(state["flag"], True)
        self.assertEqual(state["child.topk"], 8)
        for skipped in ("tensor", "items", "_hidden"):
            self.assertNotIn(skipped, state)


class TestCheckFingerprint(unittest.TestCase):
    def test_legacy_snapshot_without_fingerprint_skips_validation(self):
        BigTensorLoader._check_fingerprint(None, {"tp": 2}, "/ckpt/0.json")

    def test_absent_current_fingerprint_skips_validation(self):
        BigTensorLoader._check_fingerprint({"tp": 2}, None, "/ckpt/0.json")

    def test_matching_fingerprint_passes(self):
        fp = {"tp": 2, "model": "m"}
        BigTensorLoader._check_fingerprint(fp, dict(fp), "/ckpt/0.json")

    def test_value_mismatch_reports_offending_keys(self):
        with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
            BigTensorLoader._check_fingerprint({"tp": 2}, {"tp": 4}, "/ckpt/0.json")

    def test_key_set_difference_is_a_mismatch(self):
        with self.assertRaises(RuntimeError):
            BigTensorLoader._check_fingerprint({"tp": 2}, {"tp": 2, "dp": 1}, "/ckpt/0.json")


class TestPlanBulk(unittest.TestCase):
    def test_disabled_returns_zeros(self):
        self.assertEqual(_make_loader()._plan_bulk({"a": {"nbytes": 4}}, 100), (False, 0, 0, 0))

    def test_fixed_chunk_mb_skips_memory_probe(self):
        loader = _make_loader(bulk_h2d=True, bulk_chunk_mb=8)
        tensors = {
            "a": {"nbytes": 10, "device": "npu", "format": 0},
            "b": {"nbytes": 20, "device": "cpu", "format": 0},
            "c": {"nbytes": 30, "device": "npu", "format": ACL_FORMAT_FRACTAL_NZ},
        }
        with patch.object(torch.npu, "mem_get_info") as probe:
            bulk, chunk, dev_bytes, nz_bytes = loader._plan_bulk(tensors, 1000)
        probe.assert_not_called()
        self.assertTrue(bulk)
        self.assertEqual(chunk, 8 * 1024 * 1024)
        self.assertEqual(dev_bytes, 40)  # device != "cpu" entries only
        self.assertEqual(nz_bytes, 30)

    def test_dynamic_budget_caps_chunk_at_blob_len(self):
        loader = _make_loader(bulk_h2d=True)  # bulk_chunk_mb None -> dynamic
        tensors = {"a": {"nbytes": 2**30, "device": "npu", "format": 0}}
        free = 100 * 1024**3
        with patch.object(torch.npu, "mem_get_info", return_value=(free, 2 * free)):
            bulk, chunk, dev_bytes, nz_bytes = loader._plan_bulk(tensors, 5 * 1024**3)
        margin = max(4 * 1024**3, free // 10)
        self.assertTrue(bulk)
        self.assertEqual(chunk, min(free - margin, 5 * 1024**3))
        self.assertEqual(dev_bytes, 2**30)
        self.assertEqual(nz_bytes, 0)

    def test_dynamic_budget_below_floor_falls_back(self):
        loader = _make_loader(bulk_h2d=True)
        tensors = {"a": {"nbytes": 10, "device": "npu", "format": ACL_FORMAT_FRACTAL_NZ}}
        free = 2 * 1024**3
        with patch.object(torch.npu, "mem_get_info", return_value=(free, free)):
            bulk, chunk, dev_bytes, nz_bytes = loader._plan_bulk(tensors, 100)
        # margin >= 4GiB alone consumes the whole 2GiB budget
        self.assertFalse(bulk)
        self.assertEqual((chunk, dev_bytes, nz_bytes), (0, 10, 10))


class TestResolveTarget(unittest.TestCase):
    def setUp(self):
        self.loader = _make_loader()
        self.device = torch.device("cpu")

    def test_manifest_dtype_resolves_to_param(self):
        p = nn.Parameter(torch.ones(2))
        out = self.loader._resolve_target("lin.weight", {"dtype": "float32"}, {"lin.weight": p}, {}, self.device)
        self.assertIs(out, p)

    def test_unknown_dtype_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "not in _DTYPE_MAP"):
            self.loader._resolve_target("lin.weight", {"dtype": "NOPE"}, {}, {}, self.device)

    def test_stale_entry_returns_none(self):
        self.assertIsNone(self.loader._resolve_target("lin.weight", {"dtype": "float32"}, {}, {}, self.device))


class TestCheckCoverage(unittest.TestCase):
    def _model(self):
        model = nn.Module()
        model.lin = nn.Linear(2, 2)
        return model

    def test_full_coverage_passes(self):
        model = self._model()
        tensors = {n: {"kind": "param"} for n in model.state_dict()}
        BigTensorLoader._check_coverage(model, tensors, set(), dict(model.named_modules()), set())

    def test_missing_param_without_exemption_raises(self):
        model = self._model()
        tensors = {"lin.weight": {"kind": "param"}}  # lin.bias missing
        with self.assertRaisesRegex(RuntimeError, "not in snapshot"):
            BigTensorLoader._check_coverage(model, tensors, set(), dict(model.named_modules()), set())

    def test_null_attr_replayed_on_module(self):
        model = self._model()
        tensors = {"lin.weight": {"kind": "param"}}
        fake_lin = SimpleNamespace(bias=nn.Parameter(torch.zeros(2)))
        BigTensorLoader._check_coverage(model, tensors, {"lin.bias"}, {"lin": fake_lin}, set())
        self.assertIsNone(fake_lin.bias)

    def test_removed_param_deleted_from_module(self):
        model = self._model()
        tensors = {"lin.bias": {"kind": "param"}}  # lin.weight missing
        fake_lin = SimpleNamespace(weight=nn.Parameter(torch.zeros(2, 2), requires_grad=False), bias=None)
        BigTensorLoader._check_coverage(model, tensors, set(), {"lin": fake_lin}, {"lin.weight"})
        self.assertFalse(hasattr(fake_lin, "weight"))

    def test_exempt_missing_param_with_absent_module_is_skipped(self):
        model = self._model()
        tensors = {"lin.weight": {"kind": "param"}}
        BigTensorLoader._check_coverage(model, tensors, {"lin.bias"}, {}, set())

    def test_stale_snapshot_param_raises(self):
        model = self._model()
        tensors = {n: {"kind": "param"} for n in model.state_dict()}
        tensors["old.weight"] = {"kind": "param"}
        with self.assertRaisesRegex(RuntimeError, "not found in"):
            BigTensorLoader._check_coverage(model, tensors, set(), dict(model.named_modules()), set())

    def test_non_param_entries_are_not_stale(self):
        model = self._model()
        tensors = {n: {"kind": "param"} for n in model.state_dict()}
        tensors["caches[0]"] = {"kind": "attr", "module": "m", "attr": "caches"}
        BigTensorLoader._check_coverage(model, tensors, set(), dict(model.named_modules()), set())


class TestContainerDefKey(unittest.TestCase):
    def test_key_mirrors_walker_format(self):
        key = BigTensorLoader._container_def_key("model.layers.0", "caches", ({"i": 0},))
        self.assertEqual(key, "model.layers.0|" + json.dumps(({"a": "caches"}, {"i": 0})))

    def test_attr_and_chain_changes_produce_different_keys(self):
        base = BigTensorLoader._container_def_key("m", "a", ())
        self.assertNotEqual(base, BigTensorLoader._container_def_key("m", "b", ()))
        self.assertNotEqual(base, BigTensorLoader._container_def_key("m", "a", ({"i": 0},)))


class TestStepInto(unittest.TestCase):
    def setUp(self):
        self.loader = _make_loader()

    def test_attribute_step_returns_child(self):
        carrier = SimpleNamespace(w=torch.zeros(2))
        out = self.loader._step_into("n", "m", "attr", carrier, {"a": "w"}, {}, (), {}, [])
        self.assertIs(out, carrier.w)

    def test_missing_attribute_step_raises(self):
        with self.assertRaisesRegex(RuntimeError, "is missing on the model"):
            self.loader._step_into("n", "m", "attr", SimpleNamespace(), {"a": "w"}, {}, (), {}, [])

    def test_dict_key_step_creates_list_child_by_default(self):
        parent: dict = {}
        created: list = []
        out = self.loader._step_into("n", "m", "attr", parent, {"k": "x"}, {}, (), {}, created)
        self.assertEqual(out, [None])
        self.assertIs(parent["x"], out)
        self.assertEqual(created, [(parent, ("k", "x"), False, out)])

    def test_dict_key_step_follows_next_step_kind(self):
        parent: dict = {}
        out = self.loader._step_into("n", "m", "attr", parent, {"k": "x"}, {"k": "y"}, (), {}, [])
        self.assertIsInstance(out, dict)
        self.assertEqual(len(out), 0)

    def test_dict_key_step_on_list_parent_raises(self):
        with self.assertRaisesRegex(RuntimeError, "manifest expects dict"):
            self.loader._step_into("n", "m", "attr", [], {"k": "x"}, {}, (), {}, [])

    def test_tuple_def_respects_recorded_type_and_len(self):
        parent: dict = {}
        defs = {BigTensorLoader._container_def_key("m", "attr", ({"k": "x"},)): {"type": "tuple", "len": 3}}
        created: list = []
        out = self.loader._step_into("n", "m", "attr", parent, {"k": "x"}, {}, (), defs, created)
        self.assertEqual(out, [None, None, None])
        self.assertTrue(created[0][2])  # recorded as tuple -> sealed later

    def test_dict_def_type_creates_dict_child(self):
        parent: dict = {}
        defs = {BigTensorLoader._container_def_key("m", "attr", ({"k": "x"},)): {"type": "dict"}}
        out = self.loader._step_into("n", "m", "attr", parent, {"k": "x"}, {}, (), defs, [])
        self.assertIsInstance(out, dict)

    def test_existing_key_returned_without_creation(self):
        existing = [1]
        parent = {"x": existing}
        created: list = []
        out = self.loader._step_into("n", "m", "attr", parent, {"k": "x"}, {}, (), {}, created)
        self.assertIs(out, existing)
        self.assertEqual(created, [])

    def test_list_index_step_extends_and_creates(self):
        parent: list = []
        created: list = []
        out = self.loader._step_into("n", "m", "attr", parent, {"i": 2}, {}, (), {}, created)
        self.assertEqual(len(parent), 3)
        self.assertIs(parent[2], out)
        self.assertEqual(created, [(parent, ("i", 2), False, out)])

    def test_index_step_on_dict_parent_uses_key(self):
        parent: dict = {}
        out = self.loader._step_into("n", "m", "attr", parent, {"i": 1}, {}, (), {}, [])
        self.assertIs(parent[1], out)

    def test_index_step_on_other_type_raises(self):
        with self.assertRaisesRegex(RuntimeError, "manifest expects list"):
            self.loader._step_into("n", "m", "attr", "abc", {"i": 0}, {}, (), {}, [])

    def test_existing_list_slot_returned(self):
        slot = [9]
        parent = [None, slot]
        out = self.loader._step_into("n", "m", "attr", parent, {"i": 1}, {}, (), {}, [])
        self.assertIs(out, slot)


class TestInstallAttrTensor(unittest.TestCase):
    def setUp(self):
        self.loader = _make_loader()

    @staticmethod
    def _entry(module="m", attr="caches", path=None):
        return {"module": module, "attr": attr, "path": path if path is not None else []}

    def test_unknown_module_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not found"):
            self.loader._install_attr_tensor("n", self._entry(module="gone"), torch.zeros(2), {}, {}, [])

    def test_plain_attr_installed(self):
        module = SimpleNamespace()
        t = torch.zeros(2, 2)
        self.loader._install_attr_tensor("n", self._entry(attr="w"), t, {"m": module}, {}, [])
        self.assertIs(module.w, t)

    def test_plain_attr_shape_drift_raises(self):
        module = SimpleNamespace(w=torch.zeros(3))
        with self.assertRaisesRegex(RuntimeError, "shape/dtype mismatch"):
            self.loader._install_attr_tensor("n", self._entry(attr="w"), torch.zeros(2, 2), {"m": module}, {}, [])

    def test_plain_attr_dtype_drift_raises(self):
        module = SimpleNamespace(w=torch.zeros(2, dtype=torch.float32))
        with self.assertRaisesRegex(RuntimeError, "shape/dtype mismatch"):
            t = torch.zeros(2, dtype=torch.int32)
            self.loader._install_attr_tensor("n", self._entry(attr="w"), t, {"m": module}, {}, [])

    def test_missing_root_container_recreated_as_list(self):
        module = SimpleNamespace()
        t = torch.zeros(2)
        created: list = []
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 0}]), t, {"m": module}, {}, created)
        self.assertIs(module.caches[0], t)
        self.assertEqual(created[0][:3], (module, ("a", "caches"), False))

    def test_missing_root_container_recreated_as_dict(self):
        module = SimpleNamespace()
        t = torch.zeros(2)
        self.loader._install_attr_tensor("n", self._entry(path=[{"k": "x"}]), t, {"m": module}, {}, [])
        self.assertEqual(module.caches, {"x": t})

    def test_missing_carrier_with_attribute_step_raises(self):
        module = SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "carrier attr"):
            self.loader._install_attr_tensor("n", self._entry(path=[{"a": "w"}]), torch.zeros(2), {"m": module}, {}, [])

    def test_root_container_def_honors_tuple_len(self):
        module = SimpleNamespace()
        defs = {BigTensorLoader._container_def_key("m", "caches", ()): {"type": "tuple", "len": 2}}
        t = torch.zeros(2)
        created: list = []
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 1}]), t, {"m": module}, defs, created)
        self.assertEqual(len(module.caches), 2)
        self.assertIs(module.caches[1], t)
        self.assertTrue(created[0][2])

    def test_nested_path_walks_existing_carrier(self):
        carrier = SimpleNamespace()
        module = SimpleNamespace(caches=[carrier])
        t = torch.zeros(2)
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 0}, {"a": "w"}]), t, {"m": module}, {}, [])
        self.assertIs(carrier.w, t)

    def test_nested_path_creates_dict_child_from_next_step(self):
        module = SimpleNamespace()
        t = torch.zeros(2)
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 0}, {"k": "x"}]), t, {"m": module}, {}, [])
        self.assertEqual(module.caches[0], {"x": t})

    def test_tuple_root_single_step_rebuilds_and_rebinds(self):
        module = SimpleNamespace(caches=(None, None))
        t = torch.zeros(2)
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 1}]), t, {"m": module}, {}, [])
        self.assertEqual(module.caches, (None, t))

    def test_nested_tuple_rejected(self):
        module = SimpleNamespace(caches=[(None, None)])
        with self.assertRaisesRegex(RuntimeError, "nested immutable tuple"):
            path = [{"i": 0}, {"i": 1}]
            self.loader._install_attr_tensor("n", self._entry(path=path), torch.zeros(2), {"m": module}, {}, [])

    def test_terminal_key_on_existing_list_root_raises(self):
        module = SimpleNamespace(caches=[])
        with self.assertRaisesRegex(RuntimeError, "manifest expects dict"):
            self.loader._install_attr_tensor("n", self._entry(path=[{"k": "x"}]), torch.zeros(2), {"m": module}, {}, [])

    def test_terminal_index_on_scalar_raises(self):
        module = SimpleNamespace(caches=5)
        with self.assertRaisesRegex(RuntimeError, "manifest expects list"):
            self.loader._install_attr_tensor("n", self._entry(path=[{"i": 0}]), torch.zeros(2), {"m": module}, {}, [])

    def test_terminal_key_on_dict_parent(self):
        module = SimpleNamespace(caches={"x": torch.ones(3)})
        with self.assertRaisesRegex(RuntimeError, "shape/dtype mismatch"):
            self.loader._install_attr_tensor("n", self._entry(path=[{"k": "x"}]), torch.zeros(2), {"m": module}, {}, [])

    def test_terminal_index_on_dict_parent_uses_int_key(self):
        module = SimpleNamespace(caches={3: None})
        t = torch.zeros(2)
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 3}]), t, {"m": module}, {}, [])
        self.assertIs(module.caches[3], t)

    def test_terminal_index_on_list_extends(self):
        module = SimpleNamespace(caches=[])
        t = torch.zeros(2)
        self.loader._install_attr_tensor("n", self._entry(path=[{"i": 1}]), t, {"m": module}, {}, [])
        self.assertEqual(len(module.caches), 2)
        self.assertIsNone(module.caches[0])
        self.assertIs(module.caches[1], t)


class TestSealCreatedContainers(unittest.TestCase):
    def test_tuple_entries_sealed_children_first(self):
        leaf = torch.zeros(1)
        inner = [leaf]
        outer = [inner]
        root = SimpleNamespace(caches=outer)
        created = [
            (root, ("a", "caches"), False, outer),  # root stays a list
            (outer, ("i", 0), True, inner),  # nested container sealed to tuple
        ]
        BigTensorLoader._seal_created_containers(created)
        self.assertIsInstance(root.caches, list)
        self.assertIsInstance(root.caches[0], tuple)
        self.assertIs(root.caches[0][0], leaf)

    def test_root_attr_tuple_sealed_via_setattr(self):
        root = SimpleNamespace(caches=[torch.zeros(1)])
        BigTensorLoader._seal_created_containers([(root, ("a", "caches"), True, root.caches)])
        self.assertIsInstance(root.caches, tuple)

    def test_non_tuple_entries_untouched(self):
        lst = [1]
        root = SimpleNamespace(caches=lst)
        BigTensorLoader._seal_created_containers([(root, ("a", "caches"), False, lst)])
        self.assertIs(root.caches, lst)


class TestDeleteSnapshot(unittest.TestCase):
    def test_unset_checkpoint_path_is_silent(self):
        _make_loader()._delete_snapshot()

    def test_removes_manifest_blob_and_tmp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            loader = _make_loader(checkpoint_path=tmp)
            with patch("torch.distributed.get_rank", return_value=0):
                manifest, blob = loader._snapshot_paths()
            paths = [manifest, blob, manifest + ".tmp", blob + ".tmp"]
            for p in paths:
                with open(p, "wb"):
                    pass
            loader._delete_snapshot()
            for p in paths:
                self.assertFalse(os.path.exists(p))

    def test_missing_files_are_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_loader(checkpoint_path=tmp)._delete_snapshot()


class TestVerifyBlob(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.blob_path = os.path.join(self.tmp.name, "0.snapshot")

    def _mmap(self, data: bytes):
        with open(self.blob_path, "wb") as f:
            f.write(data)
        fh = open(self.blob_path, "rb")
        self.addCleanup(fh.close)
        return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    def test_none_mode_skips_all_checks(self):
        loader = _make_loader(verify="none")
        mm = self._mmap(b"\x00" * 8)
        self.addCleanup(mm.close)
        self.assertEqual(loader._verify_blob(mm, {"tensors": {"x": {"nbytes": 999, "offset": 0}}}, self.blob_path), 0.0)

    def test_size_mode_accepts_consistent_blob(self):
        data = b"A" * 16 + b"B" * 16
        loader = _make_loader(verify="size")
        mm = self._mmap(data)
        self.addCleanup(mm.close)
        manifest = {
            "tensors": {
                "x": {"nbytes": 16, "offset": 0, "sha256": hashlib.sha256(b"A" * 16).hexdigest()},
                "y": {"nbytes": 16, "offset": 16},
                "z": {"nbytes": 0, "offset": 16},
            }
        }
        elapsed = loader._verify_blob(mm, manifest, self.blob_path)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_truncated_entry_rejected(self):
        loader = _make_loader(verify="size")
        mm = self._mmap(b"A" * 16)
        self.addCleanup(mm.close)
        manifest = {"tensors": {"x": {"nbytes": 32, "offset": 0}}}
        with self.assertRaisesRegex(RuntimeError, "truncated or corrupt"):
            loader._verify_blob(mm, manifest, self.blob_path)

    def test_negative_offset_rejected(self):
        loader = _make_loader(verify="size")
        mm = self._mmap(b"A" * 16)
        self.addCleanup(mm.close)
        manifest = {"tensors": {"x": {"nbytes": 4, "offset": -1}}}
        with self.assertRaises(RuntimeError):
            loader._verify_blob(mm, manifest, self.blob_path)

    def test_spot_hash_mismatch_rejected(self):
        loader = _make_loader(verify="size")
        mm = self._mmap(b"A" * 16)
        self.addCleanup(mm.close)
        manifest = {"tensors": {"x": {"nbytes": 16, "offset": 0, "sha256": "0" * 64}}}
        with self.assertRaisesRegex(RuntimeError, "spot hash mismatch"):
            loader._verify_blob(mm, manifest, self.blob_path)

    def test_sha256_mode_accepts_matching_digest(self):
        data = b"A" * 16 + b"B" * 16
        loader = _make_loader(verify="sha256")
        mm = self._mmap(data)
        self.addCleanup(mm.close)
        manifest = {"sha256": hashlib.sha256(data).hexdigest(), "tensors": {"x": {"nbytes": 16, "offset": 0}}}
        loader._verify_blob(mm, manifest, self.blob_path)

    def test_sha256_mode_rejects_mismatch(self):
        loader = _make_loader(verify="sha256")
        mm = self._mmap(b"A" * 16)
        self.addCleanup(mm.close)
        manifest = {"sha256": "0" * 64, "tensors": {}}
        with self.assertRaisesRegex(RuntimeError, "blob sha256 mismatch"):
            loader._verify_blob(mm, manifest, self.blob_path)

    def test_sha256_mode_without_manifest_digest_warns_and_passes(self):
        loader = _make_loader(verify="sha256")
        mm = self._mmap(b"A" * 16)
        self.addCleanup(mm.close)
        loader._verify_blob(mm, {"tensors": {}}, self.blob_path)


class TestForwardContextBaseline(unittest.TestCase):
    @staticmethod
    def _config(ctx=None, moe=None):
        return SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context=ctx, static_all_moe_layers=moe)
        )

    def test_same_compilation_config_deduplicated(self):
        ctx = {"layer.0": object()}
        cfg = self._config(ctx, ["moe.0"])
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=cfg):
            triples = list(BigTensorLoader._iter_static_contexts(cfg))
        self.assertEqual(len(triples), 1)
        self.assertIs(triples[0][1], ctx)
        self.assertEqual(triples[0][2], ["moe.0"])

    def test_configs_without_dict_context_skipped(self):
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=None):
            self.assertEqual(list(BigTensorLoader._iter_static_contexts(self._config(None))), [])
            self.assertEqual(list(BigTensorLoader._iter_static_contexts(self._config("not-a-dict"))), [])
            self.assertEqual(list(BigTensorLoader._iter_static_contexts(SimpleNamespace())), [])

    def test_distinct_configs_each_yielded(self):
        cfg_a = self._config({"a": object()}, ["m"])
        cfg_b = self._config({"b": object()}, ["n"])
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=cfg_b):
            triples = list(BigTensorLoader._iter_static_contexts(cfg_a))
        self.assertEqual(len(triples), 2)

    def test_snapshot_baseline_copies_moe_list(self):
        ctx = {"a": object()}
        moe = ["m1"]
        cfg = self._config(ctx, moe)
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=None):
            baseline = BigTensorLoader._snapshot_forward_context(cfg)
        self.assertEqual(baseline["ctx_keys"], {id(ctx): {"a"}})
        self.assertEqual(baseline["moe_layers"][id(moe)][1], ["m1"])
        moe.append("m2")
        self.assertEqual(baseline["moe_layers"][id(moe)][1], ["m1"])

    def test_reset_removes_new_and_owned_keys_only(self):
        mod_a = object()
        ctx = {"a": mod_a, "b": object(), "c": object()}
        failed = nn.Module()
        failed.sub = nn.Linear(1, 1)
        ctx["c"] = failed.sub
        moe = ["keep", "drop"]
        cfg = self._config(ctx, moe)
        baseline = {"ctx_keys": {id(ctx): {"a"}}, "moe_layers": {id(moe): (moe, ["keep"])}}
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=None):
            BigTensorLoader._reset_forward_context(cfg, failed, baseline)
        self.assertEqual(list(ctx.keys()), ["a"])
        self.assertEqual(moe, ["keep"])

    def test_reset_without_failed_model_keeps_baseline_keys(self):
        ctx = {"a": object(), "new": object()}
        cfg = self._config(ctx, None)
        baseline = {"ctx_keys": {id(ctx): {"a"}}, "moe_layers": {}}
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=None):
            BigTensorLoader._reset_forward_context(cfg, None, baseline)
        self.assertEqual(list(ctx.keys()), ["a"])

    def test_reset_snapshots_baseline_when_absent(self):
        ctx = {"a": object(), "b": object()}
        cfg = self._config(ctx, None)
        with patch(MODULE + ".get_current_vllm_config_or_none", return_value=None):
            BigTensorLoader._reset_forward_context(cfg, None, None)
        self.assertEqual(set(ctx.keys()), {"a", "b"})


if __name__ == "__main__":
    unittest.main()