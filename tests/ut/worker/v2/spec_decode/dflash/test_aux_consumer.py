# SPDX-License-Identifier: Apache-2.0
"""CPU checks of real consumer entry/control flow and native object decoding."""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = next(path for path in Path(__file__).resolve().parents if (path / "vllm_ascend").is_dir())


def load_file(name, relative):
    # Reloading the canonical module would invalidate the protocol's isinstance contract.
    existing = sys.modules.get(name)
    if getattr(existing, "__file__", None) == str(ROOT / relative):
        return existing
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUX = load_file("vllm_ascend.models.qwen4_exp.dflash_aux", "vllm_ascend/models/qwen4_exp/dflash_aux.py")
CONSUMER = load_file("qwen4_dflash_aux_consumer", "vllm_ascend/worker/v2/spec_decode/dflash/aux_consumer.py")


class Store:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)


class ConsumerTest(unittest.TestCase):
    def fixture(self, source="hc_mix"):
        from vllm.distributed.aux_output_connector.object_store import _serialize_object

        schema = AUX.DFlashAuxSchema(source, (20, 24), 2, 4)
        transfer = SimpleNamespace(source_request_id="P-remote", generation=7, endpoint=8, schema=schema)
        config = SimpleNamespace(schema=lambda: schema, timeout_s=0.01)
        store, events, projected = Store(), [], []
        span = AUX.DFlashAuxSpan("P-remote", 7, 8, 4, 8, schema)
        tensors = {index: torch.full((4, 2), index, dtype=torch.bfloat16) for index in schema.layer_ids}
        fields, metadata = AUX.snapshot_aux_object(span, tensors)
        store.data["object"] = _serialize_object({name: rows.numpy() for name, rows in fields.items()}, metadata)
        descriptors = [("object", span)]

        class Event:
            def record(self):
                events.append("record")
                self.assert_projected()

            def assert_projected(self):
                if not projected:
                    raise AssertionError("event recorded before projection")

            def synchronize(self):
                events.append("complete")

        consumer = CONSUMER.DFlashAuxConsumer(
            config,
            store,
            parse_transfer=lambda data, role: data.transfer,
            read_manifest=lambda *args, **kwargs: descriptors,
            event_factory=Event,
        )
        data = SimpleNamespace(req_id="D-local", prompt_token_ids=list(range(9)), transfer=transfer)
        group = SimpleNamespace(kernel_block_stride=2, kernel_block_size=4)
        speculator = SimpleNamespace(
            device="cpu",
            block_tables=SimpleNamespace(
                cp_size=1,
                block_sizes=[4, 4],
                input_block_tables=[torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8, 9], [10, 11, 12]])],
            ),
            draft_kv_cache_group_ids=[0, 1],
            attn_groups=[[group], [group]],
            _layer_group_idx=[1, 0, 1],
            model=SimpleNamespace(
                combine_hidden_states=lambda rows: rows + 1,
                precompute_and_store_context_kv=lambda *args: projected.append(args),
            ),
        )
        batch = SimpleNamespace(
            req_ids=["D-local"], num_reqs=1, idx_mapping_np=np.array([3]), num_computed_tokens_np=np.array([8])
        )
        return SimpleNamespace(**locals())

    def test_suspended_warmup_preserves_pending_and_nested_scope_restores(self):
        f = self.fixture()
        f.consumer.add_request(3, f.data)
        pending = f.consumer.pending[3]
        missing = SimpleNamespace(transfer=None)
        with f.consumer.suspend_import():
            with f.consumer.suspend_import():
                f.consumer.add_request(3, missing)
                f.consumer.import_batch(None, None)
            self.assertTrue(f.consumer._import_suspended)
            self.assertIs(f.consumer.pending[3], pending)
        self.assertFalse(f.consumer._import_suspended)
        with self.assertRaisesRegex(ValueError, "complete auxiliary transfer descriptor"):
            f.consumer.add_request(3, missing)
        self.assertNotIn(3, f.consumer.pending)

    def test_read_project_event_and_per_layer_physical_slots(self):
        for source in ("hc_mean", "hc_mix"):
            with self.subTest(source=source):
                f = self.fixture(source)
                f.consumer.add_request(3, f.data)
                self.assertFalse(f.projected)
                self.assertFalse(f.consumer.pending[3].ready)
                f.consumer.import_batch(f.speculator, f.batch)
                self.assertEqual(f.events, ["record", "complete"])
                self.assertTrue(f.consumer.pending[3].ready)
                rows, positions, slots = f.projected[0]
                self.assertEqual(rows[0].tolist(), [21, 21, 25, 25])
                self.assertEqual(positions.tolist(), [4, 5, 6, 7])
                self.assertEqual(
                    [mapping.tolist() for mapping in slots], [[64, 65, 66, 67], [16, 17, 18, 19], [64, 65, 66, 67]]
                )
                f.consumer.import_batch(f.speculator, f.batch)
                self.assertEqual(len(f.projected), 1, "ready context must not be overwritten by the original tail")

    def test_reject_missing_wrong_incarnation_and_incomplete_payload(self):
        for kind in ("missing", "schema", "endpoint", "generation", "object", "coverage", "bf16", "event"):
            with self.subTest(kind=kind):
                f = self.fixture()
                if kind == "missing":
                    f.data.transfer = None
                elif kind == "schema":
                    f.transfer.schema = AUX.DFlashAuxSchema("hc_mean", (20, 24), 2, 4)
                elif kind == "endpoint":
                    f.transfer.endpoint = 7
                elif kind == "generation":
                    f.transfer.generation = 8
                elif kind == "object":
                    f.store.data.clear()
                elif kind == "coverage":
                    f.descriptors.clear()
                elif kind == "bf16":
                    from vllm.distributed.aux_output_connector.object_store import _serialize_object

                    f.metadata["qwen4_dflash_tap_20_dtype"] = "float16"
                    f.store.data["object"] = _serialize_object(
                        {name: rows.numpy() for name, rows in f.fields.items()}, f.metadata
                    )
                elif kind == "event":
                    f.consumer.event_factory = lambda: SimpleNamespace(
                        record=lambda: None,
                        synchronize=lambda: (_ for _ in ()).throw(RuntimeError("device event failed")),
                    )
                with self.assertRaises((ValueError, RuntimeError)):
                    f.consumer.add_request(3, f.data)
                    f.consumer.import_batch(f.speculator, f.batch)
                self.assertFalse(f.consumer.pending.get(3) and f.consumer.pending[3].ready)
                if kind not in ("missing", "schema", "endpoint"):
                    with self.assertRaises(ValueError):
                        f.consumer.import_batch(f.speculator, f.batch)

    def test_slot_reuse_reset_and_batch_identity(self):
        f = self.fixture()
        f.consumer.add_request(3, f.data)
        f.consumer.import_batch(f.speculator, f.batch)
        f.data.req_id = "D-reused"
        f.consumer.add_request(3, f.data)
        self.assertFalse(f.consumer.pending[3].ready)
        with self.assertRaises(ValueError):
            f.consumer.import_batch(f.speculator, f.batch)
        f.consumer.finish(iter(["D-reused"]))
        self.assertFalse(f.consumer.pending)
        f.consumer.add_request(3, f.data)
        f.consumer.reset()
        self.assertFalse(f.consumer.pending)

    def test_private_missing_alias_and_replay_boundary_rejected_before_projection(self):
        for kind in ("null", "alias", "capacity", "cp", "late", "cross_request"):
            with self.subTest(kind=kind):
                f = self.fixture()
                f.consumer.add_request(3, f.data)
                if kind == "null":
                    f.speculator.block_tables.input_block_tables[0][0, 1] = 0
                elif kind == "alias":
                    f.speculator.block_tables.block_sizes[0] = 2
                    f.speculator.block_tables.input_block_tables[0][0] = torch.tensor([1, 2, 2])
                    f.transfer.endpoint = 6
                    f.batch.num_computed_tokens_np[0] = 6
                elif kind == "capacity":
                    f.speculator.block_tables.input_block_tables[0] = torch.tensor([[1]])
                elif kind == "cp":
                    f.speculator.block_tables.cp_size = 2
                elif kind == "late":
                    f.batch.num_computed_tokens_np[0] = 9
                else:
                    f.consumer.add_request(
                        4, SimpleNamespace(req_id="D-other", prompt_token_ids=list(range(9)), transfer=f.transfer)
                    )
                    f.batch.req_ids.append("D-other")
                    f.batch.num_reqs = 2
                    f.batch.idx_mapping_np = np.array([3, 4])
                    f.batch.num_computed_tokens_np = np.array([8, 8])
                    for table in f.speculator.block_tables.input_block_tables:
                        table[1] = table[0]
                with self.assertRaises(ValueError):
                    f.consumer.import_batch(f.speculator, f.batch)
                self.assertFalse(f.projected)

    def test_actual_wire_manifest_shared_store_and_consumer_entry(self):
        import tempfile

        from vllm.distributed.aux_output_connector.object_store import AuxObjectWriter

        wire = load_file("qwen4_dflash_consumer_wire", "vllm_ascend/distributed/kv_transfer/dflash_aux_protocol.py")
        f = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            store = wire.SharedDirectoryAuxStore(directory)
            key = wire._manifest_key("test", "P-remote", 7, 8, f.schema)
            transfer = wire.DFlashAuxTransfer("P-remote", 7, 8, f.schema, key)
            f.data.sampling_params = SimpleNamespace(
                extra_args={"_ascend_dflash_aux_consumer": wire.encode_transfer(transfer)}
            )
            consumer = CONSUMER.DFlashAuxConsumer(
                f.config,
                store,
                parse_transfer=wire.transfer_from_worker_request,
                read_manifest=wire.read_transfer_manifest,
                event_factory=f.Event,
            )
            writer = AuxObjectWriter(store, timeout_s=3, dedup_existing=False)
            try:
                descriptors = AUX.queue_aux_objects(writer, transfer.key_prefix, [(f.span, f.tensors)])
                wire.queue_transfer_manifest(writer, transfer, descriptors)
                consumer.add_request(3, f.data)
                consumer.import_batch(f.speculator, f.batch)
                self.assertTrue(consumer.pending[3].ready)
                self.assertEqual(f.events, ["record", "complete"])
                self.assertEqual(f.projected[0][1].tolist(), [4, 5, 6, 7])
            finally:
                writer.close()

    def test_model_schema_matches_real_resolved_capture_semantics(self):
        f = self.fixture()
        draft = SimpleNamespace(aux_hidden_state="hc_mix", eagle_aux_hidden_state_layer_ids=[20, 24], sliding_window=4)
        model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"), enforce_eager=True, get_hidden_size=lambda: 2
        )
        spec = SimpleNamespace(method="dflash", enforce_eager=True, draft_model_config=SimpleNamespace(hf_config=draft))
        cfg = SimpleNamespace(model_config=model, speculative_config=spec)
        CONSUMER.validate_consumer_model(f.config, cfg)
        for name, bad in (
            ("aux_hidden_state", "hc_mean"),
            ("eagle_aux_hidden_state_layer_ids", [19, 23]),
            ("sliding_window", 5),
        ):
            old = getattr(draft, name)
            setattr(draft, name, bad)
            with self.assertRaises(ValueError):
                CONSUMER.validate_consumer_model(f.config, cfg)
            setattr(draft, name, old)
        model.enforce_eager = False
        with self.assertRaises(ValueError):
            CONSUMER.validate_consumer_model(f.config, cfg)

    def test_real_speculator_propose_and_lifecycle_entrypoints(self):
        class Base:
            def add_request(self, *args):
                pass

            def on_requests_finished(self, request_ids):
                self.finished = tuple(request_ids)

            def reset_state(self):
                pass

            def propose(self, *args, **kwargs):
                if self._dflash_aux_consumer is not None and not args[12] and not kwargs["is_profile"]:
                    if not self._dflash_aux_consumer.pending[3].ready:
                        raise AssertionError("draft started without completed import")
                return "draft"

        path = ROOT / "vllm_ascend/worker/v2/spec_decode/dflash/speculator.py"
        tree = ast.parse(path.read_text())
        cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendDFlashSpeculator"
        )
        methods = [
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"add_request", "on_requests_finished", "reset_state", "propose"}
        ]
        cls = ast.ClassDef(
            name="ActualSpeculator",
            bases=[ast.Name(id="Base", ctx=ast.Load())],
            keywords=[],
            body=methods,
            decorator_list=[],
        )
        namespace = {"Base": Base, "InputBatch": Any, "Any": Any, "torch": torch}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
        for enabled in (False, True):
            f = self.fixture()
            actual = namespace["ActualSpeculator"]()
            actual.__dict__.update(f.speculator.__dict__)
            actual._dflash_aux_consumer = f.consumer if enabled else None
            actual.pcp_manager = None
            actual.add_request(3, f.data)
            result = actual.propose(f.batch, {}, {}, torch.empty(1), None, None, None, None, None, None, None)
            self.assertEqual(result, "draft")
            if enabled:
                self.assertTrue(f.consumer.pending[3].ready)
                self.assertEqual(len(f.projected), 1)
            actual.on_requests_finished(iter(["D-local"]))
            self.assertEqual(actual.finished, ("D-local",))
            actual.reset_state()
            self.assertFalse(f.consumer.pending)


if __name__ == "__main__":
    unittest.main()
