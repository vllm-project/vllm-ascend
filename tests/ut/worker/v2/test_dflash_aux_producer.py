# SPDX-License-Identifier: Apache-2.0
"""CPU producer/actual native aux-store and manifest integration."""

import ast
import importlib.util
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]


def load_source(name, path):
    # Preserve canonical schema class identity when the suite loads consumer/protocol together.
    existing = sys.modules.get(name)
    if getattr(existing, "__file__", None) == str(path):
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


AUX = load_source("vllm_ascend.models.qwen4_exp.dflash_aux", ROOT / "vllm_ascend/models/qwen4_exp/dflash_aux.py")
WIRE = load_source(
    "vllm_ascend.distributed.kv_transfer.dflash_aux_protocol",
    ROOT / "vllm_ascend/distributed/kv_transfer/dflash_aux_protocol.py",
)
PRODUCER = load_source("qwen4_cpu_aux_producer", ROOT / "vllm_ascend/worker/v2/dflash_aux_producer.py")


class ProducerIntegrationTest(unittest.TestCase):
    def config(self, path):
        schema = AUX.DFlashAuxSchema("hc_mean", (20, 24, 28, 32, 36), 2, 4)
        return SimpleNamespace(enabled=True, schema=lambda: schema, shared_directory=path, namespace="cpu", timeout_s=3)

    def transfer(self, config, req_id, generation, endpoint):
        schema = config.schema()
        return WIRE.DFlashAuxTransfer(
            req_id,
            generation,
            endpoint,
            schema,
            WIRE._manifest_key(config.namespace, req_id, generation, endpoint, schema),
        )

    def data(self, transfer, computed=0, req_id=None):
        return SimpleNamespace(
            req_id=req_id or transfer.source_request_id,
            num_computed_tokens=computed,
            sampling_params=SimpleNamespace(extra_args={"_ascend_dflash_aux_producer": WIRE.encode_transfer(transfer)}),
        )

    def batch(self, req_ids, computed, scheduled):
        return SimpleNamespace(
            req_ids=req_ids,
            num_computed_tokens_np=np.asarray(computed),
            num_scheduled_tokens=np.asarray(scheduled),
            query_start_loc_np=np.asarray([0] + np.cumsum(scheduled).tolist()),
        )

    def complete_model(self, producer):
        producer.model._dflash_aux_completed = {
            index: torch.cat(
                [
                    torch.arange(span.start, span.end, dtype=torch.bfloat16)[:, None].repeat(1, 2) + index
                    for _, span, _ in producer.plan
                ]
            )
            for index in producer.schema.layer_ids
        }

    def test_two_chunk_prefill_reorder_native_manifest_and_projection(self):
        with tempfile.TemporaryDirectory() as path:
            config = self.config(path)
            model = SimpleNamespace(_dflash_aux_schema=config.schema())
            producer = PRODUCER.DFlashAuxProducer(config, model, is_last_pp_rank=True)
            first = self.transfer(config, "P-first", 17, 8)
            second = self.transfer(config, "P-second", 18, 6)
            try:
                producer.add_request(self.data(first))
                producer.add_request(self.data(second))
                producer.prepare(self.batch(["P-first", "P-second"], [0, 0], [5, 4]))
                self.assertEqual([(s.start, s.stop) for s in model._dflash_aux_row_slices], [(4, 5), (7, 9)])
                self.complete_model(producer)
                producer.publish()
                self.assertFalse(producer.requests["P-first"].published)
                producer.prepare(self.batch(["P-second", "P-first"], [4, 5], [2, 3]))
                self.assertEqual([(s.start, s.stop) for s in model._dflash_aux_row_slices], [(0, 2), (2, 5)])
                self.complete_model(producer)
                producer.publish()
                self.assertTrue(all(value.published for value in producer.requests.values()))
                store = WIRE.make_aux_store(config)
                for transfer in [first, second]:
                    descriptors = WIRE.read_transfer_manifest(store, transfer, timeout_s=3)
                    chunks = AUX.fetch_aux_objects(store, descriptors, timeout_s=3)
                    calls = []
                    draft = SimpleNamespace(
                        combine_hidden_states=lambda rows: rows[:, :2],
                        precompute_and_store_context_kv=lambda *args, calls=calls: calls.append(args),
                    )
                    AUX.project_complete_aux_tail(
                        draft,
                        chunks,
                        transfer.source_request_id,
                        transfer.generation,
                        transfer.endpoint,
                        transfer.schema,
                        torch.arange(4),
                        device="cpu",
                    )
                    self.assertEqual(calls[0][1].tolist(), list(range(transfer.endpoint - 4, transfer.endpoint)))
                    self.assertEqual(calls[0][0][:, 0].tolist(), [20 + p for p in calls[0][1].tolist()])
                store.close()
            finally:
                producer.close()

    def test_actual_worker_warmup_suspends_aux_owners_and_restores_strict_binding(self):
        consumer_module = load_source(
            "qwen4_cpu_aux_warmup_consumer",
            ROOT / "vllm_ascend/worker/v2/spec_decode/dflash/aux_consumer.py",
        )
        source = ROOT / "vllm_ascend/worker/worker.py"
        syntax = ast.parse(source.read_text())
        # Execute the actual worker-owned context, not a reproduction of it.
        guard = next(
            node
            for node in ast.walk(syntax)
            if isinstance(node, ast.With)
            and any(
                isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Call)
                and isinstance(item.value.func, ast.Name)
                and item.value.func.id == "warmup_kernels"
                for item in node.body
            )
        )
        code = compile(ast.fix_missing_locations(ast.Module(body=[guard], type_ignores=[])), str(source), "exec")
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as path:
                config = self.config(path)
                model = SimpleNamespace(_dflash_aux_schema=config.schema())
                producer = PRODUCER.DFlashAuxProducer(config, model, is_last_pp_rank=False)
                consumer = consumer_module.DFlashAuxConsumer(
                    config,
                    None,
                    parse_transfer=lambda data, role: None,
                    read_manifest=None,
                    event_factory=None,
                )
                data = SimpleNamespace(req_id="synthetic", sampling_params=None)

                def warmup(*args, producer=producer, consumer=consumer, data=data, fail=fail):
                    producer.add_request(data)
                    consumer.add_request(0, data)
                    producer.prepare(SimpleNamespace(req_ids=[data.req_id]))
                    consumer.import_batch(None, None)
                    producer.publish()
                    self.assertEqual(producer.requests, {})
                    self.assertEqual(consumer.pending, {})
                    if fail:
                        raise RuntimeError("warmup failed")

                namespace = dict(
                    self=SimpleNamespace(model_runner=None, execute_model=None, sample_tokens=None),
                    eplb=None,
                    offload_manager=None,
                    nullcontext=nullcontext,
                    aux_producer=producer,
                    aux_consumer=consumer,
                    warmup_kernels=warmup,
                )
                try:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                            exec(code, namespace)
                    else:
                        exec(code, namespace)
                    self.assertFalse(producer._capture_suspended)
                    self.assertFalse(consumer._import_suspended)
                    self.assertEqual(producer.plan, [])
                    self.assertEqual(model._dflash_aux_row_slices, ())
                    with self.assertRaisesRegex(ValueError, "lacks transfer binding"):
                        producer.add_request(data)
                    with self.assertRaisesRegex(ValueError, "complete auxiliary transfer descriptor"):
                        consumer.add_request(0, data)
                    producer.add_request(self.data(self.transfer(config, "real", 1, 8)))
                    self.assertIn("real", producer.requests)
                finally:
                    producer.close()

    def test_binding_apc_gap_and_slot_reuse_are_not_ready(self):
        with tempfile.TemporaryDirectory() as path:
            config = self.config(path)
            model = SimpleNamespace(_dflash_aux_schema=config.schema())
            producer = PRODUCER.DFlashAuxProducer(config, model, is_last_pp_rank=True)
            transfer = self.transfer(config, "P", 1, 8)
            try:
                for bad in [self.data(transfer, computed=5), self.data(transfer, req_id="wrong")]:
                    with self.assertRaises(ValueError):
                        producer.add_request(bad)
                producer.add_request(self.data(transfer))
                producer.prepare(self.batch(["P"], [5], [3]))
                self.complete_model(producer)
                with self.assertRaises(ValueError):
                    producer.publish()  # positions [4,5) were never recomputed
                self.assertFalse(producer.requests["P"].published)
                self.assertEqual(model._dflash_aux_row_slices, ())
                producer.remove_request("P")
                newer = self.transfer(config, "P", 2, 8)
                producer.add_request(self.data(newer, computed=4))
                self.assertNotEqual(newer.manifest_key, transfer.manifest_key)
                self.assertFalse(producer.requests["P"].descriptors)
                producer.prepare(self.batch(["P"], [4], [4]))
                self.complete_model(producer)
                producer.publish()
                store = WIRE.make_aux_store(config)
                self.assertTrue(WIRE.read_transfer_manifest(store, newer, timeout_s=3))
                self.assertIsNone(store.get(transfer.manifest_key))
                store.close()
            finally:
                producer.close()

    def test_actual_runner_execute_orders_capture_publish_and_aborts_failed_forward(self):
        from vllm.sequence import IntermediateTensors

        source = ROOT / "vllm_ascend/worker/v2/model_runner.py"
        tree = ast.parse(source.read_text())
        runner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
        methods = [
            node
            for node in runner.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"execute_model", "prepare_attn", "add_requests", "_remove_request"}
        ]
        for method in methods:
            method.decorator_list = []  # Keep production bodies, avoid device/serving decorators.
        events = []
        complete_model = self.complete_model

        class Base:
            def prepare_attn(self, batch):
                events.append("base_attn")
                return "metadata"

            def add_requests(self, output):
                for data in output.scheduled_new_reqs:
                    self._remove_request(data.req_id)

            def _remove_request(self, req_id):
                events.append("base_remove")
                return True

            def execute_model(self, output, **kwargs):
                self.add_requests(output)
                self.prepare_attn(self.test_batch)
                events.append("target_forward")
                if self.raise_forward:
                    raise RuntimeError("target failed")
                complete_model(self._dflash_aux_producer)
                return None

        cpu_class = ast.ClassDef(
            name="CPURunner",
            bases=[ast.Name(id="Base", ctx=ast.Load())],
            keywords=[],
            body=methods,
            decorator_list=[],
        )
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cpu_class],
            type_ignores=[],
        )
        namespace = {
            "Base": Base,
            "HostMirrorConnector": type("Mirror", (), {}),
            "IntermediateTensors": IntermediateTensors,
            "has_kv_transfer_group": lambda: False,
            "requires_collective_draft_step": lambda _: False,
            "_should_skip_dp_metadata_sync": lambda *args: False,
            "nullcontext": nullcontext,
            "vllm_version_is": lambda _: False,
            "d2h_retire": lambda *args: None,
            "update_cos_sin": lambda _: events.append("rope"),
            "lmhead_tp_enable": lambda: False,
        }
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        with tempfile.TemporaryDirectory() as path:
            config = self.config(path)
            model = SimpleNamespace(_dflash_aux_schema=config.schema())
            producer = PRODUCER.DFlashAuxProducer(config, model, is_last_pp_rank=True)
            original_publish = producer.publish

            def publish():
                events.append("publish")
                original_publish()

            producer.publish = publish
            instance = namespace["CPURunner"]()
            instance._dflash_aux_producer = producer
            instance.model_state = SimpleNamespace(
                finish_execution=lambda **kwargs: events.append(("finish", kwargs["failed"]))
            )
            instance.vllm_config = SimpleNamespace()
            instance.spec_tree = None
            instance.test_batch = self.batch(["P"], [4], [4])
            instance.test_batch.positions = torch.arange(4, 8)
            instance.raise_forward = False
            instance._start_dump_data = lambda **kwargs: None
            instance._maybe_send_draft_kv = lambda _: events.append("ordinary_mtp")
            instance.kvpp = SimpleNamespace(complete_forward=lambda: events.append("complete"))
            transfer = self.transfer(config, "P", 3, 8)
            output = SimpleNamespace(
                total_num_scheduled_tokens=4,
                num_scheduled_tokens={"P": 4},
                scheduled_new_reqs=[self.data(transfer, computed=4)],
                preempted_req_ids=None,
            )
            try:
                instance.execute_model(output)
                self.assertTrue(producer.requests["P"].published)
                self.assertLess(events.index("target_forward"), events.index(("finish", False)))
                self.assertLess(events.index(("finish", False)), events.index("publish"))
                self.assertLess(events.index("publish"), events.index("ordinary_mtp"))
                self.assertEqual(model._dflash_aux_row_slices, ())
                events.clear()
                instance.raise_forward = True
                with self.assertRaisesRegex(RuntimeError, "target failed"):
                    instance.execute_model(output)
                self.assertIn(("finish", True), events)
                self.assertNotIn("publish", events)
                self.assertNotIn("ordinary_mtp", events)
                self.assertEqual(producer.plan, [])
                self.assertEqual(model._dflash_aux_row_slices, ())
            finally:
                producer.close()


if __name__ == "__main__":
    unittest.main()
