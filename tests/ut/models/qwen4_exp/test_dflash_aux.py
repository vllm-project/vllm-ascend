# SPDX-License-Identifier: Apache-2.0
"""CPU reference checks; no serving/NPU execution or readiness claim."""

import ast
import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/dflash_aux.py"
SPEC = importlib.util.spec_from_file_location("qwen4_dflash_aux_contract", SOURCE)
AUX = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUX
SPEC.loader.exec_module(AUX)


class Mixer:
    def combine(self, hidden, block, injection):
        return hidden + block.repeat(1, 2) * injection.repeat(1, 2)

    def mix(self, hidden):
        return hidden, hidden.unflatten(-1, (2, 2)).mean(1) * 3, torch.ones_like(hidden[:, :2])

    def combine_and_mix(self, hidden, block, injection):
        return self.mix(self.combine(hidden, block, injection))


class Attention(torch.nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states + 1


class AddPLE(torch.nn.Module):
    def forward(self, hidden, *args):
        return hidden + 7


def real_decoder_forward():
    # Execute the verified upstream method body, without importing/constructing
    # a 35B model or device-specific dependencies. Mathematical modules are
    # small CPU references; the control flow/order is the production source.
    import vllm

    source = Path(vllm.__file__).parent / "models/qwen4_exp/amd/model.py"
    tree = ast.parse(source.read_text())
    decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Qwen4ExpDecoderLayer")
    forward = next(node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["forward"]


class AuxContractTest(unittest.TestCase):
    def schema(self, mode="hc_mean", window=4):
        return AUX.DFlashAuxSchema(mode, (20, 24, 28, 32, 36), 2, window)

    def test_pp2_physical_ownership_and_schema_errors(self):
        mean, mix = self.schema(), self.schema("hc_mix")
        self.assertTrue(mean.owns(20, 0, 20))
        self.assertFalse(mean.owns(20, 20, 40))
        self.assertFalse(mix.owns(20, 0, 20))
        self.assertTrue(mix.owns(20, 20, 40))
        for args in [("unknown", (20,), 2), ("hc_mean", (True,), 2), ("hc_mean", (24, 20), 2)]:
            with self.assertRaises(ValueError):
                AUX.DFlashAuxSchema(*args)

    def test_actual_pp_copy_accepts_compact_tap_and_does_not_consume_stale_rows(self):
        import vllm
        from vllm.distributed.pp_transport import check_intermediate_tensors, intermediate_tensor_specs
        from vllm.sequence import IntermediateTensors

        pp_source = Path(vllm.__file__).parent / "v1/worker/gpu/pp_utils.py"
        tree = ast.parse(pp_source.read_text())
        handler = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PPHandler")
        copy_method = next(
            node for node in handler.body if isinstance(node, ast.FunctionDef) and node.name == "copy_received"
        )
        namespace = {
            "IntermediateTensors": IntermediateTensors,
            "get_tp_group": lambda: SimpleNamespace(world_size=1),
            "cdiv": lambda a, b: (a + b - 1) // b,
        }
        exec(compile(ast.Module(body=[copy_method], type_ignores=[]), str(pp_source), "exec"), namespace)
        schema = self.schema()
        config = SimpleNamespace(num_hidden_layers=40, hidden_size=2)
        p0 = SimpleNamespace(start_layer=0, end_layer=20, config=config)
        p1 = SimpleNamespace(start_layer=20, end_layer=40, config=config)
        p1.make_empty_intermediate_tensors = lambda n, dtype, device: IntermediateTensors(
            {"hidden_states": torch.zeros(n, 4, dtype=dtype, device=device)}
        )
        AUX.configure_aux_relay(p1, schema)
        receive = p1.make_empty_intermediate_tensors(8, torch.bfloat16, "cpu")
        key = AUX.aux_relay_key(20)
        receive[key].fill_(-999)
        tap = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
        output = IntermediateTensors({"hidden_states": torch.zeros(8, 4, dtype=torch.bfloat16)})
        sent, _ = AUX.finish_aux_relay(p0, schema, {20: tap}, None, output, 2, dtype=torch.bfloat16, device="cpu")
        self.assertEqual(sent[key].shape[0], 2)
        check_intermediate_tensors(sent.tensors, intermediate_tensor_specs(receive, frozenset()))
        namespace["copy_received"](SimpleNamespace(sequence_parallel=frozenset()), receive, sent, 8, 8)
        torch.testing.assert_close(receive[key][:2], tap)
        self.assertTrue(torch.all(receive[key][2:] == -999))
        ordinary = (torch.zeros(8, 2), [torch.ones(8, 2)])
        same, complete = AUX.finish_aux_relay(
            p1,
            schema,
            {i: torch.ones(2, 2) for i in schema.layer_ids[1:]},
            receive,
            ordinary,
            2,
            dtype=torch.bfloat16,
            device="cpu",
        )
        self.assertIs(same, ordinary)
        torch.testing.assert_close(complete[20], tap)
        self.assertEqual(complete.keys(), set(schema.layer_ids))
        empty, _ = AUX.finish_aux_relay(p0, schema, {}, None, output, 0, dtype=torch.bfloat16, device="cpu")
        self.assertEqual(empty[key].shape[0], 1)
        _, empty_taps = AUX.finish_aux_relay(p1, schema, {}, receive, ordinary, 0, dtype=torch.bfloat16, device="cpu")
        self.assertEqual(empty_taps, {})

    def test_actual_upstream_layer_taps_ple_delay_and_alias(self):
        class Decoder(torch.nn.Module):
            forward = real_decoder_forward()

            def __init__(self):
                super().__init__()
                self.ple = AddPLE()
                self.attn_hyper_connection = Mixer()
                self.mlp_hyper_connection = Mixer()
                self.self_attn = Attention()
                self.mlp = Attention()
                self.layer_type = "indexed_attention"
                self.use_hc_sequence_parallel = self.use_sequence_parallel = False

        for mode, index, first, last in [("hc_mean", 20, 0, 20), ("hc_mix", 20, 20, 40)]:
            with self.subTest(mode=mode):
                layer = Decoder()
                layers = [None] * 40
                layers[index - 1 if mode == "hc_mean" else index] = layer
                model = SimpleNamespace(
                    layers=layers,
                    start_layer=first,
                    end_layer=last,
                    config=SimpleNamespace(hidden_size=2, hc_count=2, num_hidden_layers=40),
                )
                schema = AUX.DFlashAuxSchema(mode, (index,), 2)
                hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
                arguments = dict(
                    hidden_states=hidden,
                    prev_block_output=torch.ones(3, 2),
                    prev_injection=torch.ones(3, 2),
                    positions=torch.arange(3),
                    input_ids=torch.ones(3),
                    query_start_loc=torch.tensor([0, 3]),
                    ngram_context=torch.ones(3),
                    return_aux_hidden_state=True,
                )
                ordinary = layer(**arguments)
                with AUX.DFlashAuxCapture(model, schema, [slice(1, 3)]) as capture:
                    output = layer(**arguments)
                for before, after in zip(ordinary, output):
                    torch.testing.assert_close(before, after)
                expected = (
                    output[3]
                    if mode == "hc_mix"
                    else layer.mlp_hyper_connection.combine(*output[:3]).unflatten(-1, (2, 2)).mean(1)
                )
                saved = capture.require_local_taps()[index]
                torch.testing.assert_close(saved, expected[1:3])
                expected.fill_(-999)
                self.assertFalse(torch.any(saved == -999))
                self.assertFalse(layer._forward_hooks)
                self.assertFalse(layer.self_attn._forward_pre_hooks)

    def test_missing_stage_taps_rejected_and_hooks_removed(self):
        model = SimpleNamespace(
            layers=[None] * 40,
            start_layer=0,
            end_layer=0,
            config=SimpleNamespace(hidden_size=2, hc_count=2, num_hidden_layers=40),
        )
        with AUX.DFlashAuxCapture(model, self.schema(), [slice(0, 1)]) as capture:
            pass
        self.assertEqual(capture.require_local_taps(), {})
        with self.assertRaises(ValueError):
            AUX.snapshot_aux_object(AUX.DFlashAuxSpan("r", 1, 8, 4, 8, self.schema()), {})

    def test_chunk_retry_projection_and_incarnation_rejection(self):
        schema = self.schema()
        chunks = []
        for start, end in [(4, 6), (6, 8)]:
            span = AUX.DFlashAuxSpan("r", 7, 8, start, end, schema)
            taps = {i: torch.full((end - start, 2), float(i + start), dtype=torch.bfloat16) for i in schema.layer_ids}
            fields, metadata = AUX.snapshot_aux_object(span, taps)
            chunks.append((span, fields, metadata))
        calls = []
        draft = SimpleNamespace(
            combine_hidden_states=lambda rows: rows[:, :2],
            precompute_and_store_context_kv=lambda *args: calls.append(args),
        )
        positions = AUX.project_complete_aux_tail(
            draft, chunks[::-1] + [chunks[0]], "r", 7, 8, schema, torch.arange(4), device="cpu"
        )
        self.assertEqual(positions.tolist(), [4, 5, 6, 7])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][:, 0].tolist(), [24, 24, 26, 26])
        for invalid in [chunks[:1], [], [(chunks[0][0], chunks[0][1], {})]]:
            with self.assertRaises(ValueError):
                AUX.project_complete_aux_tail(draft, invalid, "r", 7, 8, schema, torch.arange(4), device="cpu")
        with self.assertRaises(ValueError):
            AUX.project_complete_aux_tail(draft, chunks, "r", 8, 8, schema, torch.arange(4), device="cpu")
        for slots in [torch.tensor([-1, 0, 1, 2]), torch.tensor([0, 0, 1, 2]), torch.ones(4)]:
            with self.assertRaises(ValueError):
                AUX.project_complete_aux_tail(draft, chunks, "r", 7, 8, schema, slots, device="cpu")
        span, fields, metadata = chunks[0]
        changed = {name: rows.clone().zero_() for name, rows in fields.items()}
        with self.assertRaises(ValueError):
            AUX.project_complete_aux_tail(
                draft, chunks + [(span, changed, metadata)], "r", 7, 8, schema, torch.arange(4), device="cpu"
            )
        self.assertEqual(len(calls), 1)

    def test_native_serialization_snapshots_survive_source_mutation(self):
        schema = self.schema()
        span = AUX.DFlashAuxSpan("r", 0, 4, 0, 4, schema)
        taps = {i: torch.ones(4, 2, dtype=torch.bfloat16) for i in schema.layer_ids}
        fields, metadata = AUX.snapshot_aux_object(span, taps)
        for rows in taps.values():
            rows.zero_()
        restored = AUX.restore_aux_object(span, fields, metadata)
        self.assertTrue(all(torch.all(rows == 1) for rows in restored.values()))
        bad = dict(metadata)
        bad["qwen4_dflash_aux_schema"] = self.schema("hc_mix").metadata()
        with self.assertRaises(ValueError):
            AUX.restore_aux_object(span, fields, bad)

    def test_real_aux_writer_read_retry_and_staging_is_not_ready(self):
        from vllm.distributed.aux_output_connector.object_store import AuxObjectWriter
        from vllm.distributed.aux_output_connector.store import BlockObjectStoreError

        class Store:
            def __init__(self):
                self.data = {}
                self.permit_send = threading.Event()

            def put_batch(self, keys, values):
                if not self.permit_send.wait(3):
                    raise RuntimeError("test did not permit send")
                self.data.update(zip(keys, values))

            def get(self, key):
                return self.data.get(key)

            def close(self):
                pass

        schema = self.schema()
        span = AUX.DFlashAuxSpan("r", 0, 4, 0, 4, schema)
        taps = {i: torch.ones(4, 2, dtype=torch.bfloat16) for i in schema.layer_ids}
        store = Store()
        writer = AuxObjectWriter(store, timeout_s=3, dedup_existing=False)
        staged = threading.Event()
        try:
            descriptors = AUX.queue_aux_objects(writer, "test", [(span, taps)], on_staged=staged.set)
            self.assertTrue(staged.wait(3))
            self.assertFalse(store.data, "staging callback must precede store visibility")
            store.permit_send.set()
            chunks = AUX.fetch_aux_objects(store, descriptors, timeout_s=3)
            restored = AUX.restore_aux_object(*chunks[0])
            self.assertTrue(all(torch.all(rows == 1) for rows in restored.values()))
            newer = AUX.DFlashAuxSpan("r", 1, 4, 0, 4, schema)
            with self.assertRaises(ValueError):
                AUX.fetch_aux_objects(store, [(descriptors[0][0], newer)], timeout_s=3)
            # Missing object cannot turn into ready even after another object's
            # source-staging callback fired. Native store owns retries/deadline.
            with self.assertRaises(BlockObjectStoreError):
                AUX.fetch_aux_objects(store, [("test/missing", span)], timeout_s=0.01)
        finally:
            store.permit_send.set()
            writer.close()

    def test_apc_tail_recompute_checkpoint_preserves_stricter_limit(self):
        from vllm.v1.request import Request

        request = Request.__new__(Request)
        request._all_token_ids = [1] * 131072
        request.prefix_cache_hit_limit = None
        self.assertEqual(AUX.bound_prefix_for_aux_recompute(request, 131071, self.schema(window=2048), 128), 128896)
        self.assertTrue(request.skip_reading_external_kv)
        self.assertEqual(request.get_max_cache_hit_length(), 128896)
        request.prefix_cache_hit_limit = 128
        self.assertEqual(AUX.bound_prefix_for_aux_recompute(request, 131071, self.schema(window=2048), 128), 128)


if __name__ == "__main__":
    unittest.main()
