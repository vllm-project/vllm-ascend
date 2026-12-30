# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the GLM-5.4 Ascend pipeline relay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.models.glm54 import pipeline


def layout(cycles=2):
    return SimpleNamespace(
        start=26, loop_layers=28, first_loop_end=54, coda_start=26 + 28 * cycles, effective_layers=50 + 28 * cycles
    )


class TestCuts(unittest.TestCase):
    def setUp(self):
        self.pattern = "F" * 26 + "FSSS" * 7 + "S" * 28 + "F" * 24

    def test_pp2_and_pp4(self):
        (cut,) = pipeline.plan_pipeline_cuts(layout(), self.pattern, [(0, 54), (54, 106)])
        self.assertEqual(cut.kv_slots, tuple(range(26, 54)))
        self.assertEqual(cut.topk_anchors, (26, 30, 34, 38, 42, 46, 50))
        cuts = pipeline.plan_pipeline_cuts(layout(), self.pattern, [(0, 26), (26, 54), (54, 82), (82, 106)])
        self.assertEqual(cuts, (pipeline.PipelineCut(), cut, pipeline.PipelineCut()))
        # For three cycles the source may execute cycles 0 and 1 locally
        # before relaying cycle-0 state to the sole remaining reader stage.
        three = self.pattern[:82] + "S" * 28 + self.pattern[82:]
        self.assertEqual(pipeline.plan_pipeline_cuts(layout(3), three, [(0, 82), (82, 134)]), (cut,))

    def test_loop_local(self):
        cuts = pipeline.plan_pipeline_cuts(layout(), self.pattern, [(0, 26), (26, 82), (82, 106)])
        self.assertEqual(cuts, (pipeline.PipelineCut(), pipeline.PipelineCut()))
        relay = pipeline.PipelineRelay(None, *cuts, {}, {})
        tensors = {"hidden_states": torch.empty(3, 4)}
        self.assertEqual(relay.empty_tensors(3, "cpu"), {})
        relay.receive(tensors)
        relay.send(tensors)
        self.assertEqual(list(tensors), ["hidden_states"])

    def test_invalid_partition(self):
        for stages in ([], [(0, 78)], [(0, 26), (27, 106)], [(0, 53), (53, 106)], [(0, 39), (39, 106)]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                pipeline.plan_pipeline_cuts(layout(), self.pattern, stages)
        with self.assertRaisesRegex(ValueError, "later cycles"):
            pipeline.plan_pipeline_cuts(layout(3), "F" * 134, [(0, 54), (54, 82), (82, 134)])

    def test_missing_full_indexer(self):
        for cut in (26, 82):
            pattern = self.pattern[:cut] + "S" + self.pattern[cut + 1 :]
            with self.assertRaisesRegex(ValueError, "full indexer"):
                pipeline.plan_pipeline_cuts(layout(), pattern, [(0, cut), (cut, 106)])
        with self.assertRaisesRegex(ValueError, "cycle-0 Top-K anchor"):
            pipeline.plan_pipeline_cuts(layout(), "F" * 26 + "S" * 80, [(0, 54), (54, 106)])


def make_stage(parts, *, sender):
    sources = {}
    metadata = {}
    for slot in (26, 27):
        name = f"model.layers.{slot}.self_attn.attn"
        spec = SimpleNamespace(
            num_kv_heads=1, head_size=sum(parts), dtype=torch.int8 if len(parts) == 1 else torch.bfloat16
        )
        caches = tuple(torch.zeros((4, 128, 1, width), dtype=spec.dtype) for width in parts)
        layer = SimpleNamespace(layer_name=name, kv_cache=caches, get_kv_cache_spec=lambda _, spec=spec: spec)
        sources[slot] = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(mla_attn=layer)))
        metadata[name] = SimpleNamespace(
            slot_mapping=torch.tensor([255, 383, 384, -1, 512], dtype=torch.int32),
            num_actual_tokens=5,
            query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
            seq_lens=torch.tensor([4096], dtype=torch.int32),
        )
    topk = torch.full((8, 2048), -1, dtype=torch.int32)
    cut = pipeline.PipelineCut((26, 27), (26,))
    relay = pipeline.PipelineRelay(None, None if sender else cut, cut if sender else None, sources, {26: topk})
    return relay, metadata, topk


class TestRelay(unittest.TestCase):
    def test_pcp_uses_local_slots_then_restores_peer_rows(self):
        tx, source_meta, _ = make_stage((656,), sender=True)
        rx, target_meta, _ = make_stage((656,), sender=False)
        packet = rx.empty_tensors(5, "cpu")
        for meta in (*source_meta.values(), *target_meta.values()):
            meta.pcp_prolog_local_slots = torch.tensor([128, 129, 130, -1, -1])
        for slot in tx.layers:
            tx.layers[slot].kv_cache[0][1, 0].fill_(slot)
            rx.layers[slot].impl = SimpleNamespace(_sync_pcp_kv_cache=self.restore_peer)

        with patch.object(pipeline, "_step_metadata", return_value=source_meta):
            tx._copy(tx.outgoing, packet, scatter=False)
        with patch.object(pipeline, "_step_metadata", return_value=target_meta):
            rx.receive(packet)
        for slot, layer in rx.layers.items():
            cache = layer.kv_cache[0]
            self.assertTrue(torch.all(cache[1, 0] == slot))
            self.assertTrue(torch.all(cache[2, 0] == slot + 1))
            self.assertFalse(torch.any(cache[1, 127]))

    @staticmethod
    def restore_peer(cache, metadata):
        cache[0][2, 0].copy_(cache[0][1, 0] + 1)

    def test_received_topk_uses_local_request_lengths(self):
        rx, metadata, topk = make_stage((656,), sender=False)
        packet = rx.empty_tensors(6, "cpu")
        received = packet["pp_topk_26"]
        received[:5, :3] = torch.tensor([[2, 0, 3], [9, -1, 2], [-1, 7, 8], [4, 3, 1], [-1, -1, -1]])
        original = received.clone()
        for meta in metadata.values():
            # Local requests can be shorter than the sender's during capture.
            # Include a zero-query request and a final padded row.
            meta.query_start_loc = torch.tensor([0, 2, 2, 6], dtype=torch.int32)
            meta.seq_lens = torch.tensor([2, 8, 4], dtype=torch.int32)
        topk.fill_(99)
        with patch.object(pipeline, "_step_metadata", return_value=metadata):
            rx.receive(packet)
        self.assertEqual(topk[:5, :3].tolist(), [[-1, 0, -1], [0, -1, -1], [0, -1, -1], [-1, 3, 1], [0, -1, -1]])
        self.assertTrue(torch.equal(received, original))
        self.assertTrue(torch.all(topk[5:] == 99))

    def test_shorter_replay_ignores_stale_receive_tail(self):
        slots = torch.tensor([128, 256, -1, -1])
        cache = torch.zeros(3, 128, 1, 1, dtype=torch.uint8)
        cache[0].fill_(9)
        wire = torch.tensor([[11], [22], [33], [44]], dtype=torch.uint8)
        pipeline.copy_cache_rows((cache,), wire, slots, scatter=True)
        self.assertEqual(cache[:, 0, 0, 0].tolist(), [9, 11, 22])
        meta = SimpleNamespace(query_start_loc=torch.tensor([0, 1, 2, 2, 2]), seq_lens=torch.tensor([2, 8, 0, 0]))
        topk = torch.tensor([[1, 2], [2, 3], [3, 4], [5, 6]], dtype=torch.int32)
        self.assertEqual(pipeline._within_requests(topk, meta).tolist(), [[1, -1], [2, 3], [0, -1], [0, -1]])

    def test_missing_lengths_and_empty_batch(self):
        topk = torch.tensor([[5, -1]], dtype=torch.int32)
        meta = SimpleNamespace(query_start_loc=None, seq_lens=None)
        self.assertIs(pipeline._within_requests(topk, meta), topk)
        self.assertEqual(pipeline._within_requests(topk[:0], meta).shape, (0, 2))

    def test_round_trip(self):
        for parts in ((656,), (512, 64)):
            with self.subTest(parts=parts):
                self._round_trip(parts)

    def _round_trip(self, parts):
        tx, src_meta, src_topk = make_stage(parts, sender=True)
        rx, dst_meta, dst_topk = make_stage(parts, sender=False)
        # Deliberately use nonconsecutive, differently placed destination pages.
        for meta in dst_meta.values():
            meta.slot_mapping = torch.tensor([256, 129, 511, -1, 8192])
        for slot, layer in tx.layers.items():
            for tensor in layer.kv_cache:
                # Include all bit patterns, including BF16 NaNs and signed scales.
                tensor.view(torch.uint8).random_(0, 256)
                tensor[0].zero_()
        src_topk[:5].random_(-1, 4096)
        payload = {"hidden_states": torch.randn(5, 16)}
        with patch.object(pipeline, "_step_metadata", return_value=src_meta):
            tx.send(payload)
        self.assertEqual(set(payload), {"hidden_states", "pp_kv_26", "pp_kv_27", "pp_topk_26"})
        incoming = rx.empty_tensors(5, "cpu")
        self.assertEqual(incoming["pp_kv_26"].shape, (5, 656 if len(parts) == 1 else 1152))
        self.assertEqual(incoming["pp_kv_26"].dtype, torch.uint8)
        self.assertEqual(incoming["pp_topk_26"].dtype, torch.int32)
        self.assertTrue(torch.all(incoming["pp_topk_26"][:, 0] == 0))
        before = src_topk[:5].clone()
        src_topk.zero_()  # An in-flight send must not refer to the next step's Top-K.
        for key, value in incoming.items():
            value.copy_(payload[key])
        with patch.object(pipeline, "_step_metadata", return_value=dst_meta):
            rx.receive(incoming)
        self.assertTrue(torch.equal(dst_topk[:5], before))
        self.assertTrue(torch.all(dst_topk[5:] == -1))
        for slot, layer in tx.layers.items():
            for src, dst in zip(layer.kv_cache, rx.layers[slot].kv_cache):
                expected = torch.zeros_like(dst.view(torch.uint8))
                expected[2, 0] = src[1, 127].view(torch.uint8)
                expected[1, 1] = src[2, 127].view(torch.uint8)
                expected[3, 127] = src[3, 0].view(torch.uint8)
                self.assertTrue(torch.equal(expected, dst.view(torch.uint8)))
        # A subsequent chunk must preserve live prefix rows.
        prior = rx.layers[26].kv_cache[0][2, 0].view(torch.uint8).clone()
        for meta in [*src_meta.values(), *dst_meta.values()]:
            meta.slot_mapping = torch.tensor([257])
            meta.num_actual_tokens = 1
        payload = {"hidden_states": torch.randn(1, 16)}
        with patch.object(pipeline, "_step_metadata", return_value=src_meta):
            tx.send(payload)
        with patch.object(pipeline, "_step_metadata", return_value=dst_meta):
            rx.receive(payload)
        self.assertTrue(torch.equal(prior, rx.layers[26].kv_cache[0][2, 0].view(torch.uint8)))
        self.assertTrue(
            torch.equal(
                rx.layers[26].kv_cache[0][2, 1].view(torch.uint8), tx.layers[26].kv_cache[0][2, 1].view(torch.uint8)
            )
        )

    def test_profile_without_metadata_and_invalid_width(self):
        tx, _, _ = make_stage((656,), sender=True)
        rx, _, _ = make_stage((656,), sender=False)
        payload = {"hidden_states": torch.zeros(2, 16)}
        with patch.object(pipeline, "_step_metadata", return_value=None):
            tx.send(payload)
            rx.receive(payload)
        self.assertTrue(torch.all(payload["pp_kv_26"] == 0))
        with self.assertRaisesRegex(ValueError, "row size"):
            pipeline.copy_cache_rows(
                tx.layers[26].kv_cache, torch.zeros(1, 512, dtype=torch.uint8), torch.tensor([256]), scatter=True
            )

    def test_padding_and_shared_mapping(self):
        tx, metadata, topk = make_stage((656,), sender=True)
        mapping = torch.tensor([128, 129, 130])
        for meta in metadata.values():
            meta.slot_mapping = mapping
            meta.num_actual_tokens = 2
        topk.fill_(10)
        for layer in tx.layers.values():
            layer.kv_cache[0][1].fill_(7)
        with (
            patch.object(pipeline, "_step_metadata", return_value=metadata),
            patch.object(torch, "where", wraps=torch.where) as normalize,
        ):
            payload = {"hidden_states": torch.zeros(3, 16)}
            tx.send(payload)
            self.assertEqual(normalize.call_count, 1)
            self.assertTrue(torch.all(payload["pp_kv_27"][:2] == 7))
            self.assertTrue(torch.all(payload["pp_kv_27"][2] == 0))
            self.assertTrue(torch.all(payload["pp_topk_26"][2, 1:] == -1))
            # Slot tensors may be updated in place between runner invocations.
            mapping[0] = 260
            tx.send(payload)
            self.assertEqual(normalize.call_count, 2)
            self.assertTrue(torch.all(payload["pp_kv_26"][0] == 0))


if __name__ == "__main__":
    unittest.main()
