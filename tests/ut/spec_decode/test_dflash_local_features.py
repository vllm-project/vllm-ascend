# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.models import qwen3_next
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.worker.v2.spec_decode.dflash import local_features as local
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


def make_decoder(cls):
    decoder = cls.__new__(cls)
    torch.nn.Module.__init__(decoder)
    decoder.config = SimpleNamespace(hidden_size=4)
    decoder.start_layer, decoder.end_layer = 0, 1
    decoder.aux_hidden_state_layers = (0, 1)

    def layer(*, positions, hidden_states, residual):
        return hidden_states + 2, hidden_states

    decoder.layers = [Mock(use_attn_reduce_scatter_for_moe=True, side_effect=layer)]
    decoder.norm = lambda h, r: (h + r, None)
    return decoder


class TestDFlashLocalFeatures(unittest.TestCase):
    def setUp(self):
        self.worker = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
        self.worker.context_kv_only = True
        self.worker.dtype = torch.float32
        self.worker._aux_staging = None
        self.worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))
        self.weight = torch.arange(32).reshape(8, 4).float()
        self.fc = Mock(spec=local.ReplicatedLinear, input_size=8, output_size=4)
        self.worker.model = SimpleNamespace(
            model=SimpleNamespace(fc=self.fc, use_aux_hidden_state=True),
            combine_hidden_states=Mock(side_effect=lambda x: x.to(self.weight.dtype) @ self.weight),
        )

    def load(self, decoder):
        with patch.object(DFlashSpeculator, "load_model") as load:
            self.worker.load_model(decoder)
            load.assert_called_once_with(decoder)
        return self.worker._projects_local_features

    def test_native_forward_gathers_once_after_local_projection(self):
        for cls in (qwen3_next.Qwen3NextModel, Qwen3_5Model):
            decoder = make_decoder(cls)
            original = decoder.forward
            self.assertTrue(self.load(decoder))
            self.assertTrue(self.load(decoder))
            self.assertEqual(decoder.forward, original)
            for size, tokens in ((2, 1), (3, 7), (8, 17), (8, 32)):
                with self.subTest(decoder=cls, size=size, tokens=tokens):
                    self.check_forward(decoder, size, tokens)

    def check_forward(self, decoder, size, tokens):
        rows = (tokens + size - 1) // size
        padded = torch.arange(rows * size * 4).reshape(-1, 4).float()
        target = 2 * padded + 2
        expected = torch.cat([padded, target], dim=-1) @ self.weight
        packed = torch.cat([target, expected], dim=-1)
        project = self.worker.model.combine_hidden_states
        project.reset_mock()

        def gather(shard, dim):
            self.assertEqual(project.call_count, 1)
            self.assertEqual(dim, 0)
            torch.testing.assert_close(shard, packed[:rows])
            return torch.cat([shard, packed[rows:]], dim=dim)

        with (
            patch.object(
                qwen3_next, "get_pp_group", return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True)
            ),
            patch.object(qwen3_next, "sequence_parallel_chunk", return_value=padded[:rows]),
            patch.object(qwen3_next, "tensor_model_parallel_all_gather", side_effect=gather) as collective,
        ):
            hidden, features = decoder.forward(
                input_ids=None, positions=torch.arange(tokens), inputs_embeds=padded[:tokens]
            )
            self.worker.hidden_states = torch.full((tokens + 1, 4), -1.0)
            self.worker._store_hidden_states(tokens, hidden, features)
        collective.assert_called_once()
        project.assert_called_once()
        self.assertEqual(project.call_args.args[0].shape, (rows, 8))
        torch.testing.assert_close(hidden, target[:tokens])
        torch.testing.assert_close(self.worker.hidden_states[:tokens], expected[:tokens])
        torch.testing.assert_close(self.worker.hidden_states[tokens], torch.full((4,), -1.0))

    def test_incompatible_layout_keeps_native_collector(self):
        decoder = make_decoder(qwen3_next.Qwen3NextModel)
        original = decoder._maybe_add_hidden_state
        for obj, attr, setting in (
            (self.worker, "context_kv_only", False),
            (self.worker.vllm_config.model_config, "enforce_eager", False),
            (decoder.layers[0], "use_attn_reduce_scatter_for_moe", False),
            (decoder, "aux_hidden_state_layers", ()),
            (decoder, "aux_hidden_state_layers", (0,)),
            (decoder, "aux_hidden_state_layers", (0, 2)),
            (decoder, "start_layer", 1),
            (self.worker.model.model, "fc", None),
            (self.worker.model.model, "use_aux_hidden_state", False),
            (self.fc, "input_size", 12),
            (self.fc, "output_size", 8),
        ):
            with self.subTest(attr=attr, setting=setting), patch.object(obj, attr, setting):
                self.assertFalse(self.load(decoder))
                self.assertEqual(decoder._maybe_add_hidden_state, original)
        self.assertFalse(self.load(torch.nn.Module()))
        with patch.object(decoder, "_maybe_add_hidden_state", Mock()) as custom:
            self.assertFalse(self.load(decoder))
            self.assertIs(decoder._maybe_add_hidden_state, custom)

    def test_reload_restores_the_original_collector(self):
        decoder = make_decoder(qwen3_next.Qwen3NextModel)
        original = decoder._maybe_add_hidden_state
        self.assertTrue(self.load(decoder))
        self.worker.context_kv_only = False
        self.assertFalse(self.load(decoder))
        self.assertEqual(decoder._maybe_add_hidden_state, original)

    def test_local_taps_on_a_later_stage(self):
        decoder = make_decoder(qwen3_next.Qwen3NextModel)
        decoder.layers = [None, *decoder.layers, *decoder.layers]
        decoder.start_layer, decoder.end_layer = 1, 3
        decoder._aux_first_local_layer = 2
        decoder.aux_hidden_state_layers = (1, 3)
        self.assertFalse(self.load(decoder))
        decoder.aux_hidden_state_layers = (2, 3)
        self.assertTrue(self.load(decoder))

    def test_native_fallback_for_different_tap_dtype(self):
        decoder = make_decoder(qwen3_next.Qwen3NextModel)
        self.assertTrue(self.load(decoder))
        hidden = torch.ones(3, 4, dtype=torch.float64)
        taps = decoder._maybe_add_hidden_state([], 0, hidden, None)
        decoder._maybe_add_hidden_state(taps, 1, hidden, hidden)
        self.assertEqual(len(taps), 2)
        self.worker.model.combine_hidden_states.assert_not_called()
        self.worker.hidden_states = torch.zeros(3, 4)
        self.worker._store_hidden_states(3, hidden, taps)
        torch.testing.assert_close(self.worker.hidden_states, torch.cat(taps, dim=-1).float() @ self.weight)

    def test_empty_features_and_graph_staging(self):
        target = torch.ones(4, 4)
        self.worker.hidden_states = torch.zeros_like(target)
        self.worker._store_hidden_states(4, target, [])
        torch.testing.assert_close(self.worker.hidden_states, target)
        self.worker._aux_staging = torch.empty(2, 8)
        features = torch.arange(32).reshape(4, 8).float()
        self.worker._store_hidden_states(4, target, [features], num_graph_tokens=2)
        torch.testing.assert_close(self.worker._aux_staging, features[:2])
        torch.testing.assert_close(self.worker.hidden_states[:2], target[:2])
        torch.testing.assert_close(self.worker.hidden_states[2:], features[2:] @ self.weight)
