# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.models import qwen3_next
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

from vllm_ascend.worker.v2.spec_decode.dflash import local_features as local
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


class TestDFlashLocalFeatures(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=1,
                pipeline_parallel_size=1,
                tensor_parallel_size=8,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            speculative_config=SimpleNamespace(method="dflash", draft_tensor_parallel_size=8),
            model_config=SimpleNamespace(enforce_eager=True),
        )
        self.decoder = Qwen3_5Model.__new__(Qwen3_5Model)
        torch.nn.Module.__init__(self.decoder)
        self.decoder.config = SimpleNamespace(hidden_size=4)
        self.decoder.start_layer, self.decoder.end_layer = 0, 1
        self.decoder.aux_hidden_state_layers = (0, 1)
        self.decoder.layers = [Mock(use_attn_reduce_scatter_for_moe=True, side_effect=self._layer)]
        self.decoder.norm = lambda h, r: (h + r, None)
        fc = Mock(spec=local.ReplicatedLinear, input_size=8, output_size=4)
        self.weight = torch.arange(32).reshape(8, 4).float()
        self.draft = SimpleNamespace(
            model=SimpleNamespace(fc=fc), combine_hidden_states=Mock(side_effect=lambda x: x @ self.weight)
        )

    @staticmethod
    def _layer(*, positions, hidden_states, residual):
        return hidden_states + 2, hidden_states

    def test_native_forward_projects_once_before_gather(self):
        original = self.decoder.forward
        self.assertTrue(local.enable_local_projection(self.decoder, self.draft, self.config))
        # Reloading the draft must not stack two projections.
        self.assertTrue(local.enable_local_projection(self.decoder, self.draft, self.config))
        self.assertEqual(self.decoder.forward, original)
        worker = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
        worker._projects_local_features = True
        worker.model = self.draft
        for tokens in (1, 17, 32):
            with self.subTest(tokens=tokens):
                rows = (tokens + 7) // 8
                padded = torch.arange(rows * 8 * 4).reshape(-1, 4).float()
                target = 2 * padded + 2
                expected = torch.cat([padded, target], dim=-1) @ self.weight
                packed = torch.cat([target, expected], dim=-1)
                self.draft.combine_hidden_states.reset_mock()
                with (
                    patch.object(
                        qwen3_next, "get_pp_group", return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True)
                    ),
                    patch.object(qwen3_next, "sequence_parallel_chunk", return_value=padded[:rows]),
                    patch.object(
                        qwen3_next,
                        "tensor_model_parallel_all_gather",
                        side_effect=lambda shard, dim, tail=packed[rows:]: torch.cat([shard, tail], dim=dim),
                    ) as gather,
                ):
                    hidden, features = self.decoder.forward(
                        input_ids=None, positions=torch.arange(tokens), inputs_embeds=padded[:tokens]
                    )
                torch.testing.assert_close(gather.call_args.args[0], packed[:rows])
                torch.testing.assert_close(hidden, target[:tokens])
                worker.hidden_states = torch.empty_like(hidden)
                worker._store_hidden_states(tokens, hidden, features)
                torch.testing.assert_close(worker.hidden_states, expected[:tokens])
                self.assertEqual(self.draft.combine_hidden_states.call_count, 1)

    def test_empty_features_use_target_hidden_states(self):
        hidden = torch.ones(2, 4)
        projection = local._LocalProjection(lambda states, *_: states, self.draft, 1)
        self.assertEqual(projection([], 1, hidden, None), [])
        worker = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
        worker._projects_local_features = True
        worker.hidden_states = torch.zeros_like(hidden)
        worker._store_hidden_states(2, hidden, [])
        torch.testing.assert_close(worker.hidden_states, hidden)
        self.draft.combine_hidden_states.assert_not_called()

    def test_incompatible_layout_keeps_native_collector(self):
        original = self.decoder._maybe_add_hidden_state
        for obj, field, value in (
            (self.config.model_config, "enforce_eager", False),
            (self.config.speculative_config, "draft_tensor_parallel_size", 2),
            (self.config.parallel_config, "pipeline_parallel_size", 2),
            (self.config.parallel_config, "data_parallel_size", 2),
            (self.config.parallel_config, "prefill_context_parallel_size", 2),
            (self.config.parallel_config, "decode_context_parallel_size", 2),
            (self.draft.model, "fc", None),
            (self.draft.model.fc, "input_size", 4),
            (self.draft.model.fc, "output_size", 2),
            (self.decoder, "aux_hidden_state_layers", ()),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertFalse(local.enable_local_projection(self.decoder, self.draft, self.config))
                self.assertEqual(self.decoder._maybe_add_hidden_state, original)

    def test_unsupported_target_falls_back(self):
        with patch.dict(sys.modules, {"vllm.model_executor.models.qwen3_5": None}):
            self.assertFalse(local.enable_local_projection(self.decoder, self.draft, self.config))
        target = Mock()
        target.get_language_model.side_effect = RuntimeError("unsupported decoder")
        self.assertFalse(local.enable_local_projection(target, self.draft, self.config))
