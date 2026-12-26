# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.worker.v2.spec_decode.dflash import local_features as local
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


class TestDFlashLocalFeatures(unittest.TestCase):
    def setUp(self):
        self.worker = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
        self.worker.context_kv_only = True
        self.worker.dtype = torch.float32
        self.worker._aux_staging = None
        self.weight = torch.arange(24).reshape(6, 4).float()
        self.fc = Mock(spec=local.ReplicatedLinear, input_size=6, output_size=4)
        self.worker.model = SimpleNamespace(
            model=SimpleNamespace(fc=self.fc, use_aux_hidden_state=True),
            combine_hidden_states=Mock(side_effect=lambda x: x @ self.weight),
        )

    def test_projection_matches_full_context_for_every_rank(self):
        # Different tap widths, a non-contiguous view and a padded target row.
        for size, tokens in ((2, 6), (3, 7), (8, 9), (8, 17)):
            with self.subTest(size=size, tokens=tokens):
                raw = torch.arange((tokens + 1) * 12).reshape(-1, 12).float()
                taps = [raw[:, :4:2], raw[:, 4::2]]
                expected = torch.cat(taps, dim=-1)[:tokens] @ self.weight
                rows = (tokens + size - 1) // size
                padded = torch.nn.functional.pad(expected, (0, 0, 0, size * rows - tokens))
                for rank in range(size):
                    group = SimpleNamespace(world_size=size, rank_in_group=rank, all_gather=Mock(return_value=padded))
                    self.worker.hidden_states = torch.full((tokens + 1, 4), -1.0)
                    with (
                        patch.object(local, "model_parallel_is_initialized", return_value=True),
                        patch.object(local, "get_tp_group", return_value=group),
                    ):
                        self.worker._store_hidden_states(tokens, raw, taps)
                    shard = group.all_gather.call_args.args[0]
                    torch.testing.assert_close(shard, padded.chunk(size)[rank])
                    self.assertEqual(group.all_gather.call_args.kwargs["dim"], 0)
                    torch.testing.assert_close(self.worker.hidden_states[:tokens], expected)
                    torch.testing.assert_close(self.worker.hidden_states[tokens], torch.full((4,), -1.0))

    def test_fallback_uses_upstream_projection(self):
        features = [torch.ones(5, 6)]
        group = SimpleNamespace(world_size=2, rank_in_group=0, all_gather=Mock())
        for obj, attr, setting in (
            (group, "world_size", 1),
            (group, "world_size", 8),
            (self.worker, "context_kv_only", False),
            (self.worker.model.model, "fc", None),
            (self.worker.model.model, "use_aux_hidden_state", False),
            (self.fc, "input_size", 12),
            (self.fc, "output_size", 8),
        ):
            with (
                self.subTest(attr=attr, setting=setting),
                patch.object(obj, attr, setting),
                patch.object(local, "model_parallel_is_initialized", return_value=True),
                patch.object(local, "get_tp_group", return_value=group),
            ):
                self.worker.hidden_states = torch.zeros(5, 4)
                self.worker._store_hidden_states(5, torch.zeros(5, 4), features)
                torch.testing.assert_close(self.worker.hidden_states, features[0] @ self.weight)
                group.all_gather.assert_not_called()

    def test_empty_features_and_graph_staging(self):
        target = torch.ones(4, 4)
        self.worker.hidden_states = torch.zeros_like(target)
        with patch.object(local, "get_tp_group") as group:
            self.worker._store_hidden_states(4, target, [])
            torch.testing.assert_close(self.worker.hidden_states, target)
            self.worker._aux_staging = torch.empty(2, 6)
            features = torch.arange(24).reshape(4, 6).float()
            self.worker._store_hidden_states(4, target, [features], num_graph_tokens=2)
            torch.testing.assert_close(self.worker._aux_staging, features[:2])
            torch.testing.assert_close(self.worker.hidden_states[:2], target[:2])
            torch.testing.assert_close(self.worker.hidden_states[2:], features[2:] @ self.weight)
            group.assert_not_called()
