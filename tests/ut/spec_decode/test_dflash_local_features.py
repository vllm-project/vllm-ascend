# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.worker.v2.spec_decode.dflash import local_features as local


class TestDFlashLocalFeatures(unittest.TestCase):
    def test_projection_restores_token_order_and_trims_padding(self):
        for tokens, tp in ((1, 8), (17, 8), (32, 8)):
            with self.subTest(tokens=tokens):
                rows = (tokens + tp - 1) // tp
                taps = [torch.arange(rows * tp * 4).reshape(-1, 4).float() + offset for offset in (0, 3)]
                weight = torch.arange(16).reshape(8, 2).float()
                dense = torch.cat(taps, dim=-1) @ weight
                shards = [local.LocalFeatures(t.chunk(tp)[rank] for t in taps) for rank in range(tp)]
                projected = [torch.cat(shard, dim=-1) @ weight for shard in shards]
                for rank, shard in enumerate(shards):
                    draft = SimpleNamespace(combine_hidden_states=Mock(side_effect=lambda x, w=weight: x @ w))
                    output = torch.empty(tokens, 2)

                    with patch.object(
                        local, "tensor_model_parallel_all_gather", return_value=torch.cat(projected)
                    ) as gather:
                        local.project_local_features(draft, shard, output)
                    self.assertEqual(gather.call_args.args[1], 0)
                    torch.testing.assert_close(gather.call_args.args[0], projected[rank])
                    self.assertEqual(draft.combine_hidden_states.call_args.args[0].shape, (rows, 8))
                    torch.testing.assert_close(output, dense[:tokens])

    def test_forward_gathers_only_target_hidden_states(self):
        x = torch.arange(12).reshape(3, 4).float()
        decoder = SimpleNamespace(
            start_layer=0,
            end_layer=1,
            layers=[lambda hidden_states, **_: (hidden_states + 2, hidden_states)],
            norm=lambda h, r: (h + r, None),
            _maybe_add_hidden_state=lambda states, idx, h, r: states.append(h if idx == 0 else h + r),
        )
        with (
            patch.object(local, "sequence_parallel_chunk", lambda t: t[:2]),
            patch.object(local, "tensor_model_parallel_all_gather", return_value=2 * x + 2) as gather,
        ):
            output, taps = local._local_forward(decoder, None, torch.arange(3), inputs_embeds=x)
        self.assertIsInstance(taps, local.LocalFeatures)
        torch.testing.assert_close(taps[0], x[:2])
        torch.testing.assert_close(taps[1], 2 * x[:2] + 2)
        torch.testing.assert_close(output, 2 * x + 2)
        torch.testing.assert_close(gather.call_args.args[0], 2 * x[:2] + 2)

    def test_only_compatible_decoders_use_local_features(self):
        parallel = dict(
            data_parallel_size=1,
            pipeline_parallel_size=1,
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
        for field in (None, *parallel):
            with self.subTest(field=field):
                config = SimpleNamespace(
                    parallel_config=SimpleNamespace(**(parallel if field is None else {**parallel, field: 2})),
                    speculative_config=SimpleNamespace(method="dflash", draft_tensor_parallel_size=8),
                    model_config=SimpleNamespace(enforce_eager=True),
                )
                decoder = SimpleNamespace(use_sequence_parallel=True, aux_hidden_state_layers=(1,), forward=None)
                with (
                    patch.object(local, "ReplicatedLinear", Mock),
                    patch.object(local, "_get_qwen_decoder", return_value=decoder) as resolve,
                ):
                    local.enable_local_features(Mock(), Mock(), config)
                if field is None:
                    self.assertIs(decoder.forward.__func__, local._local_forward)
                else:
                    resolve.assert_not_called()
                    self.assertIsNone(decoder.forward)
