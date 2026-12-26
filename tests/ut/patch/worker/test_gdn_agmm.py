# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import gdn, gdn_agmm
from vllm_ascend.ops import agmm
from vllm_ascend.patch.worker import gdn_agmm as adapter


class _Attention(torch.nn.Module):
    forward = gdn.AscendGatedDeltaNetAttention.forward

    def __init__(self, size):
        super().__init__()
        self.prefix = "gdn"
        self.tp_size = size
        self.key_dim = self.value_dim = self.num_v_heads = size
        self.head_v_dim = 1
        self.gqa_interleaved_layout = False
        self.out_proj = Mock(reduce_results=False, return_value=(torch.ones(4, 3), None))
        self.in_proj_qkvz = Mock(weight=torch.arange(12).reshape(4, 3).float())
        self.out_proj.pcp_group = None
        self.in_proj_ba = Mock(return_value=(torch.ones(4, 2), None))

    def _split_ba_for_tp(self, ba):
        return ba.chunk(2, dim=-1)


class _Decoder(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.use_attn_reduce_scatter_for_moe = True
        self.layer_scale = False
        self.linear_attn = _Attention(size)
        self.input_layernorm = lambda x: x + 1
        self.post_attention_layernorm = lambda x, r: (x + r, r)
        self.mlp = Mock(is_sequence_parallel=True, side_effect=lambda x, **kw: x * 2)

    def forward(self, hidden_states, residual, positions=None, **kwargs):
        return hidden_states, residual


class TestGdnAgmm(unittest.TestCase):
    def setUp(self):
        self.config = NS(
            parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
            model_config=NS(enforce_eager=True),
            lora_config=None,
        )
        self.group = Mock(world_size=2, rank_in_group=0)
        self.op = Mock()
        for cm in (
            patch.object(gdn_agmm, "is_950", return_value=True),
            patch.object(gdn, "get_forward_context", return_value=NS(attn_metadata={})),
            patch.object(agmm, "supports_agmm_with_input", return_value=True),
            patch.object(agmm, "all_gather_matmul_with_input", self.op),
        ):
            cm.start()
            self.addCleanup(cm.stop)

    def test_missing_collective_keeps_the_native_decoder(self):
        decoder = _Decoder(4)
        with patch.object(agmm, "supports_agmm_with_input", return_value=False) as supported:
            adapter.install_gdn_agmm(decoder, self.config)
        supported.assert_called_once_with(4)
        self.assertNotIn("forward", vars(decoder))
        self.op.assert_not_called()

    def test_ineligible_layouts_preserve_original_dispatch(self):
        decoder = _Decoder(2)
        original = decoder.forward
        for obj, field, value in (
            (decoder, "layer_scale", True),
            (decoder, "use_attn_reduce_scatter_for_moe", False),
            (self.config.model_config, "enforce_eager", False),
            (self.config, "lora_config", object()),
            (decoder.linear_attn, "gqa_interleaved_layout", True),
            (decoder.linear_attn.out_proj, "reduce_results", True),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                adapter.install_gdn_agmm(decoder, self.config)
                self.assertEqual(decoder.forward, original)
        adapter.install_gdn_agmm(decoder, self.config)
        x = torch.ones(2, 3)
        with patch.object(gdn_agmm, "select_group", return_value=None):
            self.assertIs(decoder(x, None, torch.arange(3))[0], x)
        self.op.assert_not_called()

    def test_binding_is_local_and_preserves_an_existing_override(self):
        decoder, other = _Decoder(2), _Decoder(2)
        adapter.install_gdn_agmm(decoder, self.config)
        bound = decoder.forward
        self.assertNotIn("forward", vars(other))
        with patch.object(other, "forward", return_value="custom") as custom:
            for instance in (decoder, other):
                adapter.install_gdn_agmm(instance, self.config)
            self.assertIs(decoder.forward, bound)
            self.assertIs(other.forward, custom)
            self.assertEqual(other(None, None), "custom")

    def test_collective_failure_does_not_retry_the_original_forward(self):
        decoder = _Decoder(2)
        adapter.install_gdn_agmm(decoder, self.config)
        self.op.side_effect = RuntimeError("collective failed")
        with (
            patch.object(gdn_agmm, "select_group", return_value=self.group),
            patch.object(_Decoder, "forward") as fallback,
            self.assertRaisesRegex(RuntimeError, "collective failed"),
        ):
            decoder(torch.ones(2, 3), None, torch.arange(4))
        self.op.assert_called_once()
        fallback.assert_not_called()

    def test_projection_and_gathered_rows_are_consumed_once(self):
        decoder = _Decoder(2)
        layer = decoder.linear_attn
        original = layer.forward
        adapter.install_gdn_agmm(decoder, self.config)
        x = torch.arange(6).reshape(2, 3).float()
        full = torch.cat((x + 1, x + 10))
        projected = full @ layer.in_proj_qkvz.weight.t()
        self.op.return_value = (projected, full)
        with (
            patch.object(gdn_agmm, "select_group", return_value=self.group),
            patch.object(adapter, "sp_reduce_scatter", side_effect=lambda y: y[:2]) as scatter,
            patch.object(gdn, "supports_gdn_prepare", return_value=False),
            patch.object(torch.ops.vllm, "qwen_gdn_attention_core_norm_with_output", create=True) as core,
        ):
            out, residual = decoder(x, None, torch.arange(4))
        torch.testing.assert_close(out, (x + 1) * 2)
        torch.testing.assert_close(residual, x)
        self.op.assert_called_once()
        torch.testing.assert_close(self.op.call_args.args[0], x + 1)
        torch.testing.assert_close(self.op.call_args.args[1], layer.in_proj_qkvz.weight.t())
        self.assertIs(self.op.call_args.args[2], self.group)
        layer.in_proj_qkvz.assert_not_called()
        layer.in_proj_ba.assert_called_once()
        torch.testing.assert_close(layer.in_proj_ba.call_args.args[0], full)
        torch.testing.assert_close(core.call_args.args[0], projected[:, :3])
        torch.testing.assert_close(core.call_args.args[3].flatten(), projected[:, 3])
        scatter.assert_called_once()
        self.assertEqual(layer.forward, original)
