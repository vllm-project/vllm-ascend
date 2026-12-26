# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention import gdn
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
        self.in_proj_qkvz = Mock(
            quant_method=Mock(spec=adapter.UnquantizedLinearMethod),
            bias=None,
            tp_size=size,
            tp_rank=0,
            output_size_per_partition=4,
            weight=torch.arange(12).reshape(4, 3).float(),
            gather_output=False,
            disable_tp=False,
            out_dtype=None,
            custom_op=None,
            _forward_hooks={},
            _forward_pre_hooks={},
        )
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
        self.meta = NS(num_prefills=1, num_decodes=0, num_spec_decodes=0)
        context = NS(attn_metadata={"gdn": self.meta})
        self.group = Mock(world_size=2, rank_in_group=0)
        self.op = Mock()
        for cm in (
            patch.object(adapter, "is_950", return_value=True),
            patch.object(adapter, "get_tp_group", return_value=self.group),
            patch.object(adapter, "is_forward_context_available", return_value=True),
            patch.object(adapter, "get_forward_context", return_value=context),
            patch.object(gdn, "get_forward_context", return_value=context),
            patch.object(adapter.envs, "HCCL_ALGO", ""),
            patch.object(agmm, "supports_agmm_with_input", return_value=True),
            patch.object(agmm, "all_gather_matmul_with_input", self.op),
        ):
            cm.start()
            self.addCleanup(cm.stop)

    @torch.no_grad()
    def test_dispatch_uses_active_group_and_local_dimensions(self):
        device = NS(type="npu")
        for size, width in ((2, 4096), (4, 3072), (8, 2048)):
            with self.subTest(size=size, width=width):
                layer = _Attention(size)
                self.group.world_size = size
                shard = NS(shape=(2048, width), ndim=2, dtype=torch.bfloat16, device=device)
                layer.in_proj_qkvz.weight = Mock(
                    dtype=shard.dtype, device=device, shape=(4, width), is_contiguous=Mock(return_value=True)
                )
                rows = 2048 * size
                self.assertTrue(adapter._can_fuse(layer, shard, rows, self.group))
                for attr in ("num_decodes", "num_spec_decodes"):
                    with patch.object(self.meta, attr, 1):
                        self.assertFalse(adapter._can_fuse(layer, shard, rows, self.group))
                with patch.object(self.group, "rank_in_group", 1):
                    self.assertFalse(adapter._can_fuse(layer, shard, rows, self.group))
                with patch.object(layer.in_proj_qkvz, "quant_method", object()):
                    self.assertFalse(adapter._can_fuse(layer, shard, rows, self.group))
                with layer.register_forward_hook(lambda *args: None):
                    self.assertFalse(adapter._can_fuse(layer, shard, rows, self.group))
                for count in (1, rows - 1, rows + 1):
                    self.assertFalse(adapter._can_fuse(layer, shard, count, self.group))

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
            (adapter.envs, "HCCL_ALGO", "sole{example}"),
            (decoder.linear_attn, "gqa_interleaved_layout", True),
            (decoder.linear_attn.out_proj, "reduce_results", True),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                adapter.install_gdn_agmm(decoder, self.config)
                self.assertEqual(decoder.forward, original)
        adapter.install_gdn_agmm(decoder, self.config)
        x = torch.ones(2, 3)
        self.assertIs(decoder(x, None, torch.arange(3))[0], x)
        self.op.assert_not_called()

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
            patch.object(adapter, "_can_fuse", return_value=True),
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
