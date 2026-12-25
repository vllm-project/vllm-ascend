# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ops.fused_moe import token_dispatcher as td_mod
from vllm_ascend.ops.fused_moe import tp_moe_fused_mlp as tp_mod
from vllm_ascend.ops.triton import moe_init_routing_triton as tri_mod
from vllm_ascend.utils import is_deepseek_v41_vllm_config


class TestDSV41GuardsAndTritonRouting(unittest.TestCase):
    def test_is_deepseek_v41_vllm_config_detection(self):
        self.assertFalse(is_deepseek_v41_vllm_config(None))
        self.assertFalse(is_deepseek_v41_vllm_config(SimpleNamespace(model_config=None)))

        qwen_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="qwen3_moe"),
                hf_config=SimpleNamespace(model_type="qwen3_moe"),
            ),
            speculative_config=None,
        )
        self.assertFalse(is_deepseek_v41_vllm_config(qwen_cfg))

        dsv41_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="deepseek_v41"),
                hf_config=SimpleNamespace(model_type="deepseek_v41"),
            ),
            speculative_config=None,
        )
        self.assertTrue(is_deepseek_v41_vllm_config(dsv41_cfg))

        draft_cfg = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="dspark"), hf_config=None)
        target_cfg = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="deepseek_v41_text"), hf_config=None)
        spec_vllm_cfg = SimpleNamespace(
            model_config=draft_cfg,
            speculative_config=SimpleNamespace(draft_model_config=draft_cfg, target_model_config=target_cfg),
        )
        self.assertTrue(is_deepseek_v41_vllm_config(spec_vllm_cfg))

    def test_can_use_fast_moe_init_routing_mxfp8_guards(self):
        x_bf16 = torch.empty((4, 5120), dtype=torch.bfloat16)
        topk = torch.zeros((4, 6), dtype=torch.int32)
        self.assertTrue(
            tri_mod.can_use_fast_moe_init_routing_mxfp8(
                x_bf16,
                topk,
                scale=None,
                active_num=24,
                expert_num=384,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, 384],
                quant_mode=3,
                act_quant_type=torch.float8_e4m3fn,
            )
        )

        # Pre-quantized FP8 + scale (quant_mode=-1)
        x_fp8 = torch.empty((4, 5120), dtype=torch.float8_e4m3fn)
        x_sf = torch.empty((4, 160), dtype=torch.uint8)
        self.assertTrue(
            tri_mod.can_use_fast_moe_init_routing_mxfp8(
                x_fp8,
                topk,
                scale=x_sf,
                active_num=24,
                expert_num=384,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, 384],
                quant_mode=-1,
                act_quant_type=None,
            )
        )

        # Reject N > 512 pairs
        big_x = torch.empty((100, 5120), dtype=torch.bfloat16)
        big_topk = torch.zeros((100, 6), dtype=torch.int32)
        self.assertFalse(
            tri_mod.can_use_fast_moe_init_routing_mxfp8(
                big_x,
                big_topk,
                scale=None,
                active_num=600,
                expert_num=384,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, 384],
                quant_mode=3,
                act_quant_type=torch.float8_e4m3fn,
            )
        )

        # Reject mismatched token counts between hidden_states and topk_ids
        short_topk = torch.zeros((3, 6), dtype=torch.int32)
        self.assertFalse(
            tri_mod.can_use_fast_moe_init_routing_mxfp8(
                x_bf16,
                short_topk,
                scale=None,
                active_num=24,
                expert_num=384,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, 384],
                quant_mode=3,
                act_quant_type=torch.float8_e4m3fn,
            )
        )

        # Reject non-zero active_expert_range start (EP > 1)
        self.assertFalse(
            tri_mod.can_use_fast_moe_init_routing_mxfp8(
                x_bf16,
                topk,
                scale=None,
                active_num=24,
                expert_num=384,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[48, 96],
                quant_mode=3,
                act_quant_type=torch.float8_e4m3fn,
            )
        )

    def test_can_use_fast_moe_unpermute_guards(self):
        permuted = torch.empty((24, 5120), dtype=torch.bfloat16)
        idx = torch.arange(24, dtype=torch.int32)
        probs = torch.ones((4, 6), dtype=torch.bfloat16)
        self.assertTrue(tri_mod.can_use_fast_moe_unpermute(permuted, idx, probs))

        # Reject N > 512 pairs
        big_p = torch.empty((600, 5120), dtype=torch.bfloat16)
        big_i = torch.arange(600, dtype=torch.int32)
        big_w = torch.ones((100, 6), dtype=torch.bfloat16)
        self.assertFalse(tri_mod.can_use_fast_moe_unpermute(big_p, big_i, big_w))

        # Reject unsupported dtype
        self.assertFalse(tri_mod.can_use_fast_moe_unpermute(permuted.float(), idx, probs.float()))


class TestTpFusedMlp(unittest.TestCase):
    def test_flashinfer_op_probe_and_graceful_fallback(self):
        def stub(*_args, **_kwargs):
            return None

        with patch.object(tp_mod, "_get_flashinfer_tp_fused_mlp_op", return_value=None):
            self.assertFalse(tp_mod._has_tp_fused_mlp_op())
        with patch.object(tp_mod, "_get_flashinfer_tp_fused_mlp_op", return_value=stub):
            self.assertTrue(tp_mod._has_tp_fused_mlp_op())

    def test_run_tp_fused_mlp_single_vs_chunked_inplace_out(self):
        calls: list[tuple[int, bool, torch.Tensor]] = []

        def fake_op(
            x,
            x_sf,
            counts,
            w13,
            w13_sf,
            w2,
            w2_sf,
            inter_fp8,
            inter_sf,
            meta_buf,
            *,
            activation_clamp=10.0,
            out=None,
        ):
            self.assertEqual(counts.shape[0], w13.shape[0])
            self.assertTrue(counts.is_contiguous())
            calls.append((int(x.shape[0]), out is not None, counts.clone()))
            if out is not None:
                out.fill_(1.0)
                return out
            return torch.ones((x.shape[0], x.shape[1]), dtype=torch.bfloat16)

        fake_ws = (
            torch.empty(1, dtype=torch.uint8),
            torch.empty(1, dtype=torch.uint8),
            torch.empty(1, dtype=torch.int64),
        )

        def make_input(num_experts: int, num_rows: int, counts_vals: list[int]):
            hidden = 64
            layer = SimpleNamespace(
                _tp_fused_mlp_cfg=(num_experts, hidden, 288),
                w13_weight=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
                w13_weight_scale=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
                w2_weight=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
                w2_weight_scale=SimpleNamespace(data=torch.empty((num_experts, 1), dtype=torch.uint8)),
            )
            return SimpleNamespace(
                layer=layer,
                hidden_states=torch.empty((num_rows, hidden), dtype=torch.float8_e4m3fn),
                dynamic_scale=torch.empty((num_rows, hidden // 64, 2), dtype=torch.uint8),
                group_list=torch.tensor(counts_vals, dtype=torch.int64),
                group_list_type=1,
                swiglu_limit=10.0,
            )

        with (
            patch.object(tp_mod, "_get_flashinfer_tp_fused_mlp_op", return_value=fake_op),
            patch.object(tp_mod, "_ensure_workspace", return_value=fake_ws),
        ):
            # Single-shot for N=24576, E=384 (384 + 767 = 1151 <= 2048)
            calls.clear()
            out_single = tp_mod.run_tp_fused_mlp(make_input(384, 24576, [64] * 384))
            self.assertEqual(out_single.shape, (24576, 64))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], 24576)
            self.assertTrue(calls[0][1])

            # Chunked for N=70000 > _MAX_SINGLE_ROW_START: device-only fixed row windows
            calls.clear()
            out_chunked = tp_mod.run_tp_fused_mlp(make_input(4, 70000, [20000, 20000, 20000, 10000]))
            self.assertEqual(out_chunked.shape, (70000, 64))
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(used_out for _, used_out, _ in calls))
            self.assertEqual([n for n, _, _ in calls], [65440, 4560])
            self.assertEqual(calls[0][2].tolist(), [20000, 20000, 20000, 5440])
            self.assertEqual(calls[1][2].tolist(), [0, 0, 0, 4560])
            self.assertTrue(bool(torch.all(out_chunked == 1.0)))

            # Hot single expert > _MAX_SINGLE_ROW_START: splits cleanly across fixed windows
            calls.clear()
            out_hot = tp_mod.run_tp_fused_mlp(make_input(2, 70000, [68000, 2000]))
            self.assertEqual(out_hot.shape, (70000, 64))
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(used_out for _, used_out, _ in calls))
            self.assertEqual([n for n, _, _ in calls], [65504, 4496])
            self.assertEqual(calls[0][2].tolist(), [65504, 0])
            self.assertEqual(calls[1][2].tolist(), [2496, 2000])
            self.assertTrue(bool(torch.all(out_hot == 1.0)))

            # E=384 active-block-bound window (max_chunk_rows = (2048 - 384 + 1) * 32 = 53280)
            calls.clear()
            counts_384 = [180] * 384
            counts_384[0] += 70000 - sum(counts_384)
            out_384 = tp_mod.run_tp_fused_mlp(make_input(384, 70000, counts_384))
            self.assertEqual(out_384.shape, (70000, 64))
            self.assertEqual([n for n, _, _ in calls], [53280, 16720])
            self.assertEqual((calls[0][2] + calls[1][2]).tolist(), counts_384)
            self.assertTrue(bool(torch.all(out_384 == 1.0)))

    def test_token_dispatcher_combine_routes_to_fast_unpermute_on_dsv41_a5(self):
        td = td_mod.TokenDispatcherWithAllGather.__new__(td_mod.TokenDispatcherWithAllGather)
        td.num_experts = 384
        td.num_experts_local = 384
        td._is_dsv41 = True
        td._is_a5 = True

        permuted = torch.zeros((24, 5120), dtype=torch.bfloat16)
        idx = torch.arange(24, dtype=torch.int32)
        probs = torch.ones((4, 6), dtype=torch.bfloat16)
        meta = td_mod.MoEAllGatherCombineMetadata(
            topk_weights=probs,
            expanded_row_idx=idx,
            restore_shape=(4, 5120),
        )
        expected = torch.ones((4, 5120), dtype=torch.bfloat16)
        with patch.object(td_mod, "fast_moe_unpermute", return_value=expected) as mock_fast:
            out = td.token_combine(permuted, meta)
        self.assertIs(out, expected)
        mock_fast.assert_called_once()
