# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("vllm.models.inkling2.configs", reason="Inkling 2 is unavailable on this vLLM release")
sconv = import_module("vllm_ascend.models.inkling2.sconv")
attention = import_module("vllm_ascend.models.inkling2.attention")
moe = import_module("vllm_ascend.models.inkling2.moe")


class TestInkling2(unittest.TestCase):
    def test_tiled_attention_keeps_absolute_positions_and_sink(self):
        generator = torch.Generator().manual_seed(13)
        q, k, v, r, projection, sink = [
            torch.randn(shape, generator=generator)
            for shape in ((5, 4, 4), (8, 2, 4), (8, 2, 4), (5, 4, 2), (2, 3), (5, 4))
        ]
        delta = torch.arange(7, 12)[:, None] - torch.arange(4, 12)
        bias = (r @ projection).bfloat16().float().transpose(0, 1).gather(-1, delta.clamp(0, 2).expand(4, -1, -1))
        scores = q.transpose(0, 1) @ k.repeat_interleave(2, 1).permute(1, 2, 0) / 2
        scores += bias.masked_fill(delta >= 3, 0)
        for local in (True, False):
            with self.subTest(local=local), patch.object(attention, "_MAX_SCORE_ELEMENTS", 64):
                layer = SimpleNamespace(is_local=local, cfg={"sliding_window_size": 4})
                masked = scores.masked_fill(delta < 0, -torch.inf)
                if local:
                    masked.masked_fill_(delta >= 4, -torch.inf)
                probs = torch.cat((masked, sink.T.unsqueeze(-1)), -1).softmax(-1)[:, :, :-1]
                expected = (probs @ v.repeat_interleave(2, 1).transpose(0, 1)).transpose(0, 1)
                actual = attention.AscendInkling2Attention._attend(layer, q, k, v, r, projection, sink, offset=7)
                torch.testing.assert_close(actual, expected)

    def test_evicted_attention_pages_are_independent_of_conv_history(self):
        key = torch.arange(8).view(4, 2, 1, 1)
        owner = SimpleNamespace(
            kv_cache=(key, key + 10), impl=SimpleNamespace(use_bnsd_kv_cache=False), sliding_window=3
        )
        md = SimpleNamespace(block_tables=torch.tensor([[99, 99, 2, 0]]), slot_mapping=torch.tensor([0]))
        state = SimpleNamespace(
            cache_block_size=2,
            sliding_window=4,
            kv_cache=torch.arange(32).view(4, 1, 2, 4),
            stream_ranges=[(i, 1) for i in range(4)],
            num_kv_heads=1,
        )
        conv_md = SimpleNamespace(block_table=torch.tensor([[99, 1, 3, 2]]), slot_mapping=torch.tensor([4]))
        indices = sconv.request_write_indices([md.slot_mapping, conv_md.slot_mapping], 0, 1)
        reads = sconv.request_read_indices(0, 6)
        cache = sconv.SplitVisitCache(owner, md, state, conv_md, reads, indices, offset=6)
        self.assertIs(reads(md.block_tables, 2, 4), reads(md.block_tables, 2, 4))
        self.assertEqual(cache["key"].flatten().tolist(), [4, 5])
        self.assertEqual(cache["value"].flatten().tolist(), [14, 15])
        self.assertEqual(cache["attn.k_sconv"].flatten().tolist(), [12, 24, 28])

    def test_write_indices_preserve_per_group_slots_and_skip_padding(self):
        kv = torch.tensor([99, 2, -1, 5, 99])
        conv = torch.tensor([99, -1, 6, 0, 99])
        empty = torch.full_like(kv, -1)
        indices = sconv.request_write_indices([kv, conv, kv, empty], 1, 4)
        self.assertIs(indices(kv, 2), indices(kv, 2))
        for mapping, rows, slots in ((kv, [0, 2], [2, 5]), (conv, [1, 2], [6, 0]), (empty, [], [])):
            for size in (2, 4):
                active, blocks, offsets = indices(mapping, size)
                self.assertEqual(active.tolist(), rows)
                self.assertEqual(blocks.tolist(), [slot // size for slot in slots])
                self.assertEqual(offsets.tolist(), [slot % size for slot in slots])
        other = sconv.request_write_indices([kv], 0, 1)
        self.assertEqual(other(kv, 2)[1].tolist(), [49])

    def test_moe_run_experts_fused_activation_and_aicore_routing(self):
        from vllm_ascend.quantization.methods.base import QuantType
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

        generator = torch.Generator().manual_seed(17)
        num_tokens, top_k, num_experts, hidden, inter = 5, 2, 4, 8, 16
        x = torch.randn((num_tokens, hidden), generator=generator, dtype=torch.bfloat16)
        ids = torch.tensor([[3, 0], [1, 3], [0, 2], [2, 1], [3, 2]], dtype=torch.int64)
        gamma = torch.rand((num_tokens, top_k), generator=generator, dtype=torch.float32) * 8.0
        w13 = torch.randn((num_experts, hidden, 2 * inter), generator=generator, dtype=torch.bfloat16) * 0.25
        w2 = torch.randn((num_experts, inter, hidden), generator=generator, dtype=torch.bfloat16) * 0.25

        def _gmm(inp, weight, group_list, scale=None):
            ends = group_list.tolist()
            out = torch.empty((inp.shape[0], weight.shape[2]), dtype=torch.bfloat16)
            prev = 0
            for e, end in enumerate(ends):
                if end > prev:
                    xf = inp[prev:end].float()
                    if scale is not None:
                        xf = xf * scale[prev:end].float().unsqueeze(-1)
                    out[prev:end] = (xf @ weight[e].float()).bfloat16()
                prev = end
            return out

        # Reference matching the original unfused path
        flat = ids.flatten()
        order = flat.argsort()
        rows = order // top_k
        counts = flat.new_zeros(num_experts)
        counts.scatter_add_(0, flat, torch.ones_like(flat))
        gl = counts.cumsum(0)
        ref_gmm1 = _gmm(x[rows], w13, gl)
        gate, up = ref_gmm1.float().chunk(2, -1)
        ref_val = 4.0 * (gate / 4.0).tanh() * gate.sigmoid()
        ref_val = ref_val * 25.0 * (up / 25.0).tanh() * gamma.flatten()[order, None]
        ref_out = _gmm(ref_val.bfloat16(), w2, gl)[order.argsort()].reshape(num_tokens, top_k, -1).float().sum(1)
        ref_bf16 = ref_out.bfloat16()

        class _FakeUnquantScheme:
            quant_type = QuantType.NONE
            act_quant_calls = 0

            def get_mlp_weights(self, layer):
                return w13, w2

            def apply_gmm1(self, group):
                return _gmm(group.hidden_states, group.weights.w1, group.group_list)

            def apply_act_quant(self, group, hidden_states):
                self.act_quant_calls += 1
                return hidden_states, None

            def apply_gmm2(self, group, q, s):
                return _gmm(q, group.weights.w2, group.group_list, s)

        class _FakeW8A8Scheme(AscendW8A8DynamicFusedMoEMethod):
            act_quant_type = torch.int8
            act_quant_calls = 0
            last_q_dtype: torch.dtype | None = None
            last_s_shape: tuple[int, ...] = ()

            def __init__(self):
                pass

            def get_mlp_weights(self, layer):
                return w13, w2

            def apply_gmm1(self, group):
                return _gmm(group.hidden_states, group.weights.w1, group.group_list)

            def apply_act_quant(self, group, hidden_states):
                self.act_quant_calls += 1
                return hidden_states, None

            def apply_gmm2(self, group, q, s):
                self.last_q_dtype = q.dtype
                self.last_s_shape = tuple(s.shape)
                return _gmm(q, group.weights.w2, group.group_list, s)

        class _FakeW8A8FP8Scheme(AscendW8A8DynamicFusedMoEMethod):
            act_quant_type = torch.float8_e4m3fn
            act_quant_calls = 0
            last_act_dtype: torch.dtype | None = None

            def __init__(self):
                pass

            def get_mlp_weights(self, layer):
                return w13, w2

            def apply_gmm1(self, group):
                return _gmm(group.hidden_states, group.weights.w1, group.group_list).float()

            def apply_act_quant(self, group, hidden_states):
                self.act_quant_calls += 1
                self.last_act_dtype = hidden_states.dtype
                return hidden_states, None

            def apply_gmm2(self, group, q, s):
                return _gmm(q, group.weights.w2, group.group_list, s)

        for scheme, expect_act_quant_calls in (
            (_FakeUnquantScheme(), 1),
            (_FakeW8A8Scheme(), 0),
            (_FakeW8A8FP8Scheme(), 1),
        ):
            layer = SimpleNamespace(
                scheme=scheme,
                layer=SimpleNamespace(),
                count=num_experts,
                gate_cap=4.0,
                up_cap=25.0,
            )
            with patch.object(moe, "tensor_model_parallel_all_reduce", side_effect=lambda t: t):
                actual = moe.AscendInkling2MoE.run_experts(layer, x, ids, gamma)
            self.assertEqual(scheme.act_quant_calls, expect_act_quant_calls)
            if isinstance(scheme, _FakeW8A8Scheme):
                self.assertEqual(scheme.last_q_dtype, torch.int8)
                self.assertEqual(scheme.last_s_shape, (num_tokens * top_k,))
                cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref_bf16.float().flatten(), dim=0)
                self.assertGreater(cos.item(), 0.999)
            else:
                if isinstance(scheme, _FakeW8A8FP8Scheme):
                    self.assertEqual(scheme.last_act_dtype, torch.bfloat16)
                torch.testing.assert_close(actual, ref_bf16, rtol=1e-2, atol=1e-2)

    def test_unpack_inkling2_experts_online_w8a8(self):
        from vllm.models.inkling2.quant_config import Inkling2QuantConfig

        quant_cfg = Inkling2QuantConfig(
            {
                "model": {
                    "parameter_groups": [
                        {"compute_dtype": "nvfp4", "tensors": ["model.llm.layers.0.mlp.experts.w13_weight"]},
                        {"compute_dtype": "mxfp8", "tensors": ["model.llm.layers.1.mlp.experts.w13_weight"]},
                    ]
                }
            }
        )
        num_experts, inter, hidden = 2, 4, 8
        generator = torch.Generator().manual_seed(23)
        dense_w13 = torch.randn((num_experts, 2 * inter, hidden), generator=generator, dtype=torch.bfloat16)
        dense_w2 = torch.randn((num_experts, hidden, inter), generator=generator, dtype=torch.bfloat16)

        weights_in = [
            ("layers.0.mlp.experts.w13_weight", torch.zeros((num_experts, 2 * inter, hidden // 2), dtype=torch.uint8)),
            ("layers.0.mlp.experts.w13_weight_scale", torch.ones((num_experts, 2 * inter, 1), dtype=torch.uint8)),
            ("layers.0.mlp.experts.w13_weight_amax", torch.ones((num_experts,), dtype=torch.float32)),
            ("layers.0.mlp.experts.w13_weight_outer_scale_denominator", torch.tensor(1.0)),
            ("layers.1.mlp.experts.w2_weight", torch.zeros((num_experts, hidden, inter), dtype=torch.uint8)),
            ("layers.1.mlp.experts.w2_weight_scale", torch.ones((num_experts, hidden, 1), dtype=torch.uint8)),
            ("layers.0.mlp_norm.weight", torch.ones((hidden,), dtype=torch.bfloat16)),
        ]
        nvfp4_iter = iter(dense_w13)
        mxfp8_iter = iter(dense_w2)
        with (
            patch.object(moe, "dequantize_to_dtype", side_effect=lambda *args, **kwargs: next(nvfp4_iter)),
            patch.object(moe, "dequant_mxfp8_to_bf16", side_effect=lambda *args, **kwargs: next(mxfp8_iter)),
        ):
            emitted = dict(moe.unpack_inkling2_experts(weights_in, quant_cfg, num_experts, online_w8a8=True))

        self.assertIn("layers.0.mlp_norm.weight", emitted)
        for i in range(num_experts):
            for proj, ref_slice in (("gate_proj", dense_w13[i, ::2]), ("up_proj", dense_w13[i, 1::2])):
                p = f"layers.0.mlp.experts.{i}.{proj}"
                q, s, o = emitted[f"{p}.weight"], emitted[f"{p}.weight_scale"], emitted[f"{p}.weight_offset"]
                self.assertEqual(q.dtype, torch.int8)
                self.assertEqual(tuple(q.shape), (inter, hidden))
                self.assertEqual(s.dtype, torch.bfloat16)
                self.assertEqual(tuple(s.shape), (inter, 1))
                self.assertTrue((o == 0).all())
                cos = torch.nn.functional.cosine_similarity(
                    (q.float() * s.float()).flatten(), ref_slice.float().flatten(), dim=0
                )
                self.assertGreater(cos.item(), 0.9999)

            p2 = f"layers.1.mlp.experts.{i}.down_proj"
            q2, s2, o2 = emitted[f"{p2}.weight"], emitted[f"{p2}.weight_scale"], emitted[f"{p2}.weight_offset"]
            self.assertEqual(q2.dtype, torch.int8)
            self.assertEqual(tuple(q2.shape), (hidden, inter))
            self.assertEqual(tuple(s2.shape), (hidden, 1))
            self.assertTrue((o2 == 0).all())
            cos2 = torch.nn.functional.cosine_similarity(
                (q2.float() * s2.float()).flatten(), dense_w2[i].float().flatten(), dim=0
            )
            self.assertGreater(cos2.item(), 0.9999)

    def test_online_w8a8_moe_init_and_load_weights_accounting(self):
        from torch import nn
        from vllm.models.inkling2.quant_config import Inkling2QuantConfig

        model_mod = import_module("vllm_ascend.models.inkling2.model")
        quant_cfg = Inkling2QuantConfig(
            {
                "model": {
                    "parameter_groups": [
                        {"compute_dtype": "nvfp4", "tensors": ["model.llm.layers.0.mlp.experts.w13_weight"]},
                    ]
                }
            }
        )
        num_experts, inter, hidden = 2, 4, 8

        class _FakeRoutedLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.local_num_experts = num_experts
                self.global_num_experts = num_experts
                self.w13_weight = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden, dtype=torch.int8), False)
                self.w13_weight_scale = nn.Parameter(
                    torch.empty(num_experts, 2 * inter, 1, dtype=torch.bfloat16), False
                )
                self.w13_weight_offset = nn.Parameter(
                    torch.empty(num_experts, 2 * inter, 1, dtype=torch.bfloat16), False
                )
                self.w2_weight = nn.Parameter(torch.empty(num_experts, hidden, inter, dtype=torch.int8), False)
                self.w2_weight_scale = nn.Parameter(torch.empty(num_experts, hidden, 1, dtype=torch.bfloat16), False)
                self.w2_weight_offset = nn.Parameter(torch.empty(num_experts, hidden, 1, dtype=torch.bfloat16), False)
                self.quant_method = SimpleNamespace(quant_method=object.__new__(moe.AscendW8A8DynamicFusedMoEMethod))

            def load_weights(self, shards):
                for key, _ in shards:
                    _, proj, suffix = key.split(".")
                    prefix = "w13_" if proj in ("gate_proj", "up_proj") else "w2_"
                    yield f"{prefix}{suffix}"

        captured_qcfg = []

        class _FakeFactory:
            def __init__(self, **kwargs):
                captured_qcfg.append(kwargs["quant_config"])
                self.routed_experts = _FakeRoutedLayer()

        cfg = {
            "n_routed_experts": num_experts,
            "num_experts_per_tok": 2,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "route_scale": 8.0,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
        }
        with (
            patch.object(moe, "get_ascend_config", return_value=SimpleNamespace(inkling2_online_w8a8_moe=True)),
            patch.object(moe, "FusedMoEFactory", _FakeFactory),
        ):
            moe_mod = moe.AscendInkling2MoE(cfg, quant_cfg, 0)
            self.assertIsInstance(captured_qcfg[0], moe._OnlineW8A8DynamicMoEQuantConfig)
            self.assertIsInstance(moe_mod.scheme, moe.AscendW8A8DynamicFusedMoEMethod)
            self.assertIsNone(captured_qcfg[0].get_quant_method(nn.Linear(4, 4), "other"))

            wrapper = object.__new__(model_mod.AscendInkling2ForConditionalGeneration)
            nn.Module.__init__(wrapper)
            wrapper.quant_config = quant_cfg
            wrapper.model = nn.Module()
            wrapper.model.cfg = cfg
            wrapper.model.common = {}
            decoder = nn.Module()
            decoder.mlp = moe_mod
            decoder.weights = {}
            wrapper.model.layers = nn.ModuleList([decoder])

            dense_w13 = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16)
            dense_w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16)
            stream = [
                (
                    "model.llm.layers.0.mlp.experts.w13_weight",
                    torch.zeros((num_experts, 2 * inter, hidden // 2), dtype=torch.uint8),
                ),
                (
                    "model.llm.layers.0.mlp.experts.w13_weight_scale",
                    torch.ones((num_experts, 2 * inter, 1), dtype=torch.uint8),
                ),
                ("model.llm.layers.0.mlp.experts.w13_weight_amax", torch.ones((num_experts,), dtype=torch.float32)),
                ("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", torch.tensor(1.0)),
                (
                    "model.llm.layers.0.mlp.experts.w2_weight",
                    torch.zeros((num_experts, hidden, inter // 2), dtype=torch.uint8),
                ),
                (
                    "model.llm.layers.0.mlp.experts.w2_weight_scale",
                    torch.ones((num_experts, hidden, 1), dtype=torch.uint8),
                ),
                ("model.llm.layers.0.mlp.experts.w2_weight_amax", torch.ones((num_experts,), dtype=torch.float32)),
                ("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", torch.tensor(1.0)),
            ]
            w_iter = iter([*dense_w13, *dense_w2])
            with (
                patch.object(model_mod, "get_tp_group", return_value=SimpleNamespace(world_size=1, rank_in_group=0)),
                patch.object(moe, "dequantize_to_dtype", side_effect=lambda *args, **kwargs: next(w_iter)),
            ):
                loaded = wrapper.load_weights(stream)
            self.assertEqual(len(loaded), 6)
