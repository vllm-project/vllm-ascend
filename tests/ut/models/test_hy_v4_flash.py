# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.hy_v4_flash.common.model")

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.extract_hidden_states import basic_cache
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM

from vllm_ascend.models.hy_v4_flash import attention
from vllm_ascend.models.hy_v4_flash.engram import FlashNgramHashState
from vllm_ascend.models.hy_v4_flash.model import (
    AscendHYV4FlashForCausalLM,
    AscendHYV4FlashVLForConditionalGeneration,
    preserve_expert_clamp,
    validate_runtime,
)
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.hy_v4_flash import gated_engram_update, gather_cache, hash_ngrams, lookup_norm, sparse_mla
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.quantization.methods.registry import get_scheme_class


class _TupleLinear(nn.Linear):
    def forward(self, value):
        return super().forward(value), None


class TestHYV4Flash(unittest.TestCase):
    def setUp(self):
        self.ascend = SimpleNamespace(enable_fused_mc2=0, multistream_overlap_shared_expert=False)
        for target in ("vllm_ascend.models.hy_v4_flash.model", "vllm_ascend.ops.fused_moe.moe_mlp"):
            mocked = patch(f"{target}.get_ascend_config", return_value=self.ascend)
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_attention_rejects_unimplemented_geometry_before_allocation(self):
        for changed in ({"kv_lora_rank": 128}, {"gated_mla": False}, {"full_nope": True}):
            fields = dict(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                swa_qk_rope_head_dim=64,
                learnable_sink=True,
                gated_mla=True,
                gating_type="elementwise",
                gate_lora_rank=None,
                o_lora_rank=None,
                gate_groups=1,
                o_groups=1,
                full_nope=False,
                qk_norm=True,
            )
            fields.update(changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                attention.AscendHYV4FlashAttention(None, SimpleNamespace(**fields), 0, "model.layers.0.self_attn")

    def test_hashes_match_integer_reference_and_chunked_prefill(self):
        config = SimpleNamespace(
            engram_layer_ids=[1, 2],
            engram_max_ngram_size=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=4,
            engram_pad_id=31,
            vocab_size=32,
            engram_seed=1024,
            engram_layer_head_vocab_sizes={"1": [[11, 13], [17, 19]], "2": [[23, 29], [31, 37]]},
        )
        state = FlashNgramHashState(config, dummy=True)
        ids = torch.tensor([2, 3, 4, 5, 6, 31, 7])
        full = hash_ngrams(ids, torch.tensor([-1, -1]), state)
        expected = torch.empty_like(full)
        for layer in range(2):
            for token in range(len(ids)):
                rolling = 0
                for shift in range(3):
                    value = int(ids[token - shift]) if token >= shift else state.pad_id
                    rolling ^= value * int(state.multipliers[layer, shift]) & ((1 << 64) - 1)
                    if shift:
                        signed = rolling if rolling < 1 << 63 else rolling - (1 << 64)
                        for head in range(2):
                            col = (shift - 1) * 2 + head
                            expected[layer, token, col] = signed % int(state.primes[layer, col]) + int(
                                state.offsets[layer, col]
                            )
        expected[:, ids == 31] = -1
        torch.testing.assert_close(full, expected, rtol=0, atol=0)
        for boundary in (1, 2, 5):
            with self.subTest(boundary=boundary):
                history = torch.nn.functional.pad(ids[:boundary].flip(0)[:2], (0, max(0, 2 - boundary)), value=-1)
                chunk = hash_ngrams(ids[boundary:], history, state)
                torch.testing.assert_close(chunk, full[:, boundary:], rtol=0, atol=0)

    def test_lookup_masks_other_tp_shards_and_applies_row_scales(self):
        gamma = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        hashes = torch.tensor([[10, 11], [-1, 99]])
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                table = torch.tensor([[2.0, 4.0], [8.0, 16.0]]).to(dtype)
                scales = torch.tensor([0.5, 2.0]) if dtype == torch.float8_e4m3fn else None
                rows = table.float().view(1, 2, 2)
                if scales is not None:
                    rows = rows * scales[None, :, None]
                expected = torch.nn.functional.rms_norm(rows, (2,), eps=torch.finfo(torch.float32).eps) * gamma
                actual = lookup_norm(table, scales, hashes, 10, 12, gamma, torch.bfloat16)
                torch.testing.assert_close(actual[0], expected.bfloat16().flatten())
                self.assertTrue(actual[1].eq(0).all())

    def test_engram_keeps_dead_tokens_and_per_channel_scales(self):
        hidden = torch.ones(2, 2, 4, dtype=torch.bfloat16)
        layer = SimpleNamespace(
            hc_mult=2,
            hidden_size=4,
            key_norm_weight=torch.ones(2, 4),
            query_norm_weight=torch.ones(2, 4),
            unified_pre_gamma=torch.ones(4),
            hc_scale_weight=torch.tensor([[0.0] * 4, [1.0] * 4]),
        )
        projections = torch.zeros(2, 12, dtype=torch.bfloat16)
        projections[:, -4:] = 1
        hashes = torch.tensor([[0, 1], [-1, -1]])
        actual = gated_engram_update(hidden, projections, hashes, layer)
        torch.testing.assert_close(actual[0, 0], torch.full((4,), 1.5, dtype=torch.bfloat16))
        torch.testing.assert_close(actual[0, 1], torch.full((4,), 2.5, dtype=torch.bfloat16))
        torch.testing.assert_close(actual[1], hidden[1])

    def test_paged_reads_follow_logical_order(self):
        cache = torch.arange(5 * 2 * 3).view(5, 1, 2, 3)
        actual = gather_cache(cache, torch.tensor([3, 1]), 3)
        torch.testing.assert_close(actual, torch.stack((cache[3, 0, 0], cache[3, 0, 1], cache[1, 0, 0])))
        self.assertEqual(gather_cache(cache, torch.tensor([3, 1]), 0).shape, (0, 3))

    def test_attention_sink_does_not_add_a_value_and_padding_is_masked(self):
        output = sparse_mla(
            torch.zeros(1, 1, 1),
            torch.tensor([[7.0], [100.0]]),
            torch.tensor([[0, -1]]),
            torch.zeros(1),
            1.0,
            torch.ones(1, 1, 1),
            1,
        )
        torch.testing.assert_close(output, torch.tensor([[3.5]]))

    def test_indexpool_keeps_completed_groups_and_the_causal_tail(self):
        pool = attention.FlashIndexPool.__new__(attention.FlashIndexPool)
        nn.Module.__init__(pool)
        pool.ratio, pool.budget, pool.heads, pool.rope_dim = 4, 1, 1, 0
        pool.rope_parameters, pool.eps = {}, 1e-5
        pool.key_projection = nn.Linear(128, 256, bias=False)
        pool.query_projection = _TupleLinear(128, 128, bias=False)
        pool.head_weight_projection = _TupleLinear(1, 1, bias=False)
        pool.key_norm = nn.RMSNorm(128, eps=pool.eps)
        pool.intra_group_ape = nn.Parameter(torch.zeros(4, 128))
        with torch.no_grad():
            pool.key_projection.weight.copy_(torch.cat((torch.eye(128), torch.zeros(128, 128))))
            pool.query_projection.weight.copy_(torch.eye(128))
            pool.head_weight_projection.weight.fill_(1)
        keys = torch.cat((torch.ones(4, 128), -torch.ones(4, 128), torch.ones(1, 128)))
        for length, position, expected in (
            (1, 0, [0, -1, -1, -1, -1, -1, -1, -1]),
            (3, 2, [0, 1, 2, -1, -1, -1, -1, -1]),
            (5, 4, [0, 1, 2, 3, 4, -1, -1, -1]),
            (9, 8, [0, 1, 2, 3, 8, -1, -1, -1]),
        ):
            with self.subTest(length=length):
                actual = pool.select(torch.ones(1, 1), torch.ones(1, 128), torch.tensor([position]), keys[:length])
                self.assertEqual(actual[0].tolist(), expected)

    def test_batched_attention_matches_each_request_with_cached_prefix(self):
        torch.manual_seed(1024)
        layer = attention.AscendHYV4FlashAttention.__new__(attention.AscendHYV4FlashAttention)
        nn.Module.__init__(layer)
        layer.heads, layer.nope_dim, layer.rope_dim, layer.latent_dim = 1, 2, 0, 128
        layer.q_rank, layer.value_dim, layer.window, layer.scale = 2, 2, 3, 2**-0.5
        layer.fused_qkv_a_proj, layer.q_b_proj = _TupleLinear(3, 130, bias=False), _TupleLinear(2, 2, bias=False)
        layer.kv_b_proj, layer.linear_gate, layer.o_proj = (
            nn.Linear(128, 4, bias=False),
            _TupleLinear(3, 2, bias=False),
            _TupleLinear(2, 3, bias=False),
        )
        layer.q_a_layernorm = layer.kv_a_layernorm = nn.Identity()
        layer.rotary_emb = lambda positions, query, key: (query, key)
        layer.indexer, layer.post_proj_norm = None, None
        layer.learnable_sink_param = nn.Parameter(torch.zeros(1))

        class Cache(nn.Module):
            layer_name = "test.attn"

            def forward(self, rows):
                basic_cache(rows, self.kv_cache, self.slots)

        cache = Cache()
        cache.kv_cache = torch.randn(5, 1, 2, 256)
        cache.slots = torch.tensor([6, 4, 5])
        layer.mla_attn = cache
        meta = SimpleNamespace(
            num_actual_tokens=3,
            num_reqs=2,
            query_start_loc_cpu=torch.tensor([0, 1, 3]),
            seq_lens_cpu=torch.tensor([3, 2]),
            block_table_tensor=torch.tensor([[1, 3], [2, 4]]),
        )
        hidden = torch.randn(3, 3)
        with patch.object(
            attention, "get_forward_context", return_value=SimpleNamespace(attn_metadata={cache.layer_name: meta})
        ):
            batched = layer(torch.tensor([2, 0, 1]), hidden)
            expected = []
            for request, (begin, end) in enumerate(((0, 1), (1, 3))):
                cache.slots = torch.tensor([6, 4, 5])[begin:end]
                single = SimpleNamespace(
                    num_actual_tokens=end - begin,
                    num_reqs=1,
                    query_start_loc_cpu=torch.tensor([0, end - begin]),
                    seq_lens_cpu=meta.seq_lens_cpu[request : request + 1],
                    block_table_tensor=meta.block_table_tensor[request : request + 1],
                )
                with patch.object(
                    attention,
                    "get_forward_context",
                    return_value=SimpleNamespace(attn_metadata={cache.layer_name: single}),
                ):
                    expected.append(layer(torch.tensor([2, 0, 1])[begin:end], hidden[begin:end]))
        torch.testing.assert_close(batched, torch.cat(expected))
        self.assertGreater(batched.abs().sum().item(), 0)

    def test_fp8_scale_alias_keeps_exponent_storage_and_fp8_weights(self):
        model = AscendHYV4FlashForCausalLM.__new__(AscendHYV4FlashForCausalLM)
        nn.Module.__init__(model)
        model.quant_config = Fp8Config(weight_block_size=[128, 128])
        weight = torch.ones(2, 2).to(torch.float8_e4m3fn)
        scales = torch.tensor([[127, 128]], dtype=torch.uint8)
        with patch.object(HYV4FlashForCausalLM, "load_weights", side_effect=lambda weights: list(weights)):
            loaded = model.load_weights([("model.test.weight", weight), ("model.test.scale", scales)])
        self.assertEqual(loaded[1][0], "model.test.weight_scale_inv")
        torch.testing.assert_close(loaded[1][1].float(), torch.tensor([[1.0, 2.0]]))
        self.assertEqual(loaded[0][1].data_ptr(), weight.data_ptr())
        self.assertEqual(loaded[0][1].dtype, torch.float8_e4m3fn)

    def test_runtime_accepts_supported_weights_but_rejects_unimplemented_features(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, dtype=torch.bfloat16, quantization="fp8"),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_sequence_parallel_moe=False,
                enable_eplb=False,
                enable_dbo=False,
            ),
            quant_config=SimpleNamespace(weight_block_size=[128, 128]),
            cache_config=SimpleNamespace(cache_dtype="bfloat16"),
            engram_config=SimpleNamespace(
                cpu_offload=True, disk_offload=False, dp_shared_memory=False, embedding_across_dp=False
            ),
            speculative_config=None,
            kv_transfer_config=None,
            lora_config=None,
        )
        validate_runtime(config)
        for feature in ("speculative_config", "kv_transfer_config"):
            with self.subTest(feature=feature), patch.object(config, feature, object()), self.assertRaises(ValueError):
                validate_runtime(config)
        for recipe, group in (("W4A8_MXFP", 32), ("W4A4_MXFP4", 32), ("W4A8_MXFP", 16), ("W8A8_DYNAMIC", 32)):
            quant = SimpleNamespace(quant_description={"model_quant_type": recipe, "group_size": group})
            with (
                self.subTest(recipe=recipe, group=group),
                patch.object(config, "quant_config", quant),
                patch.object(config.model_config, "quantization", "ascend"),
            ):
                if group == 32 and recipe in ("W4A8_MXFP", "W4A4_MXFP4"):
                    validate_runtime(config)
                else:
                    with self.assertRaises(ValueError):
                        validate_runtime(config)
        self.ascend.enable_fused_mc2 = 2
        with self.assertRaises(ValueError):
            validate_runtime(config)

    def test_modelslim_resolves_mixed_recipes_and_preserves_clamped_activation(self):
        # Exercise the public mapper/config and MLP dispatcher. Substitute
        # matrix/quantization compute on CPU; keep the actual gate/up clamp.
        prefix = "model.layers.1"
        for recipe in ("W4A8_MXFP", "W4A4_MXFP4"):
            for model_class in (AscendHYV4FlashForCausalLM, AscendHYV4FlashVLForConditionalGeneration):
                description = {
                    "model_quant_type": recipe,
                    "group_size": 32,
                    f"{prefix}.self_attn.q_a_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.self_attn.kv_a_proj_with_mqa.weight": "W8A8_MXFP8",
                    f"{prefix}.self_attn.kv_b_proj.weight": "FLOAT",
                    f"{prefix}.mlp.shared_experts.gate_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.mlp.shared_experts.up_proj.weight": "W8A8_MXFP8",
                    **{
                        f"{prefix}.mlp.experts.0.{proj}.weight": recipe
                        for proj in ("gate_proj", "up_proj", "down_proj")
                    },
                }
                quant = AscendModelSlimConfig(description)
                configure_quant_config(quant, model_class)
                root = "language_model." if model_class is AscendHYV4FlashVLForConditionalGeneration else ""
                runtime = SimpleNamespace(
                    quant_config=quant,
                    kernel_config=SimpleNamespace(linear_backend="torch"),
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(model_type="hy_v4_flash_vl" if root else "hy_v4_flash"),
                        hf_text_config=None,
                    ),
                    parallel_config=SimpleNamespace(enable_eplb=False),
                )
                linear = LinearBase.__new__(LinearBase)
                nn.Module.__init__(linear)
                routed = RoutedExperts.__new__(RoutedExperts)
                nn.Module.__init__(routed)
                routed.moe_config = SimpleNamespace()
                with self.subTest(recipe=recipe, model=model_class.__name__):
                    with (
                        patch("vllm.config.vllm._current_vllm_config", runtime),
                        patch("vllm_ascend.quantization.methods.base.get_current_hardware_profile") as profile,
                    ):
                        profile.return_value.supports_weight_format.return_value = True
                        for name in ("self_attn.fused_qkv_a_proj", "mlp.shared_experts.gate_up_proj"):
                            method = quant.get_quant_method(linear, f"{root}{prefix}.{name}")
                            self.assertIsInstance(method.quant_method, get_scheme_class("W8A8_MXFP8", "linear"))
                        self.assertIsInstance(
                            quant.get_quant_method(linear, f"{root}{prefix}.self_attn.kv_b_proj"),
                            UnquantizedLinearMethod,
                        )
                        routed.quant_method = quant.get_quant_method(routed, f"{root}{prefix}.mlp.experts")
                        mlp = SimpleNamespace(experts=SimpleNamespace(routed_experts=routed))
                        preserve_expert_clamp(mlp)
                    scheme = routed.quant_method.quant_method
                    self.assertIsInstance(scheme, get_scheme_class(recipe, "moe"))
                    values = torch.tensor([[20.0, -20.0, 30.0, -30.0]], dtype=torch.bfloat16)
                    inputs = SimpleNamespace(
                        activation=MoEActivation.SILU,
                        swiglu_limit=10.0,
                        quant=SimpleNamespace(is_quant=True),
                        lora_context=None,
                    )

                    def silu(value):
                        gate, up = value.chunk(2, -1)
                        return torch.nn.functional.silu(gate) * up

                    expected = silu(torch.tensor([[10.0, -20.0, 10.0, -10.0]], dtype=torch.bfloat16))
                    with (
                        patch.object(scheme, "apply_gmm1", return_value=values),
                        patch("torch_npu.npu_swiglu", side_effect=silu, create=True),
                        patch.object(scheme, "apply_act_quant", side_effect=lambda _, x: (x, None)),
                        patch.object(scheme, "apply_gmm2", side_effect=lambda _, x, scale: x),
                    ):
                        actual, _ = apply_moe_mlp(inputs, scheme)
                    torch.testing.assert_close(actual, expected)
