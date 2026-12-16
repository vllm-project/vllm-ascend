# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.transformers_utils.configs.hy_v4 import HYV4Config

from vllm_ascend.models.hy_v4.config import HYV4VLConfig, get_hy4_text_config, validate_bringup_config
from vllm_ascend.ops.attention_sink import apply_attention_sink


class TestFormalHy4Config(TestCase):
    def test_text_only_mrope_satisfies_the_model_runner_v2_contract(self):
        from vllm.model_executor.models.interfaces import SupportsMRoPE
        from vllm.multimodal.inputs import MultiModalFeatureSpec
        from vllm.transformers_utils.config import uses_mrope
        from vllm.v1.worker.gpu.mm.rope import get_rope_state

        from vllm_ascend.models.hy_v4.model import AscendHYV4VLForConditionalGeneration

        root = HYV4VLConfig(
            text_config={
                "rope_parameters": {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [12, 10, 10]}
            }
        )
        self.assertTrue(uses_mrope(root))
        model = AscendHYV4VLForConditionalGeneration.__new__(AscendHYV4VLForConditionalGeneration)
        torch.nn.Module.__init__(model)
        self.assertIsInstance(model, SupportsMRoPE)
        for tokens in ([], [120000], [120000, 12, 34]):
            with self.subTest(tokens=tokens):
                positions, delta = model.get_mrope_input_positions(tokens, [])
                torch.testing.assert_close(positions, torch.arange(len(tokens)).repeat(3, 1))
                self.assertEqual(delta, 0)
        with self.assertRaisesRegex(ValueError, "text-only"):
            feature = MultiModalFeatureSpec.__new__(MultiModalFeatureSpec)
            model.get_mrope_input_positions([120000], [feature])
        with patch("vllm.v1.worker.gpu.mm.rope.RopeState", return_value="initialized"):
            result = get_rope_state(
                SimpleNamespace(uses_mrope=True, mrope_num_dims=3), model, 1, 16, 32, torch.device("cpu")
            )
        self.assertEqual(result, "initialized")

    def test_formal_architecture_resolves_without_patching_the_preview_model(self):
        from vllm import ModelRegistry
        from vllm.models.hy_v4.nvidia import model as upstream

        from vllm_ascend.models import register_model
        from vllm_ascend.models.hy_v4.model import AscendHYV4VLForConditionalGeneration

        original_attention = upstream.HYV4MLAAttention
        register_model()
        resolved, architecture = ModelRegistry.resolve_model_cls(
            ["HYV4VLForConditionalGeneration"], SimpleNamespace(model_impl="auto", convert_type="none")
        )
        self.assertIs(resolved, AscendHYV4VLForConditionalGeneration)
        self.assertEqual(architecture, "HYV4VLForConditionalGeneration")
        self.assertIs(upstream.HYV4MLAAttention, original_attention)

    def test_nested_config_retains_fp8_recipe_and_does_not_mutate_language_fields(self):
        text = HYV4Config(
            num_hidden_layers=2,
            mlp_layer_types=["dense", "sparse"],
            layer_types=["deepseek_sparse_attention"] * 2,
            indexer_types=["full", "shared"],
            gating_type="elementwise",
        )
        recipe = {"quant_method": "compressed-tensors", "format": "float-quantized"}
        root = HYV4VLConfig(
            text_config=text, quantization_config=recipe, architectures=["HYV4VLForConditionalGeneration"]
        )
        before = deepcopy(text.to_dict())
        resolved = get_hy4_text_config(SimpleNamespace(hf_config=root, hf_text_config=text))
        self.assertEqual(resolved.num_experts, text.n_routed_experts)
        self.assertEqual(root.quantization_config, recipe)
        self.assertEqual(root.architectures, ["HYV4VLForConditionalGeneration"])
        resolved.layer_types[0] = "changed"
        self.assertEqual(text.to_dict(), before)
        roundtrip = HYV4VLConfig(**root.to_dict())
        self.assertEqual(roundtrip.text_config.indexer_types, ["full", "shared"])
        self.assertEqual(roundtrip.quantization_config, recipe)

    def test_dummy_scope_keeps_dp8_available_and_rejects_unqualified_modes(self):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=8,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_eplb=False,
            ),
            model_config=SimpleNamespace(enforce_eager=True, quantization="compressed-tensors"),
            load_config=SimpleNamespace(load_format="dummy"),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            attention_config=SimpleNamespace(hisparse_config=None),
            speculative_config=None,
        )
        validate_bringup_config(config)
        config.parallel_config.tensor_parallel_size = 8
        config.parallel_config.data_parallel_size = 1
        config.attention_config.hisparse_config = object()
        validate_bringup_config(config)
        config.attention_config.hisparse_config = None
        for owner, name, value in (
            (config.load_config, "load_format", "auto"),
            (config.parallel_config, "prefill_context_parallel_size", 2),
            (config.model_config, "enforce_eager", False),
            (config, "speculative_config", object()),
        ):
            with self.subTest(name=name):
                old = getattr(owner, name)
                setattr(owner, name, value)
                with self.assertRaises(ValueError):
                    validate_bringup_config(config)
                setattr(owner, name, old)


class TestHy4AttentionSink(TestCase):
    def test_grouped_statistics_match_an_explicit_zero_value_sink(self):
        scores = torch.arange(72, dtype=torch.float32).reshape(3, 4, 6) / 13
        values = torch.arange(144, dtype=torch.float32).reshape(3, 4, 6, 2) / 29
        sinks = torch.tensor([-1.0, 0.25, 2.0, -0.5])
        maximum = scores.amax(-1)
        total = (scores - maximum.unsqueeze(-1)).exp().sum(-1)
        maximum = maximum.reshape(3, 2, 2).permute(1, 0, 2)
        total = total.reshape(3, 2, 2).permute(1, 0, 2)
        base = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)
        extended = torch.cat((scores, sinks[None, :, None].expand(3, -1, -1)), -1)
        expected = (extended.softmax(-1)[..., :6].unsqueeze(-1) * values).sum(-2)
        for dtype, tolerance in ((torch.float32, 1e-6), (torch.bfloat16, 0.02)):
            with self.subTest(dtype=dtype):
                result = apply_attention_sink(base.to(dtype), maximum, total, sinks)
                torch.testing.assert_close(result.float(), expected, rtol=tolerance, atol=tolerance)
        self.assertEqual(apply_attention_sink(base[:0], maximum[:, :0], total[:, :0], sinks).shape, (0, 4, 2))

    def test_masked_rows_and_large_close_logits_remain_finite_and_precise(self):
        output = torch.ones(1, 1, 2, dtype=torch.bfloat16)
        result = apply_attention_sink(
            output, torch.tensor([[[10000.125]]]), torch.ones(1, 1, 1), torch.tensor([10000.0])
        )
        self.assertGreater(result.float().min().item(), 0.52)
        result = apply_attention_sink(
            output * torch.nan, torch.full((1, 1, 1), torch.nan), torch.zeros(1, 1, 1), torch.tensor([-torch.inf])
        )
        self.assertTrue(torch.equal(result, torch.zeros_like(result)))
