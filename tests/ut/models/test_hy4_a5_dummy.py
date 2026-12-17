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
    def test_text_rope_cache_covers_serving_and_lookahead_without_layer_copies(self):
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.rotary_embedding import get_rope

        from vllm_ascend.models.hy_v4.attention import _get_text_rope

        parameters = {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [12, 10, 10]}
        original = deepcopy(parameters)
        with set_current_vllm_config(VllmConfig()):
            reference = get_rope(64, 8200, is_neox_style=False, rope_parameters=parameters, mrope_positions_factor=1)
            for lookahead in (0, 4):
                with self.subTest(lookahead=lookahead):
                    config = SimpleNamespace(
                        model_config=SimpleNamespace(max_model_len=4096),
                        num_lookahead_tokens=lookahead,
                    )
                    rope = _get_text_rope(config, 64, parameters)
                    rows = 4096 + lookahead
                    self.assertEqual(rope.cos_sin_cache.shape, (rows, 64))
                    torch.testing.assert_close(rope.cos_sin_cache, reference.cos_sin_cache[:rows])
                    cos, sin = rope.cos_sin_cache.chunk(2, dim=-1)
                    torch.testing.assert_close(rope._ascend_mrope_cos, cos.repeat(1, 2))
                    torch.testing.assert_close(rope._ascend_mrope_sin, sin.repeat(1, 2))
                    shared_cos, shared_sin = rope._ascend_mrope_cos, rope._ascend_mrope_sin
                    again = _get_text_rope(config, 64, parameters)
                    self.assertIs(again, rope)
                    self.assertIs(again._ascend_mrope_cos, shared_cos)
                    self.assertIs(again._ascend_mrope_sin, shared_sin)
                    self.assertEqual(rope.state_dict(), {})
            self.assertEqual(parameters, original)

    def test_inherited_ihc_forward_keeps_full_token_rows(self):
        from vllm.models.hy_v4.nvidia import hc
        from vllm.models.hy_v4.nvidia import model as upstream

        from vllm_ascend.models.hy_v4 import model as adapter

        class Attention(torch.nn.Module):
            rotary_emb = SimpleNamespace()

            def forward(self, positions, hidden_states):
                return hidden_states

        class Projection(torch.nn.Linear):
            def __init__(self, input_size, output_size, **kwargs):
                super().__init__(input_size, output_size, bias=False)

            def forward(self, x):
                return super().forward(x), None

        text = HYV4Config(
            num_hidden_layers=1,
            hidden_size=16,
            vocab_size=32,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            enable_ihc=True,
            mlp_layer_types=["dense"],
            layer_types=["deepseek_sparse_attention"],
            indexer_types=["full"],
            index_topk=4,
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=text),
            cache_config=None,
            quant_config=None,
            speculative_config=None,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
            parallel_config=SimpleNamespace(eplb_config=SimpleNamespace(num_redundant_experts=0)),
        )
        pp = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1, rank_in_group=0)
        with (
            patch.object(adapter, "get_pp_group", return_value=pp),
            patch.object(upstream, "get_pp_group", return_value=pp),
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=pp),
            patch.object(adapter, "current_platform", device_type="cpu"),
            patch.object(adapter, "pp_topk_buffers", return_value={}),
            patch.object(adapter, "VocabParallelEmbedding", torch.nn.Embedding),
            patch.object(adapter, "HYV4MLAAttention", return_value=Attention()),
            patch.object(adapter, "HYV4FeedForward", return_value=torch.nn.Identity()),
            patch.object(adapter, "RMSNorm", torch.nn.RMSNorm),
            patch.object(hc, "ReplicatedLinear", Projection),
            torch.inference_mode(),
        ):
            model = adapter.HYV4Model(vllm_config=config, prefix="model")
            self.assertFalse(model.dfly_enabled)
            self.assertFalse(model.ihc_sequence_parallel)
            self.assertFalse(model.uses_fused_ihc())
            self.assertIsNone(model.layers[0].ihc_mlp_boundary)
            self.assertFalse(model.layers[0].defer_reduction)
            for count in (1, 1024):
                positions = torch.arange(count)
                output = model(positions % text.vocab_size, positions)
                self.assertEqual(output.shape, (count, text.hidden_size))
                self.assertTrue(torch.isfinite(output).all())

            # The target must preserve the draft rejection sentinel in the input batch.
            config.speculative_config = SimpleNamespace(method="hy4_dfly")
            target = adapter.HYV4Model(vllm_config=config, prefix="model")
            ids = torch.tensor([-1, 2])
            torch.testing.assert_close(target.embed_input_ids(ids), target.embed_tokens(torch.tensor([0, 2])))
            torch.testing.assert_close(ids, torch.tensor([-1, 2]))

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
            compilation_config=SimpleNamespace(cudagraph_mode=None),
            load_config=SimpleNamespace(load_format="dummy"),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            attention_config=SimpleNamespace(hisparse_config=None),
            speculative_config=None,
        )
        validate_bringup_config(config)
        config.parallel_config.tensor_parallel_size = 8
        config.parallel_config.data_parallel_size = 1
        config.attention_config.hisparse_config = object()
        for fmt in ("dummy", "safetensors", "auto"):
            config.load_config.load_format = fmt
            validate_bringup_config(config)
        config.attention_config.hisparse_config = None
        for owner, name, value in (
            (config.load_config, "load_format", "pt"),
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


class TestHy4Checkpoint(TestCase):
    @staticmethod
    def _module(params):
        return SimpleNamespace(named_parameters=lambda: params.items())

    @staticmethod
    def _packed(param, tensor, part):
        param.data[part].copy_(tensor)

    def test_target_mixed_shard_and_ihc(self):
        from vllm_ascend.models.hy_v4.weights import load_hy4_weights

        prefix = "model.layers.1."
        params = {
            prefix + "hc_attn_layer.hc_pre.hc_fn.weight": torch.nn.Parameter(torch.zeros(1)),
            prefix + "mlp.expert_bias": torch.nn.Parameter(torch.zeros(1)),
            prefix + "self_attn.fused_qkv_a_proj.weight": torch.nn.Parameter(torch.zeros(2, 1)),
        }
        qkv = params[prefix + "self_attn.fused_qkv_a_proj.weight"]
        qkv.weight_loader = self._packed
        weights = [
            ("vit.unused", torch.ones(1)),
            ("model.dfly_layers.final_norm.weight", torch.ones(1)),
            (prefix + "hc_attn_layer.hc_pre.hc_fn", torch.tensor([1.0])),
            (prefix + "mlp.gate.e_score_correction_bias", torch.tensor([2.0])),
            (prefix + "self_attn.kv_a_proj_with_mqa.weight", torch.tensor([3.0])),
            (prefix + "self_attn.q_a_proj.weight", torch.tensor([4.0])),
        ]
        self.assertEqual(load_hy4_weights(self._module(params), iter(weights)), set(params))
        torch.testing.assert_close(qkv, torch.tensor([[4.0], [3.0]]))
        with self.assertRaisesRegex(ValueError, "fused_qkv_a_proj"):
            load_hy4_weights(self._module(params), weights[:-1] + [weights[-2]])

    def test_dfly_owns_only_its_dense_layers_and_correction(self):
        from vllm_ascend.models.hy_v4.weights import load_hy4_weights

        scale = torch.nn.Parameter(torch.zeros(2, 1))
        scale.weight_loader = self._packed
        params = {
            "model.hidden_correction.gate_up_proj.weight_scale": scale,
            "model.mtp_fusion.gate": torch.nn.Parameter(torch.zeros(1)),
            "model.layers.0.input_layernorm.weight": torch.nn.Parameter(torch.zeros(1)),
            "model.norm.weight": torch.nn.Parameter(torch.zeros(1)),
            "model.embed_tokens.weight": torch.nn.Parameter(torch.zeros(1)),
        }
        names = [
            "0.input_layernorm.weight",
            "final_norm.weight",
            "confidence_head.proj.weight",
            "mtp_fusion.gate",
            "hidden_correction.up_proj.weight_scale",
            "hidden_correction.gate_proj.weight_scale",
        ]
        weights = [("model.dfly_layers." + name, torch.tensor([float(i)])) for i, name in enumerate(names)]
        weights.append(("model.embed_tokens.weight", torch.ones(1)))
        loaded = load_hy4_weights(self._module(params), weights, draft=True)
        self.assertEqual(loaded, set(params) - {"model.embed_tokens.weight"})
        torch.testing.assert_close(scale, torch.tensor([[5.0], [4.0]]))
        self.assertEqual(params["model.embed_tokens.weight"].item(), 0)
        with self.assertRaisesRegex(ValueError, "gate_up_proj.weight_scale"):
            load_hy4_weights(self._module(params), weights[:-2], draft=True)

    def test_expert_scale_coverage_is_local_to_ep_rank(self):
        from vllm_ascend.models.hy_v4.weights import load_hy4_weights

        def load(param, tensor, dest, *, shard_id, expert_id, return_success):
            self.assertTrue(return_success)
            if expert_id != 1:
                return False
            param.data[0, int(shard_id == "w3")].copy_(tensor)
            return True

        prefix = "model.layers.1.mlp."
        dest = prefix + "experts.routed_experts.w13_weight_scale"
        param = torch.nn.Parameter(torch.zeros(1, 2, 1))
        param.weight_loader = load
        module = self._module({dest: param})
        mapping = [
            ("experts.routed_experts.w13_", f"experts.{idx}.{proj}_proj.", idx, shard)
            for idx in range(2)
            for proj, shard in (("gate", "w1"), ("up", "w3"))
        ]
        weights = [
            (prefix + name + "weight_scale", torch.tensor([float(i)])) for i, (_, name, _, _) in enumerate(mapping)
        ]
        self.assertEqual(load_hy4_weights(module, weights, expert_mapping=mapping), {dest})
        torch.testing.assert_close(param, torch.tensor([[[2.0], [3.0]]]))
        with self.assertRaisesRegex(ValueError, "w13_weight_scale"):
            load_hy4_weights(module, weights[:-1], expert_mapping=mapping)
