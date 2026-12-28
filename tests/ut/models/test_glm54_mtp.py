# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from torch import nn
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.registry import _ModelInfo
from vllm.model_executor.models.utils import maybe_prefix
from vllm.transformers_utils.model_arch_config_convertor import MODEL_ARCH_CONFIG_CONVERTORS
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP
from vllm_ascend.models.glm54 import mtp
from vllm_ascend.models.glm54.config import Glm54ModelConfig, GlmLoopConfig
from vllm_ascend.models.glm54.loop import register_mrope
from vllm_ascend.models.glm54.mtp import Glm54MTP
from vllm_ascend.ops import mla
from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.patch.platform import patch_glm54_config, patch_speculative_config  # noqa: F401
from vllm_ascend.quantization.configs.fp8_config import AscendFp8Config
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig


@pytest.mark.parametrize("multimodal", [False, True])
def test_mtp_uses_physical_layers_before_and_after_target_expansion(multimodal):
    quant = {
        "quant_method": "mxfp8",
        "modules_to_not_convert": ["model.language_model.layers.3.eh_proj"],
    }
    config = GlmLoopConfig(
        text_config={
            "num_hidden_layers": 3,
            "num_nextn_predict_layers": 1,
            "first_k_dense_replace": 1,
            "loop_prelude_layers": 1,
            "loop_layers": 1,
            "loop_coda_layers": 1,
            "loop_cycles": 3,
            "loop_swa_window": 128,
        }
    )
    text = config.text_config
    target = config if multimodal else text
    target.quantization_config = quant
    model_config = SimpleNamespace(hf_config=target, hf_text_config=text, get_model_arch_config=Mock())
    before = SpeculativeConfig.hf_config_override(target)
    Glm54ModelConfig.verify_and_update_model_config(model_config)
    after = SpeculativeConfig.hf_config_override(target)

    for draft in (before, after):
        assert draft.architectures == ["GlmLoopMTPModel"]
        assert draft.model_type == "glm_loop_mtp"
        assert draft.num_hidden_layers == 3
        assert not hasattr(draft, "loop_physical_num_hidden_layers")
        assert draft.quantization_config["modules_to_not_convert"] == ["model.layers.3.eh_proj"]
        arch = MODEL_ARCH_CONFIG_CONVERTORS[draft.model_type](draft, draft)
        assert arch.is_deepseek_mla() and arch.get_num_hidden_layers() == draft.n_predict == 1

    assert text.model_type == "glm_loop_text"
    assert text.num_hidden_layers == 5
    prefix = "language_model.model." if multimodal else "model."
    assert target.quantization_config["modules_to_not_convert"] == [f"{prefix}layers.5.eh_proj"]
    assert quant["modules_to_not_convert"] == ["model.language_model.layers.3.eh_proj"]


def test_transformers_mtp_overrides_take_precedence():
    config = GlmLoopConfig(text_config={"num_hidden_layers": 78})
    overrides = {"architectures": ["TransformersMoEForMTP"], "n_predict": 1}
    draft = SpeculativeConfig.hf_config_override(config, overrides)
    assert draft is config
    assert draft.architectures == overrides["architectures"]
    assert draft.model_type == "glm_loop"


@pytest.mark.parametrize("predictors", [0, -1, True, 2])
def test_mtp_requires_one_trained_predictor(predictors):
    config = GlmLoopConfig(text_config={"num_hidden_layers": 78, "num_nextn_predict_layers": predictors})
    with pytest.raises(ValueError, match="num_nextn_predict_layers == 1"):
        SpeculativeConfig.hf_config_override(config)


def make_draft(quant=None, *, target=None, num_hidden_layers=3, prefix=""):
    if target is None:
        target = MagicMock(quant_config=None)
    config = GlmLoopConfig(
        text_config={
            "num_hidden_layers": num_hidden_layers,
            "num_nextn_predict_layers": 1,
            "n_routed_experts": 1,
            "first_k_dense_replace": 1,
            "loop_prelude_layers": 1,
            "loop_layers": 1,
            "loop_coda_layers": num_hidden_layers - 2,
        }
    )
    draft = SpeculativeConfig.hf_config_override(config)
    target.speculative_config.draft_model_config.hf_config = draft
    if isinstance(quant, AscendModelSlimConfig) and quant.quant_description:
        quant.maybe_update_config("unused", draft)
    target.compilation_config.custom_ops = ["all"]

    def initialize(model, *, vllm_config, prefix):
        nn.Module.__init__(model)
        model.vllm_config = vllm_config
        model.config = vllm_config.model_config.hf_config
        model.layer_prefix = maybe_prefix(prefix, f"model.layers.{model.config.num_hidden_layers}")
        context = vllm_config.compilation_config.static_forward_context
        context[f"{model.layer_prefix}.self_attn.indexer.k_cache"] = object()
        model.quant_config = vllm_config.quant_config
        model.model = nn.Module()
        model.model.layers = nn.ModuleDict()

    with (
        patch.object(AscendDeepSeekMTP, "__init__", initialize),
        patch.object(mtp, "current_platform", SimpleNamespace(device_type="cpu")),
        patch.object(mtp, "get_draft_quant_config", return_value=quant),
    ):
        return Glm54MTP(vllm_config=target, prefix=prefix)


@pytest.mark.parametrize("parent", ["", "outer"])
def test_mtp_registers_separately_from_expanded_target(parent):
    target = MagicMock(quant_config=None)
    name = maybe_prefix(parent, "model.layers.78.self_attn")
    window = object()
    context = target.compilation_config.static_forward_context = {name: window}
    draft = make_draft(target=target, num_hidden_layers=78, prefix=parent)
    config = draft.vllm_config
    config.model_config.hf_text_config = draft.config
    config.attention_config.hisparse_config = None
    prefix = f"{draft.layer_prefix}.self_attn"
    with (
        set_current_vllm_config(config),
        patch.object(mla, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(mla, "AscendMLAAttention"),
        patch.object(mla, "IndexerWrapper"),
    ):
        attention = mla.AscendMultiHeadLatentAttention(
            4096, 32, 0.125, 128, 64, 128, 1536, 512, MagicMock(), prefix=prefix
        )
    assert context[name] is window
    assert context[prefix] is attention


@pytest.mark.parametrize(
    "device,requested,projection,quant_type,target_quantized,expected",
    [
        (AscendDeviceType.A3, "int8", "W8A8_DYNAMIC", None, False, torch.int8),
        (AscendDeviceType.A3, "int8", "W8A8_DYNAMIC", "FLOAT", True, torch.bfloat16),
        (AscendDeviceType.A3, "int8", None, None, True, torch.bfloat16),
        (AscendDeviceType.A3, "int8", None, "INT8_DYNAMIC", False, torch.int8),
        (AscendDeviceType.A3, "auto", "W8A8_DYNAMIC", None, False, torch.bfloat16),
        (AscendDeviceType.A3, "fp8", "W8A8_DYNAMIC", None, True, torch.bfloat16),
        (AscendDeviceType.A2, "int8", "W8A8_DYNAMIC", None, False, torch.bfloat16),
        (AscendDeviceType.A2, "int8", "W8A8_DYNAMIC", "INT8_DYNAMIC", False, torch.int8),
        (AscendDeviceType.A5, "fp8", "W8A8_MXFP8", None, False, torch.float8_e4m3fn),
        (AscendDeviceType.A5, "fp8", "W8A8_MXFP8", "FLOAT", True, torch.bfloat16),
        (AscendDeviceType.A5, "mxfp4", "W8A8_MXFP8", None, False, torch.uint8),
        (AscendDeviceType.A5, "mxfp4", "W8A8_MXFP8", "FLOAT", True, torch.bfloat16),
        (AscendDeviceType.A5, "mxfp4", None, None, True, torch.bfloat16),
    ],
)
def test_mtp_indexer_uses_physical_layer_cache_policy(
    device, requested, projection, quant_type, target_quantized, expected
):
    prefix = "model.language_model.layers.78.self_attn.indexer"
    description = {"model.language_model.layers.2.self_attn.indexer.wq_b.weight": "W8A8_MXFP8"}
    if projection is not None:
        description[f"{prefix}.wq_b.weight"] = projection
    if quant_type is not None:
        description[f"{prefix}.quant_type"] = quant_type
    draft = make_draft(AscendModelSlimConfig(description), num_hidden_layers=78)
    check_indexer_cache(draft, device, requested, target_quantized, expected)


@pytest.mark.parametrize(
    "quant,requested,expected",
    [
        (None, "int8", torch.int8),
        (AscendFp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]), "fp8", torch.float8_e4m3fn),
        (
            AscendModelOptMxFp8Config(
                is_checkpoint_mxfp8_serialized=True, kv_cache_quant_algo=None, exclude_modules=[]
            ),
            "mxfp4",
            torch.uint8,
        ),
    ],
)
def test_mtp_indexer_uses_global_cache_policy_without_modelslim(quant, requested, expected):
    device = AscendDeviceType.A3 if requested == "int8" else AscendDeviceType.A5
    check_indexer_cache(make_draft(quant), device, requested, True, expected)


def check_indexer_cache(draft, device, requested, target_quantized, expected):
    config = draft.vllm_config
    config.model_config.dtype = torch.bfloat16
    config.attention_config.indexer_kv_dtype = requested
    config.cache_config.cache_dtype = "fp8" if device == AscendDeviceType.A5 else "int8"
    config.cache_config.block_size = 128
    config.parallel_config.prefill_context_parallel_size = 1
    indexer = MagicMock(head_dim=128)
    indexer.k_cache.prefix = f"{draft.layer_prefix}.self_attn.indexer.k_cache"
    indexer.k_cache.get_kv_cache_config.return_value.spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=132, dtype=torch.uint8
    )
    _, backend_cls = draft.config.get_ascend_mla_backends()
    with (
        set_current_vllm_config(config),
        patch.dict("vllm.utils.torch_utils.STR_DTYPE_TO_TORCH_DTYPE", fp8=torch.float8_e4m3fn),
        patch("vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(device)),
        patch("vllm_ascend.attention.indexer.get_ascend_config") as target,
        patch("vllm_ascend.attention.indexer.enable_sfa_dcp_sharded_indexer", return_value=False),
        patch("vllm_ascend.attention.indexer.enable_sfa_dcp_replicated_indexer", return_value=False),
    ):
        target.return_value.is_sparse_li_c8_layer.return_value = target_quantized and requested != "mxfp4"
        target.return_value.is_sparse_li_c4_layer.return_value = target_quantized and requested == "mxfp4"
        backend = backend_cls(indexer, qk_rope_head_dim=64)
        if isinstance(draft.quant_config, AscendModelSlimConfig):
            target.return_value.is_sparse_li_c8_layer.assert_not_called()
            target.return_value.is_sparse_li_c4_layer.assert_not_called()
    spec = backend.k_cache.get_kv_cache_spec(config)
    assert backend.enable_sparse_li_c8 == spec.cache_sparse_li_c8 == (expected in (torch.int8, torch.float8_e4m3fn))
    assert backend.enable_sparse_li_c4 == spec.cache_sparse_li_c4 == (expected == torch.uint8)
    assert spec.dtype == expected
    if expected == torch.int8:
        assert (spec.scale_dim, spec.scale_dtype) == (1, torch.float16)
    elif expected == torch.float8_e4m3fn:
        assert (spec.scale_dim, spec.scale_dtype) == (1, torch.float32)
    elif expected == torch.uint8:
        assert (spec.head_size, spec.scale_dim, spec.scale_dtype) == (64, 4, torch.float8_e8m0fnu)
    else:
        assert spec.scale_dim == 0


def draft_checkpoint(metadata_prefix="model.", *, declared_bias=False):
    tensors = {
        "enorm.weight": torch.ones(4),
        "input_layernorm.weight": torch.ones(4),
        "self_attn.indexer.k_norm.weight": torch.ones(4),
        "self_attn.indexer.k_norm.bias": torch.ones(4),
        "self_attn.indexers_proj.weight": torch.eye(4),
    }
    description = {f"{metadata_prefix}layers.3.{key}": "FLOAT" for key in tensors}
    if declared_bias:
        description[f"{metadata_prefix}layers.3.input_layernorm.bias"] = "FLOAT"

    draft = make_draft(AscendModelSlimConfig(description))
    draft.num_redundant_experts = 0
    draft.fused_shared_expert_layers = set()
    draft.rot = nn.Linear(4, 4, bias=False)
    draft.model.mtp_start_layer_idx = 3
    layer = draft.model.layers["3"] = nn.Module()
    block = layer.mtp_block = nn.Module()
    with set_current_vllm_config(draft.vllm_config):
        layer.enorm = AscendRMSNorm(4)
        block.input_layernorm = AscendRMSNorm(4)
    block.self_attn = nn.Module()
    indexer = block.self_attn.indexer = nn.Module()
    indexer.k_norm = nn.LayerNorm(4)
    indexer.weights_proj = nn.Linear(4, 4, bias=False)
    weights = [(f"model.language_model.layers.3.{key}", tensor) for key, tensor in tensors.items()]
    weights.append(("rot.weight", torch.eye(4)))
    return draft, weights


def validate_loaded(draft, loaded):
    loader = DefaultModelLoader.__new__(DefaultModelLoader)
    loader.track_weights_loading(draft, loaded, quantized=True)


class TestGlm54MTP(TestCase):
    def test_model_declares_native_mtp_speculator(self):
        spec = object.__new__(SpeculativeConfig)
        spec.method = "mtp"
        spec.custom_method = None
        spec.draft_model_config = _ModelInfo.from_model_cls(Glm54MTP)
        self.assertIsInstance(spec.speculator_config, MTPSpeculatorConfig)

    def test_draft_does_not_change_target_quantization(self):
        target = AscendModelSlimConfig({"language_model.model.layers.0.mlp.gate_proj.weight": "FLOAT"})
        target.packed_modules_mapping = {"target": ["gate_proj"]}
        config = MagicMock(quant_config=target)
        fp8 = MagicMock()
        fp8.get_name.return_value = "mxfp8"
        for quant in (AscendModelSlimConfig(), fp8, None):
            with self.subTest(quant=quant):
                configure_quant_config(target, Glm54MTP)
                model = make_draft(quant, target=config)
                self.assertIs(model.vllm_config.model_config, config.speculative_config.draft_model_config)
                self.assertIs(model.vllm_config.quant_config, quant)
                self.assertIs(config.quant_config, target)
                self.assertIsNone(target.hf_to_vllm_mapper)
                self.assertEqual(target.packed_modules_mapping, {"target": ["gate_proj"]})

        self.assertNotIn("experts", fp8.packed_modules_mapping)

    def test_modelslim_draft_uses_physical_layer_prefixes(self):
        shards = (
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.experts.0.gate_proj",
            "mlp.experts.0.up_proj",
            "mlp.experts.0.down_proj",
        )
        for prefix in ("model.", "model.language_model.", "language_model.model."):
            with self.subTest(prefix=prefix):
                description = {f"{prefix}layers.3.{key}.weight": "W8A8_DYNAMIC" for key in shards}
                description[f"{prefix}layers.3.self_attn.indexers_proj.weight"] = "FLOAT"
                draft = make_draft(AscendModelSlimConfig(description))
                quant = draft.quant_config
                self.assertEqual(
                    quant.quant_description[f"{draft.layer_prefix}.self_attn.indexer.weights_proj.weight"], "FLOAT"
                )
                linear = MagicMock(spec=LinearBase)
                experts = MagicMock(spec=RoutedExperts, moe_config=MagicMock(), weight_loader=Mock())
                with (
                    set_current_vllm_config(draft.vllm_config),
                    patch("vllm_ascend.quantization.configs.modelslim_config.create_scheme_for_layer") as scheme,
                    patch("vllm_ascend.quantization.method_adapters.AscendLinearMethod"),
                    patch("vllm_ascend.quantization.method_adapters.AscendFusedMoEMethod"),
                ):
                    for layer, module, kind in (
                        (linear, "self_attn.fused_qkv_a_proj", "linear"),
                        (linear, "mlp.gate_up_proj", "linear"),
                        (experts, "mlp.experts", "moe"),
                    ):
                        name = f"{draft.layer_prefix}.{module}"
                        quant.get_quant_method(layer, name)
                        scheme.assert_called_with("W8A8_DYNAMIC", name, kind)

                del description[f"{prefix}layers.3.mlp.experts.0.down_proj.weight"]
                incomplete = make_draft(AscendModelSlimConfig(description))
                with (
                    set_current_vllm_config(incomplete.vllm_config),
                    self.assertRaisesRegex(KeyError, r"experts\.0\.down_proj"),
                ):
                    incomplete.quant_config.get_quant_method(experts, f"{incomplete.layer_prefix}.mlp.experts")

    def test_checkpoint_mapping_and_bias_cleanup(self):
        for prefix in ("model.", "model.language_model.", "language_model.model."):
            with self.subTest(prefix=prefix):
                draft, weights = draft_checkpoint(prefix)
                layer = draft.model.layers["3"]
                self.assertIsNotNone(layer.enorm.bias)
                loaded = draft.load_weights(iter(weights))
                validate_loaded(draft, loaded)
                self.assertIsNone(layer.enorm.bias)
                self.assertIsNone(layer.mtp_block.input_layernorm.bias)
                indexer = layer.mtp_block.self_attn.indexer
                torch.testing.assert_close(indexer.k_norm.bias, torch.ones(4))
                torch.testing.assert_close(indexer.weights_proj.weight, torch.eye(4))
                torch.testing.assert_close(draft.rot.weight, torch.eye(4))

    def test_preserve_declared_or_loaded_bias(self):
        bias = ("model.layers.3.input_layernorm.bias", torch.full((4,), 2.0))
        for declared in (False, True):
            with self.subTest(declared=declared):
                draft, weights = draft_checkpoint(declared_bias=declared)
                if declared:
                    loaded = draft.load_weights(iter(weights))
                    with self.assertRaisesRegex(ValueError, r"input_layernorm\.bias"):
                        validate_loaded(draft, loaded)
                    loaded.update(draft.load_weights(iter([bias])))
                else:
                    loaded = draft.load_weights(iter([*weights, bias]))
                validate_loaded(draft, loaded)
                torch.testing.assert_close(draft.model.layers["3"].mtp_block.input_layernorm.bias, bias[1])

    def test_missing_checkpoint_parameters_still_fail(self):
        for missing in ("enorm.weight", "indexer.k_norm.bias", "rot.weight"):
            with self.subTest(missing=missing):
                draft, weights = draft_checkpoint()
                loaded = draft.load_weights((name, tensor) for name, tensor in weights if not name.endswith(missing))
                with self.assertRaisesRegex(ValueError, missing):
                    validate_loaded(draft, loaded)

    def test_unmapped_norm_is_not_treated_as_bias_free(self):
        draft, weights = draft_checkpoint()
        del draft.quant_config.quant_description[f"{draft.layer_prefix}.enorm.weight"]
        loaded = draft.load_weights(iter(weights))
        with self.assertRaisesRegex(ValueError, r"enorm\.bias"):
            validate_loaded(draft, loaded)

    def test_forward_scopes_mrope_to_draft_and_restores_state_on_error(self):
        target = MagicMock(quant_config=None)
        target.compilation_config.static_forward_context = {"target": object()}
        draft = make_draft(target=target)
        draft.is_rot_weight_used = False
        indexer = f"{draft.layer_prefix}.self_attn.indexer.k_cache"
        original = {
            indexer: AscendSFAIndexerMetadata(
                num_actual_tokens=2,
                slot_mapping=torch.arange(2),
                seq_lens=torch.tensor([2]),
                cum_query_lens=torch.tensor([2]),
                block_table=torch.tensor([[0]]),
                cos=None,
                sin=None,
            )
        }
        original["target"] = original[indexer]
        ctx = SimpleNamespace(attn_metadata=original)
        config = SimpleNamespace(qk_rope_head_dim=6, rope_parameters={"mrope_section": [1, 1, 1], "rope_theta": 1})
        register_mrope(draft, config, "cpu")
        positions = torch.tensor([[0, 1], [2, 3], [4, 5]])
        hidden = torch.ones(2, 4)

        def predict(input_ids, token_positions, hidden_states, inputs_embeds, step):
            torch.testing.assert_close(token_positions, positions[0])
            self.assertIs(ctx.attn_metadata["target"], original["target"])
            metadata = ctx.attn_metadata[indexer]
            angles = positions.T.float().repeat(1, 2)
            torch.testing.assert_close(metadata.cos[:, 0, 0], angles.cos())
            torch.testing.assert_close(metadata.sin[:, 0, 0], angles.sin())
            if step:
                raise RuntimeError("draft failed")
            return hidden_states

        draft.model.forward = predict
        with override_forward_context(ctx):
            self.assertIs(draft.forward(None, positions, hidden), hidden)
            self.assertIs(ctx.attn_metadata, original)
            with self.assertRaisesRegex(RuntimeError, "draft failed"):
                draft.forward(None, positions, hidden, spec_step_idx=1)
            self.assertIs(ctx.attn_metadata, original)
            self.assertIsNone(original[indexer].cos)
            self.assertIsNone(original[indexer].sin)
