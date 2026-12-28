# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.forward_context import override_forward_context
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
from vllm_ascend.models.glm54.loop import interleaved_rope
from vllm_ascend.models.glm54.mtp import Glm54MTP
from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.patch.platform import patch_glm54_config, patch_speculative_config  # noqa: F401
from vllm_ascend.quantization.configs.fp8_config import AscendFp8Config
from vllm_ascend.quantization.configs.modelopt_mxfp8_config import AscendModelOptMxFp8Config
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig, get_quant_type_for_layer

CHECKPOINT_LAYERS = ("model.layers.78", "model.language_model.layers.78", "language_model.model.layers.78")


@pytest.mark.parametrize("multimodal", [False, True])
def test_mtp_uses_physical_layers_before_and_after_target_expansion(multimodal):
    quant = {"quant_method": "mxfp8", "modules_to_not_convert": ["model.language_model.layers.78.eh_proj"]}
    config = GlmLoopConfig()
    text = config.text_config
    target = config if multimodal else text
    target.quantization_config = quant
    model_config = MagicMock(hf_config=target, hf_text_config=text)
    before = SpeculativeConfig.hf_config_override(target)
    Glm54ModelConfig.verify_and_update_model_config(model_config)
    after = SpeculativeConfig.hf_config_override(target)

    for draft in (before, after):
        assert draft.architectures == ["GlmLoopMTPModel"]
        assert draft.model_type == "glm_loop_mtp"
        assert draft.num_hidden_layers == 78
        assert not hasattr(draft, "loop_physical_num_hidden_layers")
        assert draft.quantization_config["modules_to_not_convert"] == ["model.layers.78.eh_proj"]
        arch = MODEL_ARCH_CONFIG_CONVERTORS[draft.model_type](draft, draft)
        assert arch.is_deepseek_mla() and arch.get_num_hidden_layers() == draft.n_predict == 1

    assert text.model_type == "glm_loop_text"
    assert text.num_hidden_layers == 106
    prefix = "language_model.model." if multimodal else "model."
    assert target.quantization_config["modules_to_not_convert"] == [f"{prefix}layers.106.eh_proj"]
    assert quant["modules_to_not_convert"] == ["model.language_model.layers.78.eh_proj"]


def test_transformers_mtp_overrides_take_precedence():
    config = GlmLoopConfig()
    overrides = {"architectures": ["TransformersMoEForMTP"], "n_predict": 1}
    draft = SpeculativeConfig.hf_config_override(config, overrides)
    assert draft is config
    assert draft.architectures == overrides["architectures"]
    assert draft.model_type == "glm_loop"


@pytest.mark.parametrize("predictors", [0, -1, True, 2])
def test_mtp_requires_one_trained_predictor(predictors):
    config = GlmLoopConfig(text_config={"num_nextn_predict_layers": predictors})
    with pytest.raises(ValueError, match="num_nextn_predict_layers == 1"):
        SpeculativeConfig.hf_config_override(config)


def make_draft(quant=None, *, target=None, prefix=""):
    if target is None:
        target = MagicMock(quant_config=None)
        target.compilation_config.static_forward_context = {}
    draft = SpeculativeConfig.hf_config_override(GlmLoopConfig(text_config={"n_routed_experts": 1}))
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

    with (
        patch.object(AscendDeepSeekMTP, "__init__", initialize),
        patch.object(mtp, "current_platform", SimpleNamespace(device_type="cpu")),
        patch.object(mtp, "get_draft_quant_config", return_value=quant),
    ):
        return Glm54MTP(vllm_config=target, prefix=prefix)


@pytest.mark.parametrize(
    "device,requested,projection,quant_type,expected",
    [
        (AscendDeviceType.A3, "int8", "W8A8_DYNAMIC", None, torch.int8),
        (AscendDeviceType.A3, "int8", "W8A8_DYNAMIC", "FLOAT", torch.bfloat16),
        (AscendDeviceType.A3, "int8", None, None, torch.bfloat16),
        (AscendDeviceType.A3, "int8", None, "INT8_DYNAMIC", torch.int8),
        (AscendDeviceType.A3, "auto", "W8A8_DYNAMIC", None, torch.bfloat16),
        (AscendDeviceType.A3, "fp8", "W8A8_DYNAMIC", None, torch.bfloat16),
        (AscendDeviceType.A2, "int8", "W8A8_DYNAMIC", None, torch.bfloat16),
        (AscendDeviceType.A2, "int8", "W8A8_DYNAMIC", "INT8_DYNAMIC", torch.int8),
        (AscendDeviceType.A5, "fp8", "W8A8_MXFP8", None, torch.float8_e4m3fn),
        (AscendDeviceType.A5, "fp8", "W8A8_MXFP8", "FLOAT", torch.bfloat16),
        (AscendDeviceType.A5, "mxfp4", "W8A8_MXFP8", None, torch.uint8),
        (AscendDeviceType.A5, "mxfp4", "W8A8_MXFP8", "FLOAT", torch.bfloat16),
        (AscendDeviceType.A5, "mxfp4", None, None, torch.bfloat16),
    ],
)
def test_mtp_indexer_uses_physical_layer_cache_policy(device, requested, projection, quant_type, expected):
    prefix = "model.language_model.layers.78.self_attn.indexer"
    description = {"model.language_model.layers.2.self_attn.indexer.wq_b.weight": "W8A8_MXFP8"}
    if projection is not None:
        description[f"{prefix}.wq_b.weight"] = projection
    if quant_type is not None:
        description[f"{prefix}.quant_type"] = quant_type
    draft = make_draft(AscendModelSlimConfig(description))
    check_indexer_cache(draft, device, requested, expected)


@pytest.mark.parametrize(
    "quant,requested,expected",
    [
        (AscendModelSlimConfig(), "int8", torch.bfloat16),
        (None, "int8", torch.int8),
        (AscendFp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]), "fp8", torch.float8_e4m3fn),
        (
            AscendModelOptMxFp8Config(
                is_checkpoint_mxfp8_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=["model.layers.78.eh_proj"],
            ),
            "mxfp4",
            torch.uint8,
        ),
    ],
)
def test_mtp_cache_uses_draft_quantization_without_changing_target(quant, requested, expected):
    target = AscendModelSlimConfig({"model.layers.78.self_attn.indexer.quant_type": "INT8_DYNAMIC"})
    target.packed_modules_mapping = {"target": ["gate_proj"]}
    config = MagicMock(quant_config=target)
    configure_quant_config(target, Glm54MTP)
    draft = make_draft(quant, target=config)
    assert draft.vllm_config.model_config is config.speculative_config.draft_model_config
    assert draft.vllm_config.quant_config is quant
    assert config.quant_config is target and target.hf_to_vllm_mapper is None
    assert target.packed_modules_mapping == {"target": ["gate_proj"]}
    if quant is not None and not isinstance(quant, AscendModelSlimConfig):
        assert "experts" not in quant.packed_modules_mapping
    if isinstance(quant, AscendModelOptMxFp8Config):
        assert quant.exclude_modules == ["mtp.model.layers.78.eh_proj"]

    device = AscendDeviceType.A3 if requested == "int8" else AscendDeviceType.A5
    check_indexer_cache(draft, device, requested, expected)


def check_indexer_cache(draft, device, requested, expected):
    config = draft.vllm_config
    config.model_config.dtype = torch.bfloat16
    config.attention_config.indexer_kv_dtype = requested
    config.cache_config.cache_dtype = "fp8" if device == AscendDeviceType.A5 else "int8"
    config.cache_config.block_size = 128
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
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
    ):
        target.return_value.is_sparse_li_c8_layer.return_value = requested != "mxfp4"
        target.return_value.is_sparse_li_c4_layer.return_value = requested == "mxfp4"
        backend = backend_cls(indexer, qk_rope_head_dim=64)
        if isinstance(draft.quant_config, AscendModelSlimConfig):
            target.return_value.is_sparse_li_c8_layer.assert_not_called()
            target.return_value.is_sparse_li_c4_layer.assert_not_called()
    spec = backend.k_cache.get_kv_cache_spec(config)
    assert spec.dtype == expected
    assert spec.cache_sparse_li_c8 == (expected in (torch.int8, torch.float8_e4m3fn))
    assert spec.cache_sparse_li_c4 == (expected == torch.uint8)
    scale_dtype = spec.scale_dtype if spec.scale_dim else None
    assert (spec.head_size, spec.scale_dim, scale_dtype) == {
        torch.bfloat16: (128, 0, None),
        torch.int8: (128, 1, torch.float16),
        torch.float8_e4m3fn: (128, 1, torch.float32),
        torch.uint8: (64, 4, torch.float8_e8m0fnu),
    }[expected]


def test_model_declares_native_mtp_speculator():
    spec = object.__new__(SpeculativeConfig)
    spec.method = "mtp"
    spec.custom_method = None
    spec.draft_model_config = _ModelInfo.from_model_cls(Glm54MTP)
    assert isinstance(spec.speculator_config, MTPSpeculatorConfig)


@pytest.mark.parametrize("prefix", CHECKPOINT_LAYERS)
def test_modelslim_draft_uses_physical_layer_prefixes(prefix):
    shards = (
        "self_attn.q_a_proj",
        "self_attn.kv_a_proj_with_mqa",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.experts.0.gate_proj",
        "mlp.experts.0.up_proj",
        "mlp.experts.0.down_proj",
    )
    description = {f"{prefix}.{key}.weight": "W8A8_DYNAMIC" for key in shards}
    description[f"{prefix}.self_attn.indexers_proj.weight"] = "FLOAT"
    draft = make_draft(AscendModelSlimConfig(description))
    quant = draft.quant_config
    mapped = quant.quant_description
    assert mapped[f"{draft.layer_prefix}.self_attn.indexer.weights_proj.weight"] == "FLOAT"
    for module in ("self_attn.fused_qkv_a_proj", "mlp.gate_up_proj", "mlp.experts"):
        name = f"{draft.layer_prefix}.{module}"
        assert get_quant_type_for_layer(mapped, name, quant.packed_modules_mapping) == "W8A8_DYNAMIC"

    del mapped[f"{draft.layer_prefix}.mlp.experts.0.down_proj.weight"]
    with pytest.raises(KeyError, match=r"experts\.0\.down_proj"):
        get_quant_type_for_layer(mapped, f"{draft.layer_prefix}.mlp.experts", quant.packed_modules_mapping)


def draft_checkpoint(prefix="model.layers.78", *, parent="", declared_bias=False):
    weights = {
        f"{prefix}.enorm.weight": torch.ones(4),
        f"{prefix}.input_layernorm.weight": torch.ones(4),
        f"{prefix}.self_attn.indexer.k_norm.weight": torch.ones(4),
        f"{prefix}.self_attn.indexer.k_norm.bias": torch.ones(4),
        f"{prefix}.self_attn.indexers_proj.weight": torch.eye(4),
    }
    description = dict.fromkeys(weights, "FLOAT")
    if declared_bias:
        description[f"{prefix}.input_layernorm.bias"] = "FLOAT"

    draft = make_draft(AscendModelSlimConfig(description), prefix=parent)
    draft.num_redundant_experts = 0
    draft.fused_shared_expert_layers = set()
    draft.rot = nn.Linear(4, 4, bias=False)
    draft.model.mtp_start_layer_idx = draft.config.num_hidden_layers
    layer = nn.Module()
    draft.model.layers = nn.ModuleDict({"78": layer})
    block = layer.mtp_block = nn.Module()
    with set_current_vllm_config(draft.vllm_config):
        layer.enorm = AscendRMSNorm(4)
        block.input_layernorm = AscendRMSNorm(4)
    block.self_attn = nn.Module()
    indexer = block.self_attn.indexer = nn.Module()
    indexer.k_norm = nn.LayerNorm(4)
    indexer.weights_proj = nn.Linear(4, 4, bias=False)
    weights["rot.weight"] = torch.eye(4)
    return draft, weights.items()


def validate_loaded(draft, loaded):
    loader = DefaultModelLoader.__new__(DefaultModelLoader)
    loader.track_weights_loading(draft, loaded, quantized=True)


@pytest.mark.parametrize("prefix", CHECKPOINT_LAYERS)
def test_checkpoint_mapping_and_bias_cleanup(prefix):
    draft, weights = draft_checkpoint(prefix, parent="outer")
    layer = draft.model.layers["78"]
    assert layer.enorm.bias is not None
    validate_loaded(draft, draft.load_weights(weights))
    assert layer.enorm.bias is None and layer.mtp_block.input_layernorm.bias is None
    indexer = layer.mtp_block.self_attn.indexer
    torch.testing.assert_close(indexer.k_norm.bias, torch.ones(4))
    torch.testing.assert_close(indexer.weights_proj.weight, torch.eye(4))
    torch.testing.assert_close(draft.rot.weight, torch.eye(4))


@pytest.mark.parametrize("declared", [False, True])
def test_preserve_declared_or_loaded_bias(declared):
    draft, weights = draft_checkpoint(declared_bias=declared)
    bias = ("model.layers.78.input_layernorm.bias", torch.full((4,), 2.0))
    if declared:
        loaded = draft.load_weights(weights)
        with pytest.raises(ValueError, match=r"input_layernorm\.bias"):
            validate_loaded(draft, loaded)
        loaded.update(draft.load_weights([bias]))
    else:
        loaded = draft.load_weights([*weights, bias])
    validate_loaded(draft, loaded)
    torch.testing.assert_close(draft.model.layers["78"].mtp_block.input_layernorm.bias, bias[1])


@pytest.mark.parametrize("missing", ["enorm.weight", "indexer.k_norm.bias", "rot.weight"])
def test_missing_checkpoint_parameters_still_fail(missing):
    draft, weights = draft_checkpoint()
    loaded = draft.load_weights((name, tensor) for name, tensor in weights if not name.endswith(missing))
    with pytest.raises(ValueError, match=missing):
        validate_loaded(draft, loaded)


def test_unmapped_norm_is_not_treated_as_bias_free():
    draft, weights = draft_checkpoint()
    del draft.quant_config.quant_description[f"{draft.layer_prefix}.enorm.weight"]
    with pytest.raises(ValueError, match=r"enorm\.bias"):
        validate_loaded(draft, draft.load_weights(weights))


@pytest.mark.parametrize("parent", ["", "outer"])
def test_mtp_scopes_mrope_to_the_draft_and_restores_context(parent):
    target = MagicMock(quant_config=None)
    name = "model.layers.78.self_attn.indexer.k_cache"
    target_key = maybe_prefix(parent, name)
    draft_key = maybe_prefix(parent, f"mtp.{name}")
    window = object()
    context = target.compilation_config.static_forward_context = {target_key: window}
    draft = make_draft(target=target, prefix=parent)
    assert context[target_key] is window
    assert draft.rope_layer_names == (draft_key,)
    draft.is_rot_weight_used = False

    metadata = AscendSFAIndexerMetadata(
        num_actual_tokens=2,
        slot_mapping=torch.arange(2),
        seq_lens=torch.tensor([2]),
        cum_query_lens=torch.tensor([2]),
        block_table=torch.tensor([[0]]),
        cos=None,
        sin=None,
    )
    original = {target_key: metadata, draft_key: metadata}
    ctx = SimpleNamespace(attn_metadata=original)
    positions = torch.arange(6).reshape(3, 2)
    hidden = torch.ones(2, 4)
    cos, sin = interleaved_rope(positions, draft.rope_frequency, draft.rope_axes, hidden.dtype)

    def predict(input_ids, token_positions, hidden_states, inputs_embeds, step):
        torch.testing.assert_close(token_positions, positions[0])
        assert ctx.attn_metadata[target_key] is metadata
        torch.testing.assert_close(ctx.attn_metadata[draft_key].cos, cos)
        torch.testing.assert_close(ctx.attn_metadata[draft_key].sin, sin)
        if step:
            raise RuntimeError("draft failed")
        return hidden_states

    draft.model.forward = predict
    with override_forward_context(ctx):
        assert draft.forward(None, positions, hidden) is hidden
        assert ctx.attn_metadata is original
        with pytest.raises(RuntimeError, match="draft failed"):
            draft.forward(None, positions, hidden, spec_step_idx=1)
        assert ctx.attn_metadata is original and metadata.cos is metadata.sin is None
