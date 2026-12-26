# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 multimodal budgeting, vision RoPE, input norm, and wrapper hooks."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm, IdentityInputNorm
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    supports_encoder_cudagraph,
    supports_mrope,
)
from vllm.multimodal.parse import ImageSize

from vllm_ascend.models.glm5next import multimodal as glm5next_mm
from vllm_ascend.models.glm5next.processor import Glm5NextImageProcessor, Glm5NextVideoProcessor
from vllm_ascend.models.glm54 import multimodal as glm54_mm
from vllm_ascend.models.glm54.config import GlmLoopConfig
from vllm_ascend.models.glm54.multimodal import Glm54ForConditionalGeneration, Glm54ProcessingInfo
from vllm_ascend.ops import rotary_embedding


@pytest.fixture
def cpu_vllm_config(monkeypatch):
    # Vision RoPE registers process-wide tables. Restore them after each test.
    for name in ("_cos_sin_cache", "_cos_cache", "_sin_cache", "_cos_sin_flat"):
        monkeypatch.setattr(rotary_embedding, name, None)
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(config), torch.device("cpu"):
        yield config


def _make_processing_info(
    *,
    max_image_tokens: int = 8000,
    max_video_tokens: int = 30000,
    patch_expand_factor: int = 1,
    mm_kwargs: dict | None = None,
) -> Glm54ProcessingInfo:
    image_processor = Glm5NextImageProcessor(
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        patch_expand_factor=patch_expand_factor,
        min_image_tokens=16,
        max_image_tokens=max_image_tokens,
    )
    video_processor = Glm5NextVideoProcessor(
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        patch_expand_factor=patch_expand_factor,
        min_image_tokens=16,
        max_image_tokens=max_video_tokens,
    )
    hf_processor = SimpleNamespace(
        image_processor=image_processor,
        video_processor=video_processor,
    )
    hf_config = GlmLoopConfig(
        vision_config={
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "depth": 24,
            "hidden_size": 1024,
            "out_hidden_size": 6144,
            "rms_norm_eps": 1e-5,
            "attention_bias": True,
        }
    )
    ctx = SimpleNamespace(
        get_hf_config=lambda: hf_config,
        get_merged_mm_kwargs=lambda _: dict(mm_kwargs or {}),
    )
    info = Glm54ProcessingInfo(ctx)
    info.__dict__["_glm5_next_hf_processor"] = hf_processor
    return info


def test_glm54_image_budget_reaches_exact_8000_tokens():
    info = _make_processing_info(max_image_tokens=8000)
    size = info.get_image_size_with_most_features()
    assert size == ImageSize(width=2800, height=2240)
    assert info.get_max_image_tokens() == 8000


def test_glm54_processing_info_keeps_checkpoint_video_budget_for_request_overrides():
    info = _make_processing_info(
        max_image_tokens=8000,
        max_video_tokens=30000,
        mm_kwargs={
            "images_kwargs": {"max_image_tokens": 1200},
            "videos_kwargs": {"max_image_tokens": 4096},
        },
    )
    pixels_per_token = 2 * 28 * 28
    assert info._get_image_max_pixels() == 1200 * pixels_per_token
    assert info._get_video_max_pixels() == 30000 * pixels_per_token
    assert info.get_max_image_tokens() == 1200


def test_glm54_get_num_frames_with_most_features_accepts_mm_counts_mapping():
    info = _make_processing_info(max_image_tokens=8000, max_video_tokens=30000)
    # Must accept both positional and keyword mm_counts mappings and short-circuit when video == 0.
    assert info.get_num_frames_with_most_features(32768, {"image": 1, "video": 0}) == 0
    assert info.get_num_frames_with_most_features(seq_len=32768, mm_counts={"image": 2}) == 0
    # When image tokens already exhaust seq_len, return 0 rather than scanning.
    assert info.get_num_frames_with_most_features(seq_len=8000, mm_counts={"image": 1, "video": 1}) == 0

    frames = info.get_num_frames_with_most_features(seq_len=16000, mm_counts={"image": 1, "video": 1})
    assert frames > 0
    assert frames % 2 == 0
    width, height = info.get_image_size_with_most_features()
    _, num_tokens = info._get_vision_info(
        image_width=width,
        image_height=height,
        num_frames=frames,
        max_image_pixels=info._get_video_max_pixels(),
    )
    assert 0 < num_tokens <= 8000


@pytest.mark.parametrize("seq_len,counts,budget", [(16000, {"image": 1, "video": 2}, 4000), (16000, 2, 8000)])
def test_video_budget_is_divided_between_requested_videos(monkeypatch, seq_len, counts, budget):
    info = _make_processing_info()
    choose_frames = Mock(return_value=6)
    monkeypatch.setattr(info, "_get_max_video_frames", choose_frames)
    assert info.get_num_frames_with_most_features(seq_len, counts) == 6
    choose_frames.assert_called_once_with(budget)


def test_video_budget_below_minimum_canvas_returns_no_frames():
    info = _make_processing_info()
    assert info.get_num_frames_with_most_features(1, 1) == 0


def test_dummy_builder_passes_image_counts_to_video_budgeting(monkeypatch):
    info = _make_processing_info()
    builder = glm54_mm.Glm54DummyInputsBuilder(info)
    images, videos = Mock(return_value=[]), Mock(return_value=[])
    monkeypatch.setattr(builder, "_get_dummy_images", images)
    monkeypatch.setattr(builder, "_get_dummy_videos", videos)
    builder.get_dummy_mm_data(8000, {"image": 1, "video": 1}, {})
    assert images.call_args.kwargs["num_images"] == 1
    assert videos.call_args.kwargs["num_videos"] == 1
    assert videos.call_args.kwargs["num_frames"] == 0


def test_vision_rot_pos_emb_supports_large_capture_strips_without_oob(monkeypatch, cpu_vllm_config):
    monkeypatch.setattr(glm5next_mm, "is_vit_use_data_parallel", lambda: False)
    monkeypatch.setattr(glm5next_mm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(glm5next_mm, "get_vit_attn_backend", lambda **kwargs: None)
    monkeypatch.setattr(glm5next_mm, "Glm5NextVisionPatchEmbed", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(glm5next_mm, "Glm5NextPatchMerger", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(glm5next_mm, "Conv2dLayer", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(glm5next_mm, "RMSNorm", lambda *args, **kwargs: nn.Identity())

    vision_cfg = SimpleNamespace(
        patch_size=14,
        temporal_patch_size=2,
        in_channels=3,
        depth=0,
        hidden_size=1024,
        num_heads=16,
        spatial_merge_size=2,
        out_hidden_size=6144,
        intermediate_size=4096,
        projection_intermediate_size=10240,
        rms_norm_eps=1e-5,
        attention_bias=True,
    )
    tower = glm54_mm.Glm54VisionTransformer(
        SimpleNamespace(),
        vision_cfg,
        norm_eps=1e-5,
    )
    assert tower.rotary_pos_emb.max_position_embeddings >= 32768

    # Single-strip capture grid for token_budget=8000 -> w=16000 (cached path).
    cos_16k, sin_16k, pos_16k = tower.rot_pos_emb([[1, 2, 16000]])
    assert cos_16k.shape == (32000, 32)
    assert sin_16k.shape == (32000, 32)
    assert int(pos_16k.max().item()) == 15999
    assert torch.isfinite(cos_16k).all()
    assert torch.isfinite(sin_16k).all()

    # Extreme strip beyond cached table -> dynamic fallback must match formula without OOB.
    cos_36k, sin_36k, pos_36k = tower.rot_pos_emb([[1, 2, 36000]])
    assert cos_36k.shape == (72000, 32)
    assert sin_36k.shape == (72000, 32)
    assert int(pos_36k.max().item()) == 35999
    assert torch.isfinite(cos_36k).all()
    assert torch.isfinite(sin_36k).all()
    # The overlapping prefix up to w=16000 must agree numerically.
    assert torch.allclose(cos_36k[:32000], cos_16k, atol=1e-6)
    assert torch.allclose(sin_36k[:32000], sin_16k, atol=1e-6)


def test_vision_transformer_plumbs_attention_bias(monkeypatch, cpu_vllm_config):
    recorded_bias = []

    class _DummyBlock(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            recorded_bias.append((kwargs["attention_bias"], kwargs["swiglu_limit"]))

    monkeypatch.setattr(glm5next_mm, "is_vit_use_data_parallel", lambda: False)
    monkeypatch.setattr(glm5next_mm, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(glm5next_mm, "get_vit_attn_backend", lambda **kwargs: None)
    monkeypatch.setattr(glm5next_mm, "Glm5NextVisionPatchEmbed", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(glm5next_mm, "Glm5NextVisionBlock", _DummyBlock)
    monkeypatch.setattr(glm5next_mm, "Glm5NextPatchMerger", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(glm5next_mm, "Conv2dLayer", lambda **kwargs: nn.Identity())
    monkeypatch.setattr(glm5next_mm, "RMSNorm", lambda *args, **kwargs: nn.Identity())

    for bias in (True, False):
        recorded_bias.clear()
        vision_cfg = SimpleNamespace(
            patch_size=14,
            temporal_patch_size=2,
            in_channels=3,
            depth=2,
            hidden_size=128,
            num_heads=4,
            spatial_merge_size=2,
            out_hidden_size=256,
            intermediate_size=256,
            projection_intermediate_size=256,
            rms_norm_eps=1e-5,
            attention_bias=bias,
        )
        glm54_mm.Glm54VisionTransformer(SimpleNamespace(), vision_cfg)
        assert recorded_bias == [(bias, None)] * 2

    recorded_bias.clear()
    vision_cfg.swiglu_limit = 7.0
    tower = glm5next_mm.Glm5NextVisionTransformer(SimpleNamespace(), vision_cfg)
    assert recorded_bias == [(True, 7.0)] * 2
    assert tower.rotary_pos_emb.max_position_embeddings == 8192


def test_glm54_wrapper_protocols_weight_mapping_and_device_norm(monkeypatch, tmp_path, cpu_vllm_config):
    assert supports_mrope(Glm54ForConditionalGeneration)
    assert supports_encoder_cudagraph(Glm54ForConditionalGeneration)
    assert MixtureOfExperts in Glm54ForConditionalGeneration.__mro__
    assert Glm54ForConditionalGeneration.supports_mm_device_do_normalize is True

    mapper = Glm54ForConditionalGeneration.hf_to_vllm_mapper
    assert mapper.map_name("model.visual.blocks.0.attn.q.weight") == "visual.blocks.0.attn.q.weight"
    assert mapper.map_name("model.language_model.layers.0.input_layernorm.weight") == (
        "language_model.model.layers.0.input_layernorm.weight"
    )
    assert mapper.map_name("model.layers.0.input_layernorm.weight") == (
        "language_model.model.layers.0.input_layernorm.weight"
    )
    assert mapper.map_name("lm_head.weight") == "language_model.lm_head.weight"
    assert mapper.map_name("loop_region_gate_1_0.weight") == "language_model.loop_region_gate_1_0.weight"

    image_proc = Glm5NextImageProcessor()
    image_cfg = {
        "do_rescale": image_proc.do_rescale,
        "do_normalize": image_proc.do_normalize,
        "rescale_factor": image_proc.rescale_factor,
        "image_mean": image_proc.image_mean,
        "image_std": image_proc.image_std,
    }
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": image_cfg}))

    captured = {}

    def fake_tower(*args, **kwargs):
        captured["kwargs"] = kwargs
        tower = nn.Module()
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        tower.attn_backend = AttentionBackendEnum.FLASH_ATTN
        tower.out_hidden_size = 6144
        tower.input_norm = kwargs["input_norm"]
        return tower

    language = nn.Module()
    language.make_empty_intermediate_tensors = Mock()
    language.update_physical_experts_metadata = Mock()
    for attr in (
        "moe_mlp_layers",
        "moe_layers",
        "num_moe_layers",
        "num_expert_groups",
        "num_logical_experts",
        "num_physical_experts",
        "num_local_physical_experts",
        "num_routed_experts",
        "num_shared_experts",
        "num_redundant_experts",
    ):
        setattr(language, attr, 0 if attr.startswith("num_") else [])

    monkeypatch.setattr(Glm54ForConditionalGeneration, "_mark_tower_model", lambda *args: nullcontext())
    monkeypatch.setattr(Glm54ForConditionalGeneration, "_mark_language_model", lambda *args: nullcontext())
    monkeypatch.setattr(glm54_mm, "Glm54VisionTransformer", fake_tower)
    monkeypatch.setattr(glm54_mm, "init_vllm_registered_model", lambda **kwargs: language)

    config = GlmLoopConfig(
        text_config={"hidden_size": 6144},
        vision_config={"depth": 24, "hidden_size": 1024, "rms_norm_eps": 1e-5},
    )
    for enabled in (True, False):
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                model=str(tmp_path),
                revision=None,
                hf_config=config,
                hf_image_processor_config=image_cfg,
                multimodal_config=SimpleNamespace(
                    mm_device_do_normalize=enabled,
                    mm_encoder_tp_mode="weights",
                    is_multimodal_pruning_enabled=lambda: False,
                ),
            )
        )
        model = Glm54ForConditionalGeneration(vllm_config=vllm_cfg)
        assert captured["kwargs"]["quant_config"] is None
        assert isinstance(model.visual.input_norm, FusedMMInputNorm if enabled else IdentityInputNorm)

        cg_cfg = model.get_encoder_cudagraph_config()
        assert "pos_embeds" not in cg_cfg.buffer_keys
        assert "pixel_values" in cg_cfg.buffer_keys
        assert cg_cfg.modalities == ["image", "video"]

        model.update_physical_experts_metadata(16, 4)
        language.update_physical_experts_metadata.assert_called_with(16, 4)
