# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Ascend Qwen3.5-VL NPU preprocessing offload.

Covers the review-critical configurations:
- fallback to the stock CPU pipeline when mm_device_do_normalize is disabled
  or non-default processor settings (do_resize/resample) are requested;
- encoder graph path: raw payloads are sliced BEFORE preprocessing so each
  item is preprocessed exactly once, and nested re-selection (DP re-packing)
  never normalizes twice (images and videos).
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import IdentityInputNorm, NormParams, build_mm_input_norm
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer, Qwen3VLMultiModalProcessor
from vllm.multimodal.processing.processor import apply_token_matches

from vllm_ascend.models import qwen3_5_vl
from vllm_ascend.models.qwen3_5_vl import (
    _DEVICE_PREPROCESS_DONE,
    AscendQwen2VLImageProcessor,
    AscendQwen3_5VLProcessor,
    _AscendVLPreprocessMixin,
)

C, PS, TPS, MS = 3, 14, 2, 2
PATCH_DIM = C * TPS * PS * PS  # 1176

# With mm_device_do_normalize enabled vLLM merges do_rescale=False /
# do_normalize=False into the processor kwargs, so the raw-pixel path is
# exercised with those flags.
RAW_KWARGS = {"do_rescale": False, "do_normalize": False}


# ---------------------------------------------------------------------------
# Image processor: raw path vs stock fallback
# ---------------------------------------------------------------------------


def _make_image_processor(**overrides):
    kwargs = dict(
        do_resize=True,
        size={"shortest_edge": 4 * 28 * 28, "longest_edge": 16384 * 28 * 28},
        resample=Image.Resampling.BICUBIC,
        do_rescale=True,
        rescale_factor=1 / 255,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
        patch_size=PS,
        temporal_patch_size=TPS,
        merge_size=MS,
    )
    kwargs.update(overrides)
    return AscendQwen2VLImageProcessor(**kwargs)


def _pil_image(h, w, seed=0):
    torch.manual_seed(seed)
    arr = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8).numpy()
    return Image.fromarray(arr)


def test_raw_preprocess_emits_flat_payload():
    """Default resize settings + device normalize (do_rescale/do_normalize
    disabled): flat raw values + original (H, W) + smart_resize grid."""
    proc = _make_image_processor()
    out = proc(images=[_pil_image(56, 56)], return_tensors="pt", **RAW_KWARGS)
    assert "image_hw" in out
    assert out["pixel_values"].ndim == 1
    assert out["pixel_values"].numel() == C * 56 * 56
    assert float(out["pixel_values"].max()) <= 255.0
    torch.testing.assert_close(out["image_hw"], torch.tensor([[56, 56]]))
    torch.testing.assert_close(out["image_grid_thw"], torch.tensor([[1, 4, 4]]))


def test_do_resize_false_keeps_stock_grid():
    """do_resize=False must keep the stock grid (review example: 224x224 with
    max_pixels=56*56 keeps [1, 16, 16] instead of shrinking to [1, 4, 4])."""
    proc = _make_image_processor(size={"shortest_edge": 56 * 56, "longest_edge": 56 * 56})
    out = proc(
        images=[_pil_image(224, 224)],
        return_tensors="pt",
        do_resize=False,
        **RAW_KWARGS,
    )
    # Stock CPU pipeline: no raw marker, patchified 2-D output.
    assert "image_hw" not in out
    assert out["pixel_values"].ndim == 2
    assert out["pixel_values"].shape == (16 * 16, PATCH_DIM)
    torch.testing.assert_close(out["image_grid_thw"], torch.tensor([[1, 16, 16]]))


def test_non_bicubic_resample_falls_back_to_stock():
    """A non-bicubic resample filter must keep the stock CPU pipeline."""
    proc = _make_image_processor()
    out = proc(
        images=[_pil_image(56, 56)],
        return_tensors="pt",
        resample=Image.Resampling.BILINEAR,
        **RAW_KWARGS,
    )
    assert "image_hw" not in out
    assert out["pixel_values"].ndim == 2
    assert out["pixel_values"].shape == (16, PATCH_DIM)


def test_device_normalize_disabled_keeps_stock_pipeline():
    """mm_device_do_normalize disabled leaves do_rescale/do_normalize enabled:
    the CPU must run the complete stock pipeline (no raw [0, 255] payload)."""
    proc = _make_image_processor()
    out = proc(images=[_pil_image(56, 56)], return_tensors="pt")
    assert "image_hw" not in out
    assert out["pixel_values"].ndim == 2
    assert out["pixel_values"].shape == (16, PATCH_DIM)
    # Stock output is rescaled+normalized, i.e. far away from [0, 255].
    assert float(out["pixel_values"].abs().max()) < 10.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("custom_channels", [False, True])
def test_image_input_norm_matches_hf_processor(dtype, custom_channels):
    overrides = {} if custom_channels else {"image_mean": [0.5] * C, "image_std": [0.5] * C}
    proc = _make_image_processor(**overrides)
    params = NormParams(proc.image_mean, proc.image_std, proc.rescale_factor)
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        config = VllmConfig()
    with torch.device("cpu"), set_current_vllm_config(config):
        norm = qwen3_5_vl._QwenImageInputNorm(params)
    pixels = torch.arange(256, dtype=torch.uint8).view(1, 1, 16, 16).expand(1, C, 16, 16).contiguous()
    expected = proc.rescale_and_normalize(
        pixels, proc.do_rescale, proc.rescale_factor, proc.do_normalize, proc.image_mean, proc.image_std
    )
    patches = pixels.flatten(1)
    torch.testing.assert_close(norm(patches, dtype), expected.flatten(1).to(dtype), rtol=0, atol=0)
    assert norm(patches[:0], dtype).shape == (0, patches.size(1))
    assert not norm.state_dict()


def test_image_norm_reads_flag_and_statistics_from_same_config(monkeypatch):
    primary = _make_image_processor(do_normalize=True, rescale_factor=0.9)
    fallback = _make_image_processor(do_normalize=False, image_mean=[0.0] * C, image_std=[1.0] * C).to_dict()
    monkeypatch.setattr(
        qwen3_5_vl, "get_processor_config", lambda *args, **kwargs: {"image_processor": primary.to_dict()}
    )
    config = SimpleNamespace(model="qwen", revision=None, hf_image_processor_config=fallback)
    assert qwen3_5_vl._get_image_normalization_params(config) == NormParams(
        list(primary.image_mean), list(primary.image_std), primary.rescale_factor
    )


def test_float32_input_keeps_stock_pipeline():
    """Floating-point pixels must not be quantized by the raw device path
    (review example: a constant 128.4 image must survive, not round to 128)."""
    proc = _make_image_processor()
    img: np.ndarray = np.full((56, 56, 3), 128.4, dtype=np.float32)
    out = proc(images=[img], return_tensors="pt", **RAW_KWARGS)
    assert "image_hw" not in out
    assert out["pixel_values"].shape == (16, PATCH_DIM)
    torch.testing.assert_close(out["pixel_values"], torch.full((16, PATCH_DIM), 128.4))


# ---------------------------------------------------------------------------
# Field config gating
# ---------------------------------------------------------------------------


def test_field_config_follows_emitted_keys(monkeypatch):
    """pixel_values/image_hw overrides must only apply to raw outputs."""
    base = {"pixel_values": object()}
    monkeypatch.setattr(
        Qwen3VLMultiModalProcessor,
        "_get_mm_fields_config",
        lambda self, hf_inputs, hf_processor_mm_kwargs: base,
    )
    proc = object.__new__(AscendQwen3_5VLProcessor)

    # Stock output (no image_hw): base mapping returned untouched.
    stock_cfg = proc._get_mm_fields_config({"pixel_values": torch.zeros(16, PATCH_DIM)}, {})
    assert stock_cfg["pixel_values"] is base["pixel_values"]
    assert "image_hw" not in stock_cfg

    # Raw output: pixel_values is remapped and image_hw is batched on CPU.
    proc.info = SimpleNamespace(get_hf_config=lambda: SimpleNamespace(vision_config=SimpleNamespace(in_channels=C)))
    raw_cfg = proc._get_mm_fields_config({"image_hw": torch.tensor([[56, 56], [28, 56]])}, {})
    assert raw_cfg["pixel_values"] is not base["pixel_values"]
    assert "image_hw" in raw_cfg


# ---------------------------------------------------------------------------
# EVS video placeholder replacement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enable_evs", [True, False], ids=["evs", "stock"])
@pytest.mark.parametrize("upstream_bare_only", [True, False], ids=["transformers-lt-5.25", "transformers-ge-5.25"])
def test_evs_replaces_complete_video_placeholder(monkeypatch, enable_evs, upstream_bare_only):
    """EVS frame wrappers must replace, not nest inside, Qwen3.5's wrapper."""
    vision_start, video_pad, vision_end = 10, 11, 12
    hf_config = SimpleNamespace(
        vision_start_token_id=vision_start,
        video_token_id=video_pad,
        vision_end_token_id=vision_end,
    )
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [{"<0.0 seconds>": 101, "<1.0 seconds>": 201}[text]])
    info = SimpleNamespace(
        ctx=SimpleNamespace(
            tokenizer=tokenizer,
            get_mm_config=lambda: SimpleNamespace(get_video_pruning_spec=lambda: ("evs", 0.75) if enable_evs else None),
        ),
        get_data_parser=lambda: None,
        get_hf_config=lambda: hf_config,
        get_hf_processor=lambda **kwargs: SimpleNamespace(image_token_id=13),
        get_image_processor=lambda **kwargs: SimpleNamespace(merge_size=1),
        get_tokenizer=lambda: tokenizer,
    )
    monkeypatch.setattr(Qwen3VLMultiModalProcessor, "_expands_only_video_token", upstream_bare_only)
    proc = AscendQwen3_5VLProcessor(info, dummy_inputs=None)
    # Enabling EVS on one processor must not change the default for other engines.
    assert AscendQwen3_5VLProcessor._expands_only_video_token is upstream_bare_only
    out_mm_kwargs = {
        "video": [
            {
                "video_grid_thw": SimpleNamespace(data=torch.tensor([2, 1, 2])),
                "timestamps": SimpleNamespace(data=[0.0, 1.0]),
            }
        ],
    }

    updates = proc._get_prompt_updates(None, {}, out_mm_kwargs)
    assert [u.target for u in updates if u.modality == "image"] == [[13]]
    video_updates = [u.resolve(0) for u in updates if u.modality == "video"]
    wrapper = [vision_start, video_pad, vision_end]
    second_frame = [] if enable_evs else [video_pad, video_pad]
    frames = [101, vision_start, video_pad, video_pad, vision_end, 201, vision_start, *second_frame, vision_end]

    bare_ids, _ = apply_token_matches([1, video_pad, 2], {"video": [video_updates]})
    assert bare_ids == [1, *frames, 2]
    expanded_ids, _ = apply_token_matches([1, *wrapper, 2], {"video": [video_updates]})
    if not enable_evs and upstream_bare_only:
        # Older HF processors keep the outer markers when pruning is disabled.
        frames = [vision_start, *frames, vision_end]
    assert expanded_ids == [1, *frames, 2]


# ---------------------------------------------------------------------------
# Encoder graph path: slice first, preprocess exactly once
# ---------------------------------------------------------------------------


def _affine_norm(x, dtype):
    """Plain-torch stand-in for the fused input norm (same (x / rescale -
    mean) / std semantics, uniform per channel). The tests verify the model's
    orchestration (exactly-once slicing/normalization); the real normalizer
    is upstream code exercised by the e2e tests. Constructing the real
    CustomOp here would also require a vllm config context."""
    return ((x / 255.0 - 0.5) / 0.25).to(dtype)


class _CountingNorm:
    def __init__(self):
        self.inner = _affine_norm
        self.calls = 0

    def __call__(self, x, dtype):
        self.calls += 1
        return self.inner(x, dtype)


class _StubVLModel(_AscendVLPreprocessMixin):
    """CPU stub exposing only the machinery the mixin methods rely on."""

    def __init__(self, device_do_normalize=True):
        self._c, self._ps, self._tps, self._ms = C, PS, TPS, MS
        self.model_config = SimpleNamespace(
            multimodal_config=SimpleNamespace(mm_device_do_normalize=device_do_normalize)
        )
        self.visual = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
        self.use_data_parallel = False
        self.counting_norm = _CountingNorm()
        self.input_norm = self.counting_norm
        self.image_input_norm = self.counting_norm

    def get_input_modality(self, mm_kwargs):
        if "image_grid_thw" in mm_kwargs:
            return "image"
        if "video_grid_thw" in mm_kwargs:
            return "video"
        raise AssertionError("This line should be unreachable.")

    def _get_grid_thw_by_modality(self, mm_kwargs):
        grid_thw = mm_kwargs[f"{self.get_input_modality(mm_kwargs)}_grid_thw"]
        if not isinstance(grid_thw, list):
            grid_thw = grid_thw.tolist()
        return grid_thw


def _raw_image_mm_kwargs():
    """Two raw images: 56x56 (grid [1,4,4]) and 28x56 (grid [1,2,4])."""
    torch.manual_seed(0)
    hw = [(56, 56), (28, 56)]
    flat = torch.randint(0, 256, (sum(C * h * w for h, w in hw),), dtype=torch.uint8)
    return {
        "pixel_values": flat,
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 4]]),
        "image_hw": torch.tensor(hw),
    }


def _instrument_preprocess(stub):
    calls = []
    orig = stub._resize_and_patchify

    def wrapped(image_input, grid_thw):
        calls.append(image_input["pixel_values"].numel())
        return orig(image_input, grid_thw)

    stub._resize_and_patchify = wrapped
    return calls


def test_select_slices_raw_payload_before_preprocess():
    """Each sub-batch selection must preprocess only its own items, not the
    whole batch (two images split into two sub-batches -> two resizes)."""
    stub = _StubVLModel()
    seen = _instrument_preprocess(stub)
    mm_kwargs = _raw_image_mm_kwargs()

    first = stub.select_encoder_cudagraph_items(mm_kwargs, [0])
    assert seen == [C * 56 * 56]  # only image 0
    assert first["pixel_values"].shape == (4 * 4, PATCH_DIM)
    assert first[_DEVICE_PREPROCESS_DONE]

    second = stub.select_encoder_cudagraph_items(mm_kwargs, [1])
    assert seen == [C * 56 * 56, C * 28 * 56]  # only image 1
    assert second["pixel_values"].shape == (2 * 4, PATCH_DIM)


def test_select_raw_empty_indices():
    stub = _StubVLModel()
    seen = _instrument_preprocess(stub)
    out = stub.select_encoder_cudagraph_items(_raw_image_mm_kwargs(), [])
    assert seen == []
    assert out["pixel_values"].shape == (0, PATCH_DIM)
    assert out["image_grid_thw"] == []


def test_select_repack_never_renormalizes():
    """The DP path re-selects from an already-selected dict: the raw branch is
    not retried and normalization is applied exactly once."""
    stub = _StubVLModel()
    mm_kwargs = _raw_image_mm_kwargs()

    selected = stub.select_encoder_cudagraph_items(mm_kwargs, [0, 1])
    assert stub.counting_norm.calls == 1

    # Repack the already-processed sub-batch (image-format dict, marker set).
    repacked = stub.select_encoder_cudagraph_items(selected, [1])
    assert stub.counting_norm.calls == 1  # no second normalization
    torch.testing.assert_close(
        repacked["pixel_values"],
        selected["pixel_values"][16:],  # image 1 occupies patches 16..23
    )


def test_select_stock_images_normalized_exactly_once():
    """Stock patchified inputs (e.g. do_resize=False fallback) arrive
    unnormalized when mm_device_do_normalize is enabled; the selector
    normalizes once and re-packing does not normalize again."""
    torch.manual_seed(0)
    stub = _StubVLModel(device_do_normalize=True)
    raw = torch.randint(0, 256, (24, PATCH_DIM), dtype=torch.float32)
    mm_kwargs = {
        "pixel_values": raw,
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 4]]),
    }
    selected = stub.select_encoder_cudagraph_items(mm_kwargs, [0])
    assert stub.counting_norm.calls == 1
    expected = stub.counting_norm.inner(raw[:16], torch.float32)
    torch.testing.assert_close(selected["pixel_values"], expected)
    assert selected[_DEVICE_PREPROCESS_DONE]

    repacked = stub.select_encoder_cudagraph_items(selected, [0])
    assert stub.counting_norm.calls == 1
    torch.testing.assert_close(repacked["pixel_values"], selected["pixel_values"])


def test_select_stock_images_flag_off_skips_normalization():
    """mm_device_do_normalize disabled: CPU already normalized; the selector
    must pass the patches through untouched."""
    torch.manual_seed(0)
    stub = _StubVLModel(device_do_normalize=False)
    raw = torch.randn(24, PATCH_DIM)
    mm_kwargs = {
        "pixel_values": raw,
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 4]]),
    }
    selected = stub.select_encoder_cudagraph_items(mm_kwargs, [1])
    assert stub.counting_norm.calls == 0
    torch.testing.assert_close(selected["pixel_values"], raw[16:])


def test_select_videos_normalized_exactly_once():
    """Video patches are normalized exactly once across selection and
    re-packing (graph replay and eager fallback reuse the selected dict)."""
    torch.manual_seed(0)
    stub = _StubVLModel(device_do_normalize=True)
    raw = torch.randint(0, 256, (24, PATCH_DIM), dtype=torch.float32)
    mm_kwargs = {
        "pixel_values_videos": raw,
        "video_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 4]]),
    }
    selected = stub.select_encoder_cudagraph_items(mm_kwargs, [0, 1])
    assert stub.counting_norm.calls == 1
    expected = stub.counting_norm.inner(raw, torch.float32)
    torch.testing.assert_close(selected["pixel_values_videos"], expected)

    # Nested selection (replay buffers / eager fallback / DP re-pack).
    repacked = stub.select_encoder_cudagraph_items(selected, [1])
    assert stub.counting_norm.calls == 1
    torch.testing.assert_close(repacked["pixel_values_videos"], selected["pixel_values_videos"][16:])


def test_select_videos_flag_off_skips_normalization():
    torch.manual_seed(0)
    stub = _StubVLModel(device_do_normalize=False)
    raw = torch.randn(24, PATCH_DIM)
    mm_kwargs = {
        "pixel_values_videos": raw,
        "video_grid_thw": torch.tensor([[1, 2, 4]]),
    }
    selected = stub.select_encoder_cudagraph_items(mm_kwargs, [0])
    assert stub.counting_norm.calls == 0
    torch.testing.assert_close(selected["pixel_values_videos"], raw[: 2 * 4])


# ---------------------------------------------------------------------------
# Eager path: normalize exactly once in every configuration
# ---------------------------------------------------------------------------


def test_process_image_input_raw_path_normalizes_once():
    stub = _StubVLModel()
    stub._run_visual = lambda pixel_values, grid_thw: pixel_values
    seen = _instrument_preprocess(stub)
    out = stub._process_image_input(
        {
            "type": "pixel_values",
            "pixel_values": torch.randint(0, 256, (C * 56 * 56,), dtype=torch.uint8),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "image_hw": torch.tensor([[56, 56]]),
        }
    )
    assert seen == [C * 56 * 56]
    assert stub.counting_norm.calls == 1
    assert out.shape == (16, PATCH_DIM)


def test_process_image_input_stock_path_normalizes_once():
    """Stock patches (device normalize on -> CPU skipped rescale/normalize):
    the model-side normalizer must run exactly once."""
    stub = _StubVLModel(device_do_normalize=True)
    stub._run_visual = lambda pixel_values, grid_thw: pixel_values
    raw = torch.randint(0, 256, (16, PATCH_DIM), dtype=torch.float32)
    out = stub._process_image_input(
        {
            "type": "pixel_values",
            "pixel_values": raw,
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "image_hw": None,
        }
    )
    assert stub.counting_norm.calls == 1
    expected = stub.counting_norm.inner(raw, torch.float32)
    torch.testing.assert_close(out, expected)


def test_process_video_input_normalizes_once():
    stub = _StubVLModel()
    stub._run_visual = lambda pixel_values, grid_thw: pixel_values
    raw = torch.randint(0, 256, (8, PATCH_DIM), dtype=torch.float32)
    stub._process_video_input(
        {
            "type": "pixel_values_videos",
            "pixel_values_videos": raw,
            "video_grid_thw": torch.tensor([[1, 2, 4]]),
        }
    )
    assert stub.counting_norm.calls == 1


def test_resize_and_patchify_empty_input():
    stub = _StubVLModel()
    out = stub._resize_and_patchify(
        {
            "pixel_values": torch.zeros(0, dtype=torch.uint8),
            "image_hw": torch.zeros((0, 2), dtype=torch.long),
        },
        torch.zeros((0, 3), dtype=torch.long),
    )
    assert out.shape == (0, PATCH_DIM)


class _ReachedPatchEmbed(Exception):
    """Stop the real upstream ViT forward before allocating transformer layers."""


class _VisionNormProbe:
    device = torch.device("cpu")
    dtype = torch.float16

    def __init__(self, norm):
        self.input_norm = norm
        self.seen = None

    def patch_embed(self, pixels):
        self.seen = pixels
        raise _ReachedPatchEmbed

    def __call__(self, *args, **kwargs):
        return Qwen3_VisionTransformer.forward(self, *args, **kwargs)


def _initialized_norm_probe(enabled, **processor_config):
    """Run the real Ascend constructor over a small upstream-model stand-in."""

    class ModelBase:
        def __init__(self, *, vllm_config, prefix):
            self.model_config = SimpleNamespace(
                multimodal_config=SimpleNamespace(mm_device_do_normalize=enabled), **processor_config
            )
            self.config = SimpleNamespace(
                vision_config=SimpleNamespace(
                    in_channels=C, patch_size=PS, temporal_patch_size=TPS, spatial_merge_size=MS
                )
            )
            if processor_config:
                input_norm = build_mm_input_norm(self.model_config)
            else:
                input_norm = _CountingNorm() if enabled else IdentityInputNorm()
            self.visual = _VisionNormProbe(input_norm)
            self.use_data_parallel = False

        get_input_modality = _StubVLModel.get_input_modality
        _get_grid_thw_by_modality = _StubVLModel._get_grid_thw_by_modality

    class Model(_AscendVLPreprocessMixin, ModelBase):
        pass

    return Model(vllm_config=None, prefix="model")


@pytest.mark.parametrize("path", ["image", "video", "raw_image", "graph_image", "graph_video", "graph_raw_image"])
@pytest.mark.parametrize("enabled", [True, False])
def test_normalization_through_upstream_vision(path, enabled):
    """Exercise constructor + preprocessing + real upstream ViT normalization.

    Earlier tests replaced _run_visual, hiding v0.32's second normalization.
    Stop at patch embedding and check the actual values and dtype it receives.
    """
    if "raw" in path and not enabled:
        pytest.skip("Raw uint8 offload is only selected with device normalization enabled")
    model = _initialized_norm_probe(enabled)
    video = "video" in path
    pv_key = "pixel_values_videos" if video else "pixel_values"
    grid_key = "video_grid_thw" if video else "image_grid_thw"
    pixels = torch.full((16, PATCH_DIM), 255.0)
    expected = _affine_norm(pixels, model.visual.dtype)
    inputs = {pv_key: pixels if enabled else expected.float(), grid_key: torch.tensor([[1, 4, 4]])}
    if "raw" in path:
        inputs[pv_key] = torch.full((C * 56 * 56,), 255, dtype=torch.uint8)
        inputs["image_hw"] = torch.tensor([[56, 56]])

    with pytest.raises(_ReachedPatchEmbed):
        if path.startswith("graph"):
            selected = model.select_encoder_cudagraph_items(inputs, [0])
            # The graph manager can select the same items again for DP packing.
            selected = model.select_encoder_cudagraph_items(selected, [0])
            model.visual(selected[pv_key], grid_thw=selected[grid_key])
        elif video:
            model._process_video_input({"type": pv_key, **inputs})
        else:
            model._process_image_input({"type": pv_key, **inputs})

    torch.testing.assert_close(model.visual.seen, expected)
    assert model.visual.seen.dtype == model.visual.dtype
    if enabled:
        assert model.input_norm.calls == 1


@pytest.mark.parametrize("select_for_graph", [False, True])
@pytest.mark.parametrize(
    ("mean", "std", "do_normalize", "rescale_factor", "dtype"),
    [
        pytest.param(0.5, 0.5, True, 1 / 255, torch.bfloat16, id="qwen-default"),
        pytest.param(0.0, 1.0, True, 1 / 255, torch.float32, id="neutral-normalize-fp32"),
        pytest.param(0.0, 1.0, False, 1 / 255, torch.float32, id="rescale-only-fp32"),
        pytest.param(0.0, 1.0, True, 0.9, torch.bfloat16, id="neutral-normalize-bf16"),
        pytest.param(0.0, 1.0, False, 0.9, torch.bfloat16, id="rescale-only-bf16"),
    ],
)
def test_image_normalization_matches_hf_at_patch_embed(
    tmp_path, select_for_graph, mean, std, do_normalize, rescale_factor, dtype
):
    proc = _make_image_processor(
        image_mean=[mean] * C, image_std=[std] * C, do_normalize=do_normalize, rescale_factor=rescale_factor
    )
    proc.save_pretrained(tmp_path)
    with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
        config = VllmConfig()
    with set_current_vllm_config(config):
        model = _initialized_norm_probe(
            True, model=str(tmp_path), revision=None, hf_image_processor_config=proc.to_dict()
        )
    model.visual.dtype = dtype
    pixels = (torch.arange(C * 56 * 56) % 256).to(torch.uint8).reshape(C, 56, 56)
    raw = proc(images=pixels, return_tensors="pt", **RAW_KWARGS)
    expected = proc(images=pixels, return_tensors="pt")["pixel_values"].to(dtype)

    with pytest.raises(_ReachedPatchEmbed):
        if select_for_graph:
            selected = model.select_encoder_cudagraph_items(raw, [0])
            model.visual(selected["pixel_values"], grid_thw=selected["image_grid_thw"])
        else:
            model._process_image_input({"type": "pixel_values", **raw})

    torch.testing.assert_close(model.visual.seen, expected, rtol=0, atol=0)
