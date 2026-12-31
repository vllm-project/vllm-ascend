# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare prompt replacements with real CPU video preprocessing, without weights."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer  # type: ignore[import-untyped]
from tokenizers.models import WordLevel  # type: ignore[import-untyped]
from transformers import PreTrainedTokenizerFast
from transformers.video_utils import VideoMetadata
from vllm.config import SchedulerConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models.glm4_1v import Glm4vDummyInputsBuilder
from vllm.multimodal.parse import VideoProcessorItems
from vllm.multimodal.processing import InputProcessingContext
from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

from vllm_ascend.models.glm5next.multimodal import Glm5NextMultiModalProcessor, Glm5NextProcessingInfo
from vllm_ascend.models.glm5next.processor import (
    Glm5NextImageProcessor,
    Glm5NextProcessor,
    Glm5NextVideoProcessor,
)
from vllm_ascend.models.glm54.multimodal import Glm54ProcessingInfo


@pytest.fixture
def processor(request):
    tokens = [
        "[UNK]",
        "<|image|>",
        "<|video|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    ]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")))
    hf_processor = Glm5NextProcessor(
        image_processor=Glm5NextImageProcessor(), video_processor=Glm5NextVideoProcessor(), tokenizer=tokenizer
    )
    config = SimpleNamespace(image_start_token_id=3, image_end_token_id=4, video_start_token_id=5, video_end_token_id=6)
    info = object.__new__(getattr(request, "param", Glm5NextProcessingInfo))
    info.ctx = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        get_hf_config=lambda *args, **kwargs: config,
        get_merged_mm_kwargs=lambda kwargs: kwargs,
    )
    info._glm5_next_hf_processor = hf_processor
    result = object.__new__(Glm5NextMultiModalProcessor)
    result.info = info
    return result


def check_video(processor, duration, overrides=None, *, sampled=True, frames=None, indices=None):
    fps = 24.0 if duration <= 60 else 2.0
    count = int(duration * fps) if frames is None else frames
    video = torch.zeros((count, 3, 28, 28), dtype=torch.uint8)
    metadata = dict(
        fps=fps,
        total_num_frames=count,
        duration=duration,
        frames_indices=list(range(count)) if indices is None else indices,
    )
    if sampled is not None:
        metadata["do_sample_frames"] = sampled
    kwargs = {"do_resize": False, **(overrides or {})}
    # Exercise the complete local HF wrapper, including flat/nested kwargs
    # resolution and the actual pixel sampler/patchifier.
    hf = processor.info.get_hf_processor()
    data, pixel_kwargs = processor._get_direct_path_inputs({"videos": [(video, metadata)]}, kwargs)
    output = hf(
        text="<|video|>",
        return_tensors="pt",
        **data,
        **processor.info.ctx.get_merged_mm_kwargs(pixel_kwargs),
    )
    grid = output["video_grid_thw"][0]
    updates = processor._get_prompt_updates(
        {"video": [(video, metadata)]},
        kwargs,
        {"video": [{"video_grid_thw": SimpleNamespace(data=grid)}]},
    )
    replacement = next(update for update in updates if update.modality == "video").replacement(0)
    assert replacement.full[0] == 5 and replacement.full[-1] == 6
    # Each 28x28 frame has one merged embedding with the default merge_size=2.
    assert replacement.full.count(3) == int(grid[0])
    assert int(replacement.is_embed(replacement.full).sum()) == int(grid.prod()) // 4
    return replacement.full, int(grid[0])


@pytest.mark.parametrize("duration", [0.5, 2, 30, 60, 301, 600])
def test_default_sampling_matches_pixel_grid(processor, duration):
    check_video(processor, duration)


@pytest.mark.parametrize(
    "duration,overrides,expected",
    [
        (2, {"fps": 1.0}, 1),
        (2, {"fps": 4.0}, 4),
        (60, {"max_frames": 8}, 4),
        (10, {"max_frame_count_dynamic": 4}, 2),
        (10, {"videos_kwargs": {"max_frame_count_dynamic": 4}}, 2),
        (10, {"max_frames": 8, "max_frame_count_dynamic": 4}, 4),
        (2, {"videos_kwargs": {"fps": 4.0}}, 4),
        (60, {"videos_kwargs": {"max_frames": 8}}, 4),
        (2, {"target_fps": 1.0}, 2),
        (2, {"temporal_patch_size": 4}, 1),
    ],
)
def test_request_overrides_match_pixel_grid(processor, duration, overrides, expected):
    _, grid_t = check_video(processor, duration, overrides)
    assert grid_t == expected


@pytest.mark.parametrize(
    "defaults,overrides,metadata_flag,expected",
    [
        ({"fps": 1.0}, {}, True, 5),
        ({"videos_kwargs": {"max_frame_count_dynamic": 4}}, {}, True, 2),
        ({"videos_kwargs": {"fps": 1.0}}, {"fps": 4.0}, True, 20),
        ({"do_sample_frames": False}, {}, None, 120),
        ({"do_sample_frames": False}, {"do_sample_frames": True}, None, 10),
        ({"do_sample_frames": False}, {}, True, 10),
    ],
)
def test_video_sampling_uses_engine_defaults(processor, defaults, overrides, metadata_flag, expected):
    mm = MultiModalConfig(mm_processor_kwargs=defaults)
    ctx = InputProcessingContext(model_config=SimpleNamespace(get_multimodal_config=lambda: mm), tokenizer=None)
    processor.info.ctx.get_merged_mm_kwargs = ctx.get_merged_mm_kwargs
    _, grid_t = check_video(processor, 10, overrides, sampled=metadata_flag)
    assert grid_t == expected


@pytest.mark.parametrize("count,indices", [(1, [0]), (3, [0, 12, 24]), (4, [0, 0, 12, 12])])
def test_presampled_frames_preserve_padding_and_duplicates(processor, count, indices):
    check_video(processor, 2, {"fps": 4.0}, sampled=False, frames=count, indices=indices)


@pytest.mark.parametrize("frames", [4, 5, 6])
def test_presampled_video_respects_token_budget(frames):
    processor = Glm5NextVideoProcessor()
    budget = 32
    video = torch.zeros(frames, 3, 112, 112, dtype=torch.uint8)
    output = processor(videos=[video], do_sample_frames=False, min_image_tokens=1, max_image_tokens=budget)
    grid = output["video_grid_thw"][0]
    assert int(grid[0]) == (frames + processor.temporal_patch_size - 1) // processor.temporal_patch_size
    assert 0 < int(grid.prod()) // processor.merge_size**2 <= budget


def test_video_patch_expand_factor_override_is_request_local():
    processor = Glm5NextVideoProcessor(min_image_tokens=1)
    video = torch.zeros(2, 3, 28, 28, dtype=torch.uint8)
    expanded = processor(videos=[video], do_sample_frames=False, patch_expand_factor=2)
    default = processor(videos=[video], do_sample_frames=False)

    assert expanded["video_grid_thw"].tolist() == [[1, 4, 4]]
    assert default["video_grid_thw"].tolist() == [[1, 2, 2]]


def test_request_overrides_do_not_leak_between_requests(processor):
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda kwargs: check_video(processor, 2, kwargs)[1], [{"fps": 1.0}, {"fps": 4.0}, {}]))
    assert results == [1, 4, 2]
    vp = processor.info.get_video_processor()
    assert vp.fps == 2 and vp.fps_interval == 2 and vp.max_frame_count_dynamic == 2048


@pytest.mark.parametrize("fps", [None, 0, -1, float("nan"), float("inf")])
def test_invalid_fps_is_rejected(processor, fps):
    with pytest.raises(ValueError, match="positive fps"):
        processor.info._get_video_second_idx_glm46v({"fps": fps}, 1)


def test_empty_sampling_is_rejected(processor):
    with pytest.raises(ValueError, match="selected no frames"):
        processor.info._get_video_second_idx_glm46v({"fps": 24.0, "duration": 0.25, "total_num_frames": 6}, 6)


def test_frame_cap_uses_hf_sampled_indices_for_timestamps(processor):
    # vLLM retains the full video alongside the indices returned by the processor.
    video = torch.zeros(20, 3, 28, 28, dtype=torch.uint8)
    metadata = {"fps": 2.0, "total_num_frames": 20, "duration": 10.0, "frames_indices": list(range(20))}
    output = processor.info.get_hf_processor()(
        text="<|video|>",
        videos=[video],
        video_metadata=[VideoMetadata(**metadata)],
        max_frame_count_dynamic=4,
        return_metadata=True,
        return_tensors="pt",
    )
    indices = output["video_metadata"][0].frames_indices
    items = {"video": VideoProcessorItems([(video, metadata)])}
    overrides = processor._sampled_frame_metadata_overrides(items, output["video_metadata"])
    assert len(indices) == 4
    assert processor._with_video_timestamps({}, items, overrides)["timestamps"] == [[int(i / 2) for i in indices[::2]]]


@pytest.mark.parametrize("extra", [{}, {"frames_indices": None}, {"frames_indices": [0]}])
def test_inconsistent_presampled_metadata_is_rejected(processor, extra):
    metadata = {"fps": 24.0, "do_sample_frames": False, **extra}
    items = {"video": VideoProcessorItems([(torch.zeros(2, 3, 28, 28), metadata)])}
    overrides = processor._sampled_frame_metadata_overrides(items, [SimpleNamespace(**extra)])
    with pytest.raises(ValueError, match="same length"):
        processor._with_video_timestamps({}, items, overrides)


@pytest.mark.parametrize(
    "default_resize,overrides",
    [(True, {"do_resize": False}), (False, {}), (False, {"do_resize": True}), (True, {})],
)
def test_estimated_image_patches_match_preprocessing(default_resize, overrides):
    processor = Glm5NextImageProcessor(do_resize=default_resize)
    image = torch.zeros(3, 28, 28, dtype=torch.uint8)
    estimate = processor.get_number_of_image_patches(28, 28, overrides)
    output = processor(images=[image], return_tensors="pt", **overrides)
    assert estimate == int(output["image_grid_thw"][0].prod())


@pytest.mark.parametrize("height,width,merge_size", [(42, 28, 2), (28, 29, 2), (28, 28, 4)])
def test_unresized_image_requires_complete_merge_blocks(height, width, merge_size):
    processor = Glm5NextImageProcessor()
    kwargs = {"do_resize": False, "merge_size": merge_size}
    expected = f"must be multiples of {processor.patch_size * merge_size}"
    with pytest.raises(ValueError, match=expected):
        processor.get_number_of_image_patches(height, width, kwargs)
    image = torch.zeros(3, height, width, dtype=torch.uint8)
    with pytest.raises(ValueError, match=expected):
        processor(images=[image], **kwargs)


@pytest.mark.parametrize("metadata_only", [False, True])
def test_video_prompt_uses_supplied_timestamps(processor, metadata_only):
    info = processor.info
    info.get_hf_config().vision_config = SimpleNamespace(spatial_merge_size=2)
    mm_config = SimpleNamespace(enable_mm_embeds=True, allow_missing_mm_embeddings=metadata_only)
    info.ctx.model_config = SimpleNamespace(
        multimodal_config=mm_config, get_multimodal_config=lambda: mm_config, get_inputs_embeds_size=lambda: 8
    )
    data = {"video_grid_thw": torch.tensor([[2, 2, 2]]), "timestamps": torch.tensor([[0, 3]])}
    if not metadata_only:
        data["video_embeds"] = torch.zeros(2, 8)
    items = info.get_data_parser().parse_mm_data({"video": data})
    output = {key: SimpleNamespace(data=value[0]) for key, value in data.items() if key != "video_embeds"}
    updates = processor._get_prompt_updates(items, {}, {"video": [output]})
    replacement = next(update for update in updates if update.modality == "video").replacement(0)

    expected = processor.info._placeholder_from_timestamps([0, 3], data["video_grid_thw"][0])
    assert replacement.full == expected
    assert int(replacement.is_embed(replacement.full).sum()) == 2


@pytest.fixture
def profiling_info(processor):
    info = processor.info
    info.get_hf_config().vision_config = SimpleNamespace(patch_size=14, spatial_merge_size=2, temporal_patch_size=2)
    info.ctx.get_merged_mm_kwargs = lambda kwargs: kwargs
    return info


@pytest.mark.parametrize("tokens,expand", [(8000, 1), (1024, 1), (8000, 2)])
def test_image_profile_covers_aligned_token_budget(profiling_info, tokens, expand):
    image_processor = profiling_info.get_image_processor()
    image_processor.max_image_tokens = tokens
    image_processor.patch_expand_factor = expand
    width, height = profiling_info.get_image_size_with_most_features()
    assert width % (28 * expand) == height % (28 * expand) == 0
    assert profiling_info.get_max_image_tokens() == tokens
    if tokens == 8000 and expand == 1:
        assert (width, height) == (2800, 2240)


def test_prime_image_budget_fits_vision_rotary_cache(profiling_info):
    profiling_info.get_image_processor().max_image_tokens = 7919
    width, height = profiling_info.get_image_size_with_most_features()
    # A 7919 x 1 grid would need 15838 rotary positions along the wide axis.
    assert max(width, height) // 14 <= 8192
    assert profiling_info.get_max_image_tokens() == 7918


@pytest.mark.parametrize("processor", [Glm5NextProcessingInfo, Glm54ProcessingInfo], indirect=True)
@pytest.mark.parametrize("options", [{"max_pixels": 100352}, {"videos_kwargs": {"max_image_tokens": 64}}])
def test_video_profile_covers_processor_output(profiling_info, options):
    info = profiling_info
    mm = MultiModalConfig(mm_processor_kwargs=options)
    info.ctx.get_merged_mm_kwargs = mm.merge_mm_processor_kwargs
    info._get_processor_class_name = lambda: "Glm5NextProcessor"
    hf = info.get_hf_processor()
    hf.video_processor.max_image_tokens = 30000
    scheduler = SchedulerConfig(max_model_len=65536, is_encoder_decoder=False, max_num_batched_tokens=4096)
    limits = info.get_mm_max_tokens_per_item(65536, {"video": 1})
    _, capacity = compute_mm_encoder_budget(scheduler, limits)
    output = hf(
        text="<|video|>",
        videos=[torch.zeros(32, 3, 448, 560, dtype=torch.uint8)],
        video_metadata=[VideoMetadata(total_num_frames=32, fps=2, duration=16, frames_indices=list(range(32)))],
        do_sample_frames=False,
        return_tensors="pt",
        **mm.merge_mm_processor_kwargs({"videos_kwargs": {"max_image_tokens": 8192}}),
    )
    tokens = int(output["video_grid_thw"][0].prod()) // hf.video_processor.merge_size**2
    assert tokens == 5120
    assert tokens <= capacity


def test_video_profile_uses_video_alignment(profiling_info):
    profiling_info.get_video_processor().patch_expand_factor = 2
    _, tokens = profiling_info._get_vision_info(image_width=140, image_height=140, num_frames=2)
    assert tokens == 36  # Video aligns to 168 x 168.
    assert profiling_info.get_num_image_tokens(image_width=140, image_height=140) == 25


@pytest.mark.parametrize("pixels", [200704, 401408])
def test_small_pixel_budget_allows_image_only_profiling(profiling_info, pixels):
    profiling_info.ctx.get_merged_mm_kwargs = lambda kwargs: {"max_pixels": pixels, **kwargs}
    builder = Glm4vDummyInputsBuilder(profiling_info)
    data = builder.get_dummy_mm_data(2048, {"image": 1}, {})
    assert len(data["image"]) == 1 and not data["video"]
    assert profiling_info._get_max_video_frames(2048) == 2


def test_image_prompt_update_is_unchanged(processor):
    grid = torch.tensor([1, 4, 4])
    updates = processor._get_prompt_updates({}, {}, {"image": [{"image_grid_thw": SimpleNamespace(data=grid)}]})
    assert next(update for update in updates if update.modality == "image").replacement(0) == [1] * 4


def test_repeated_timestamp_encodings_are_local_to_each_video(processor, monkeypatch):
    info = processor.info
    tokenizer = info.get_tokenizer()
    labels = ["0.0 seconds", "1.0 seconds"]
    tokenizer.add_tokens(labels)
    encode = tokenizer.encode
    expected = [5]
    for label in labels:
        expected.extend(([3, 1, 4] + encode(label, add_special_tokens=False)) * 4)
    expected.append(6)
    calls = []

    def counted(text, **kwargs):
        calls.append(text)
        return encode(text, **kwargs)

    monkeypatch.setattr(tokenizer, "encode", counted)
    video = torch.zeros(16, 3, 28, 28, dtype=torch.uint8)
    metadata = dict(fps=8, frames_indices=list(range(len(video))), do_sample_frames=False)
    for _ in range(2):
        calls.clear()
        assert info._construct_video_placeholder(video, metadata, torch.tensor([8, 2, 2])) == expected
        assert calls == labels


@pytest.mark.parametrize(
    "options,expected_tokens",
    [
        ({"max_pixels": 100352}, 8000),
        ({"max_image_tokens": 64}, 64),
        ({"max_image_tokens": 64, "do_resize": False}, 8000),
        ({"images_kwargs": {"max_image_tokens": 64}}, 64),
        ({"max_pixels": 100352, "max_image_tokens": 128}, 128),
    ],
)
def test_image_profile_uses_processor_token_limit(processor, options, expected_tokens):
    info = processor.info
    info.get_hf_config().vision_config = SimpleNamespace(patch_size=14, spatial_merge_size=2, temporal_patch_size=2)
    info.ctx.get_merged_mm_kwargs = lambda kwargs: {**options, **kwargs}
    hf = info.get_hf_processor()
    image = torch.zeros(3, 224, 448, dtype=torch.uint8)
    grid = hf(text="<|image|>", images=[image], return_tensors="pt", **options)["image_grid_thw"][0]

    # The image processor accepts max_image_tokens and ignores max_pixels.
    assert info.get_max_image_tokens() == expected_tokens
    assert 0 < int(grid.prod()) // hf.image_processor.merge_size**2 <= expected_tokens


@pytest.mark.parametrize("use_hub_id", [False, True])
def test_glm_processor_loads_checkpoint_configs(processor, tmp_path, monkeypatch, use_hub_id):
    # An offline Hub snapshot has no corresponding directory under the model ID.
    revision = "a" * 40
    snapshot = tmp_path / "models--org--glm" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    config = {"image_processor": {"max_image_tokens": 512}, "video_processor": {"max_image_tokens": 240000}}
    (snapshot / "processor_config.json").write_text(json.dumps(config))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    info = processor.info
    info.ctx.tokenizer = info.get_tokenizer()
    info.ctx.model_config = SimpleNamespace(model="org/glm" if use_hub_id else str(snapshot), revision=revision)
    del info._glm5_next_hf_processor

    loaded = info.get_hf_processor()
    assert loaded.tokenizer is info.ctx.tokenizer
    assert loaded.image_processor.max_image_tokens == 512
    assert loaded.video_processor.max_image_tokens == 30000
