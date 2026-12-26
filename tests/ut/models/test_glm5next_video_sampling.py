# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only checks for the GLM-5.3-Flash video frame sampler."""

import math
import random
import time
import tracemalloc

import numpy as np
import pytest

from vllm_ascend.models.glm5next.processor import (
    GLM_VIDEO_DEFAULT_FPS,
    GLM_VIDEO_DEFAULT_MAX_FRAMES,
    glm_sample_frame_indices,
)


def reference_sample_frame_indices(
    total_frames: int,
    fps: float,
    duration: float,
    *,
    target_fps: float | None = None,
    max_frame_count: int | None = None,
    temporal_patch_size: int = 2,
) -> list[int]:
    """The pre-optimization implementation, kept as the behavior reference."""
    max_frame_idx = total_frames - 1
    if not duration:
        duration = (round(max_frame_idx / fps) + 1) if fps else 0
    if max_frame_count is None:
        max_frame_count = GLM_VIDEO_DEFAULT_MAX_FRAMES
    if target_fps is None:
        target_fps = GLM_VIDEO_DEFAULT_FPS

    extract_t = int(duration * target_fps)
    extract_t = min(extract_t, int(max_frame_count))

    duration_per_frame = 1 / fps
    timestamps = [i * duration_per_frame for i in range(total_frames)]
    max_second = int(duration)

    if total_frames < extract_t:
        frame_indices = [math.floor(_i * total_frames / extract_t) for _i in range(extract_t)]
    else:
        frame_indices = []
        current_second = 0.0
        inv_fps = 1 / (temporal_patch_size * target_fps)
        for frame_index in range(total_frames):
            if timestamps[frame_index] >= current_second:
                current_second += inv_fps
                frame_indices.append(frame_index)
                if current_second >= max_second:
                    break

    if len(frame_indices) < extract_t:
        if len(frame_indices) == 0:
            start, end = 0, max(total_frames - 1, 0)
        else:
            start, end = frame_indices[0], frame_indices[-1]
        frame_indices = np.linspace(start, end, extract_t, dtype=int).tolist()
    elif len(frame_indices) > extract_t:
        frame_indices = np.linspace(0, total_frames - 1, extract_t, dtype=int).tolist()

    seen, uniq = set(), []
    for idx in frame_indices:
        if idx not in seen:
            seen.add(idx)
            uniq.append(int(idx))

    if len(uniq) & 1:
        uniq.append(uniq[-1])

    return uniq


CASES = [
    # clip length, fps, duration
    (900, 30.0, 30.0),  # short clip below the cap
    (48, 24.0, 2.0),  # fewer candidates than extract_t
    (3, 24.0, 2.0),  # floor-sampled short clip
    (1, 24.0, 0.5),
    (600, 23.976, 25.03),  # fractional frame rate
    (1_500, 29.97, 50.05),
    (2_048, 2.0, 1024.0),  # fps below the sampling interval
    (4_095, 12.5, 327.6),  # odd candidate count hits the duplicate terminal frame
    (10, 24.0, 0.0),  # missing duration falls back to the frame count
]

LONG_CLIP = (216_000, 30.0, 7200.0)  # two-hour 30 fps clip, capped by max_frame_count

OVERRIDES = [
    {},
    {"target_fps": 1.0},
    {"target_fps": 4.0, "temporal_patch_size": 4},
    {"max_frame_count": 8},
    {"max_frame_count": 1},
]


@pytest.mark.parametrize("total_frames,fps,duration", CASES)
@pytest.mark.parametrize("overrides", OVERRIDES)
def test_matches_reference_implementation(total_frames, fps, duration, overrides):
    expected = reference_sample_frame_indices(total_frames, fps, duration, **overrides)
    assert glm_sample_frame_indices(total_frames, fps, duration, **overrides) == expected


def test_matches_reference_implementation_on_long_clip_defaults():
    """Every override variant of the long clip hits the cap and takes the same
    full-span linspace fallback, so running the defaults pins the parity once."""
    total_frames, fps, duration = LONG_CLIP
    expected = reference_sample_frame_indices(total_frames, fps, duration)
    assert glm_sample_frame_indices(total_frames, fps, duration) == expected


def test_matches_reference_implementation_on_random_inputs():
    rng = random.Random(20261216)
    for _ in range(200):
        fps = rng.choice([8.0, 12.0, 23.976, 24.0, 25.0, 29.97, 30.0, 60.0])
        duration = rng.uniform(0.0, 120.0)
        total_frames = rng.randint(1, 4 * int(max(duration, 1.0) * fps) + 2)
        target_fps = rng.choice([None, 0.5, 1.0, 2.0, 4.0])
        max_frame_count = rng.choice([None, 1, 3, 8, 16, 64])
        temporal_patch_size = rng.choice([1, 2, 4])
        expected = reference_sample_frame_indices(
            total_frames,
            fps,
            duration,
            target_fps=target_fps,
            max_frame_count=max_frame_count,
            temporal_patch_size=temporal_patch_size,
        )
        assert (
            glm_sample_frame_indices(
                total_frames,
                fps,
                duration,
                target_fps=target_fps,
                max_frame_count=max_frame_count,
                temporal_patch_size=temporal_patch_size,
            )
            == expected
        )


def test_long_clip_does_not_materialize_per_frame_timestamps():
    if tracemalloc.is_tracing():
        pytest.skip("process-wide tracing is already active (e.g. PYTHONTRACEMALLOC=1)")
    tracemalloc.start()
    try:
        glm_sample_frame_indices(216_000, 30.0, 7200.0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The reference allocates one float per source frame (~8 MB here); the walk
    # stops one pick past the output budget, so only the picks are kept.
    assert peak < 512_000


def test_long_clip_walk_is_cheaper_than_the_reference():
    def timed(func):
        best = math.inf
        for _ in range(3):
            start = time.perf_counter()
            func(216_000, 30.0, 7200.0)
            best = min(best, time.perf_counter() - start)
        return best

    assert timed(glm_sample_frame_indices) < timed(reference_sample_frame_indices) / 2
