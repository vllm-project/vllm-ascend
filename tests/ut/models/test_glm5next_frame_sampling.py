# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.models.glm5next.processor import glm_sample_frame_indices


@pytest.mark.parametrize(
    "count,fps,duration,target,cap,patch,expected",
    [
        (31, 30.0, 1, 2, 2, 2, [0, 30]),  # overflow uses the clip endpoint
        (4, 2.0, 2, 1, 2, 1, [0, 2]),  # exactly at budget: keep greedy picks
        (8, 2.0, 2, 2, 4, 1, [0, 1, 2, 3]),
        (3, 1.0, 3, 3, 12, 2, [0, 1, 2, 2]),  # short clip, odd last frame
        (6, 24.0, 0.25, 2, 16, 2, []),
    ],
)
def test_sample_frame_indices(count, fps, duration, target, cap, patch, expected):
    assert (
        glm_sample_frame_indices(
            count, fps, duration, target_fps=target, max_frame_count=cap, temporal_patch_size=patch
        )
        == expected
    )
