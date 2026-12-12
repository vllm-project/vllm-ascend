# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from types import SimpleNamespace

import pytest

from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    pytest.skip(
        "the Qwen3-VL fps patch is only installed on vLLM v0.34.0",
        allow_module_level=True,
    )

from vllm.model_executor.models.qwen3_vl import Qwen3VLProcessingInfo  # noqa: E402

import vllm_ascend.patch.platform.patch_qwen3vl_fps as patch  # noqa: E402


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([2, 4], [2.0, 4.0]),
        ([2, 4.0], [2.0, 4.0]),
        ([True, False], [1.0, 0.0]),
        ([2.0, 4.0], [2.0, 4.0]),
        (2, 2),
        (2.0, 2.0),
        ([], []),
        (["2", "4"], ["2", "4"]),
        ([2, "4"], [2, "4"]),
        (None, None),
    ],
)
def test_normalize_fps_list(value, expected):
    normalized = patch._normalize_fps_list(value)
    assert normalized == expected
    if isinstance(value, list) and all(isinstance(item, float) for item in value):
        assert normalized is value


def test_merge_rebuilds_only_the_touched_mapping():
    source: dict[str, dict[str, object]] = {
        "videos_kwargs": {"fps": [2, 4], "num_frames": [8, 16]},
        "images_kwargs": {"size": {"shortest_edge": 4}},
    }

    merged = patch._normalize_merged_kwargs(source)

    assert merged["videos_kwargs"] == {"fps": [2.0, 4.0], "num_frames": [8, 16]}
    assert merged["images_kwargs"] is source["images_kwargs"]
    assert source["videos_kwargs"]["fps"] == [2, 4]


def test_merge_keeps_already_float_mapping():
    source = {"videos_kwargs": {"fps": [2.0, 4.0]}}
    assert patch._normalize_merged_kwargs(source) is source


def test_merge_without_videos_kwargs_is_unchanged():
    source = {"images_kwargs": {"size": {"shortest_edge": 4}}}
    assert patch._normalize_merged_kwargs(source) is source


def test_wrapper_calls_original_and_normalizes():
    calls = []

    def fake_original(self, mm_kwargs):
        calls.append((self, mm_kwargs))
        return {"videos_kwargs": {"fps": [2, 4]}}

    wrapper = patch._make_wrapper(fake_original)
    owner = object()
    request_kwargs = {"videos_kwargs": {"fps": [2, 4]}}

    merged = wrapper(owner, request_kwargs)

    assert calls == [(owner, request_kwargs)]
    assert merged["videos_kwargs"]["fps"] == [2.0, 4.0]


def test_base_method_is_patched_once():
    method = Qwen3VLProcessingInfo.__dict__[patch._METHOD_NAME]
    assert getattr(method, patch._PATCH_MARKER, False)

    patch._apply_patch()

    assert Qwen3VLProcessingInfo.__dict__[patch._METHOD_NAME] is method


def test_reload_keeps_installed_wrapper_usable():
    installed = Qwen3VLProcessingInfo.__dict__[patch._METHOD_NAME]

    importlib.reload(patch)

    assert Qwen3VLProcessingInfo.__dict__[patch._METHOD_NAME] is installed

    def fake_get_merged(mm_kwargs, *, supported_mm_processor_kwargs):
        del mm_kwargs, supported_mm_processor_kwargs
        return {"videos_kwargs": {"fps": [2, 4]}}

    owner = SimpleNamespace(
        ctx=SimpleNamespace(get_merged_mm_kwargs=fake_get_merged),
        supported_mm_processor_kwargs={},
    )

    merged = installed(owner, {})

    assert merged["videos_kwargs"]["fps"] == [2.0, 4.0]
