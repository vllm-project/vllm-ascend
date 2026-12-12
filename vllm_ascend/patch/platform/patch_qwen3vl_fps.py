# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Accept integer per-video ``fps`` lists for Qwen3-VL on v0.34.0.

vLLM PR #68832 widens the per-video ``fps`` split check from ``float`` to
``(int, float)``. The v0.34.0 release tag predates that fix: request or engine
``mm_processor_kwargs`` carrying ``fps=[2, 4]`` fail the ``float`` check, the
list is not split per video, and video processing fails. The verified-main pin
already contains the upstream change.

The fix is applied at ``_merge_and_resolve_mm_processor_kwargs`` because
``_apply_hf_processor_main`` merges configured and request kwargs there before
it validates and splits per-video values. Normalizing homogeneous numeric
lists to floats at that single point covers both sources and the hash path.
Numeric values are unchanged; integer entries become equivalent floats (``2``
-> ``2.0``), which is the accepted difference from the upstream type widening.

The original method is captured in the wrapper's closure so reloading this
module after installation cannot make the wrapper call itself.
"""

from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any

from vllm.model_executor.models.qwen3_vl import Qwen3VLProcessingInfo

from vllm_ascend.utils import vllm_version_is

_PATCH_MARKER = "_vllm_ascend_qwen3vl_fps_patch"
_METHOD_NAME = "_merge_and_resolve_mm_processor_kwargs"


def _normalize_fps_list(value: object) -> object:
    """Convert a homogeneous numeric per-video ``fps`` list to floats."""
    if (
        isinstance(value, list)
        and value
        and isinstance(value[0], (int, float))
        and all(isinstance(item, (int, float)) for item in value)
    ):
        if all(isinstance(item, float) for item in value):
            return value
        return [float(item) for item in value]
    return value


def _normalize_merged_kwargs(merged: dict[str, Any]) -> dict[str, Any]:
    """Normalize ``videos_kwargs.fps`` without mutating the merged mapping."""
    videos_kwargs = merged.get("videos_kwargs")
    if not isinstance(videos_kwargs, Mapping):
        return merged

    fps = videos_kwargs.get("fps")
    normalized = _normalize_fps_list(fps)
    if normalized is fps:
        return merged

    return {**merged, "videos_kwargs": {**videos_kwargs, "fps": normalized}}


def _make_wrapper(
    original: Callable[..., dict[str, Any]],
) -> Callable[..., dict[str, Any]]:
    """Call ``original`` through a closure so a module reload is harmless."""

    @wraps(original)
    def _merge_and_resolve_mm_processor_kwargs(
        self: Qwen3VLProcessingInfo,
        mm_kwargs: Mapping[str, object],
    ) -> dict[str, Any]:
        merged = original(self, mm_kwargs)
        return _normalize_merged_kwargs(merged)

    return _merge_and_resolve_mm_processor_kwargs


def _apply_patch() -> None:
    # Check the marker before capturing the original: on a module reload the
    # class already holds this module's wrapper, and capturing it again would
    # make the wrapper call itself.
    current = getattr(Qwen3VLProcessingInfo, _METHOD_NAME)
    if getattr(current, _PATCH_MARKER, False):
        return

    patched = _make_wrapper(current)
    setattr(patched, _PATCH_MARKER, True)
    setattr(Qwen3VLProcessingInfo, _METHOD_NAME, patched)


# The verified-main pin already contains PR #68832; only v0.34.0 needs it.
if vllm_version_is("0.34.0"):
    _apply_patch()
