# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Model-specific mapping from a processor output to a ``(t, gh, gw)`` plane.

The similarity cache treats an image as a grid of gray patches: pHash runs a
DCT on the grid and SSIM compares two grids. Turning a processor output into
that grid is model specific:

* which ``BatchFeature`` fields carry the pixel tensor and the patch grid;
* how the flat patch sequence maps onto the 2D grid. Qwen2/3-VL interleave
  ``merge_size x merge_size`` blocks in the flat sequence; most other ViT
  processors emit row-major patches and merge later in the model.
* the normalized pixel range that calibrates SSIM's ``data_range``.

:class:`SimilarityLayout` is the extension point. One implementation covers a
processor family, and :func:`get_similarity_layout` selects one from the HF
config. Supporting a new model means registering a layout, not changing
pHash/SSIM.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .similarity_cache_config import DEFAULT_DATA_RANGE

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalKwargsItem


@dataclass(frozen=True, eq=False)
class SimilarityFeature:
    """One item's pixel tensor and its ``(t, gh, gw)`` patch grid."""

    resized: torch.Tensor
    grid: tuple[int, int, int]


class SimilarityLayout(ABC):
    """Restore one model family's processor output as a gray patch plane."""

    name: str
    merge_size: int
    data_range: float

    @abstractmethod
    def extract(self, item: MultiModalKwargsItem) -> SimilarityFeature | None:
        """Read the pixel tensor and its grid from one multimodal item.

        Returns ``None`` when the item does not carry this layout's fields, so
        the caller skips similarity matching for it instead of guessing.
        """

    @abstractmethod
    def to_gray_planes(self, resized: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor | None:
        """Return ``(t, gh, gw)`` float32 gray planes, or ``None`` on mismatch.

        A mismatch means the tensor does not fit the grid (wrong patch count,
        or ``gh``/``gw`` not divisible by the layout's merge size); the caller
        gives up L2 for that entry, exactly like a cache miss.
        """

    def embedding_width_hint(self, model_config: Any) -> int | None:
        """Return the per-token encoder output width when the family knows it.

        The hint only sizes the persistent receive buffer. Every loaded value
        takes its real width from the stored size, so ``None`` falls back to
        the LM embedding width and routes wider values through the temporary
        buffer instead of misshaping them.
        """
        return None


def _tensor_field(item: MultiModalKwargsItem, field_name: str) -> torch.Tensor | None:
    if field_name not in item:
        return None
    data = item[field_name].data
    return data if isinstance(data, torch.Tensor) else None


def _grid_from(data: torch.Tensor, *, temporal: bool) -> tuple[int, int, int] | None:
    values = data.flatten().tolist()
    if not isinstance(values, list):
        # A zero-dim tensor returns a scalar from tolist().
        values = [values]
    if temporal:
        if len(values) < 3:
            return None
        return int(values[0]), int(values[1]), int(values[2])
    if len(values) < 2:
        return None
    return 1, int(values[0]), int(values[1])


class QwenVLSimilarityLayout(SimilarityLayout):
    """Qwen2/2.5/3-VL processor output.

    ``pixel_values`` is ``(t * gh * gw, patch_dim)`` and its flat order is
    ``(t, gh/m, gw/m, m, m)``: the inverse of the HF processor's merge
    permutation restores the 2D patch planes.
    """

    name = "qwen_vl"
    # (pixel tensor field, grid field) pairs: image first, then video.
    _FIELD_PAIRS = (
        ("pixel_values", "image_grid_thw"),
        ("pixel_values_videos", "video_grid_thw"),
    )

    def __init__(self, merge_size: int = 2, data_range: float = DEFAULT_DATA_RANGE) -> None:
        if merge_size <= 0:
            raise ValueError(f"merge_size must be positive, got {merge_size}")
        self.merge_size = int(merge_size)
        self.data_range = float(data_range)

    def extract(self, item: MultiModalKwargsItem) -> SimilarityFeature | None:
        for pixel_field, grid_field in self._FIELD_PAIRS:
            resized = _tensor_field(item, pixel_field)
            if resized is None:
                continue
            grid_tensor = _tensor_field(item, grid_field)
            if grid_tensor is None:
                continue
            grid = _grid_from(grid_tensor, temporal=True)
            if grid is not None:
                return SimilarityFeature(resized=resized, grid=grid)
        return None

    def to_gray_planes(self, resized: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor | None:
        t, gh, gw = grid
        merge_size = self.merge_size
        if t <= 0 or gh <= 0 or gw <= 0 or gh % merge_size or gw % merge_size:
            return None
        if resized.numel() == 0 or resized.shape[0] != t * gh * gw:
            return None
        x = (
            resized.detach()
            .to(dtype=torch.float32)
            .reshape(t, gh // merge_size, gw // merge_size, merge_size, merge_size, -1)
        )
        return x.permute(0, 1, 3, 2, 4, 5).reshape(t, gh, gw, -1).mean(dim=-1)

    def embedding_width_hint(self, model_config: Any) -> int | None:
        # DeepStack packs N extra visual layers on the last dim.
        vision_config = getattr(getattr(model_config, "hf_config", None), "vision_config", None)
        out_hidden_size = getattr(vision_config, "out_hidden_size", None)
        deepstack_indexes = getattr(vision_config, "deepstack_visual_indexes", None)
        if isinstance(out_hidden_size, int) and not isinstance(out_hidden_size, bool) and deepstack_indexes:
            return out_hidden_size * (1 + len(deepstack_indexes))
        return None


class RowMajorPatchSimilarityLayout(SimilarityLayout):
    """Row-major patches with no merge permutation.

    Patch ``i`` already sits at ``(i // gw, i % gw)``: the processor does not
    interleave merge blocks, and any spatial merge happens later in the model
    (for example in an aligner). ``grid_field`` either carries ``(gh, gw)`` per
    image or ``(t, gh, gw)`` when ``temporal_grid`` is set.
    """

    name = "row_major"

    def __init__(
        self,
        *,
        pixel_field: str,
        grid_field: str,
        data_range: float,
        temporal_grid: bool = False,
        merge_size: int = 1,
    ) -> None:
        if merge_size <= 0:
            raise ValueError(f"merge_size must be positive, got {merge_size}")
        self.pixel_field = pixel_field
        self.grid_field = grid_field
        self.temporal_grid = temporal_grid
        self.merge_size = int(merge_size)
        self.data_range = float(data_range)

    def extract(self, item: MultiModalKwargsItem) -> SimilarityFeature | None:
        resized = _tensor_field(item, self.pixel_field)
        if resized is None:
            return None
        grid_tensor = _tensor_field(item, self.grid_field)
        if grid_tensor is None:
            return None
        grid = _grid_from(grid_tensor, temporal=self.temporal_grid)
        if grid is None:
            return None
        return SimilarityFeature(resized=resized, grid=grid)

    def to_gray_planes(self, resized: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor | None:
        t, gh, gw = grid
        if t <= 0 or gh <= 0 or gw <= 0:
            return None
        if resized.numel() == 0 or resized.shape[0] != t * gh * gw:
            return None
        return resized.detach().to(dtype=torch.float32).reshape(t, gh, gw, -1).mean(dim=-1)


class DeepseekV4SimilarityLayout(RowMajorPatchSimilarityLayout):
    """DeepSeek V4/V4.1: ``patches`` plus a per-image ``vit_grid``.

    The processor emits ``(sum(n_vit_h * n_vit_w), 3, p, p)`` patches in
    row-major order and normalizes pixels to ``[-1, 1]``. The spatial
    downsample happens in the aligner, so there is nothing to un-permute.
    """

    name = "deepseek_v4"

    def __init__(self) -> None:
        super().__init__(
            pixel_field="patches",
            grid_field="vit_grid",
            data_range=2.0,
        )


# Registered at import time before the engine starts and read-only afterwards,
# matching ``register_cache_matcher``. External model support calls
# ``register_similarity_layout()``; nothing mutates the dict while serving.
_SIMILARITY_LAYOUT_FACTORIES: dict[str, Callable[[], SimilarityLayout]] = {}


def register_similarity_layout(model_type_prefix: str, factory: Callable[[], SimilarityLayout]) -> None:
    """Register a layout for model types starting with ``model_type_prefix``."""
    if not isinstance(model_type_prefix, str) or not model_type_prefix:
        raise ValueError("model_type_prefix must be a nonempty string")
    _SIMILARITY_LAYOUT_FACTORIES[model_type_prefix] = factory


def _registered_layout(model_type: str) -> SimilarityLayout | None:
    prefixes = [prefix for prefix in _SIMILARITY_LAYOUT_FACTORIES if model_type.startswith(prefix)]
    if not prefixes:
        return None
    # Longest prefix wins, so a specific model type can override its family.
    return _SIMILARITY_LAYOUT_FACTORIES[max(prefixes, key=len)]()


def get_similarity_layout(hf_config: object) -> SimilarityLayout:
    """Select the layout for ``hf_config``.

    DeepSeek V4/V4.1 flattens its vision fields onto the HF config and uses a
    row-major patch layout. Everything else keeps the Qwen2/3-VL layout, with
    the processor's own ``spatial_merge_size`` when it declares one, so a new
    Qwen-style model needs no entry here.
    """
    model_type = str(getattr(hf_config, "model_type", "") or "")
    registered = _registered_layout(model_type)
    if registered is not None:
        return registered
    if model_type.startswith("deepseek_v4"):
        return DeepseekV4SimilarityLayout()
    vision_config = getattr(hf_config, "vision_config", None)
    merge_size = getattr(vision_config, "spatial_merge_size", None) if vision_config is not None else None
    if isinstance(merge_size, int) and not isinstance(merge_size, bool) and merge_size > 0:
        return QwenVLSimilarityLayout(merge_size=merge_size)
    return QwenVLSimilarityLayout()
