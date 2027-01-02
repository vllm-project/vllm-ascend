# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.distributed.ec_transfer.similarity.memcache_resized_tensor_store import (
    MemcacheResizedTensorStore,
)
from vllm_ascend.distributed.ec_transfer.similarity.similarity_layout import (
    _SIMILARITY_LAYOUT_FACTORIES,
    DeepseekV4SimilarityLayout,
    QwenVLSimilarityLayout,
    RowMajorPatchSimilarityLayout,
    get_similarity_layout,
    register_similarity_layout,
)


def test_row_major_layout_restores_planes_without_permutation():
    t, gh, gw = 2, 3, 4
    layout = RowMajorPatchSimilarityLayout(pixel_field="p", grid_field="g", data_range=1.0, temporal_grid=True)
    resized = torch.arange(t * gh * gw, dtype=torch.float32).reshape(t * gh * gw, 1)

    planes = layout.to_gray_planes(resized, (t, gh, gw))

    assert planes is not None
    torch.testing.assert_close(planes, torch.arange(t * gh * gw, dtype=torch.float32).reshape(t, gh, gw))


def test_layout_choice_changes_the_restored_plane():
    grid = (1, 4, 4)
    resized = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    row_major = RowMajorPatchSimilarityLayout(pixel_field="p", grid_field="g", data_range=1.0, temporal_grid=True)

    # Qwen interleaves merge blocks in the flat sequence, row-major does not:
    # the same tensor must restore to different gray planes.
    assert not torch.equal(
        QwenVLSimilarityLayout().to_gray_planes(resized, grid),
        row_major.to_gray_planes(resized, grid),
    )


def test_deepseek_layout_extracts_patches_and_synthesizes_t():
    patches = torch.zeros(18, 3, 14, 14)
    item = {
        "patches": SimpleNamespace(data=patches),
        "vit_grid": SimpleNamespace(data=torch.tensor([3, 6])),
    }

    extracted = DeepseekV4SimilarityLayout().extract(item)

    assert extracted is not None
    assert extracted.resized is patches
    assert extracted.grid == (1, 3, 6)


def test_qwen_layout_reads_video_fields():
    item = {
        "pixel_values_videos": SimpleNamespace(data=torch.zeros(4, 12)),
        "video_grid_thw": SimpleNamespace(data=torch.tensor([1, 2, 2])),
    }

    extracted = QwenVLSimilarityLayout().extract(item)

    assert extracted is not None
    assert extracted.grid == (1, 2, 2)


def test_get_similarity_layout_dispatches_by_model_family():
    deepseek = get_similarity_layout(SimpleNamespace(model_type="deepseek_v41"))
    assert isinstance(deepseek, DeepseekV4SimilarityLayout)
    assert deepseek.merge_size == 1
    assert deepseek.data_range == 2.0

    qwen = get_similarity_layout(
        SimpleNamespace(model_type="qwen3_vl", vision_config=SimpleNamespace(spatial_merge_size=2))
    )
    assert isinstance(qwen, QwenVLSimilarityLayout)
    assert qwen.merge_size == 2

    unknown = get_similarity_layout(SimpleNamespace(model_type="unknown"))
    assert isinstance(unknown, QwenVLSimilarityLayout)
    assert unknown.merge_size == 2


def test_registered_layout_overrides_builtin_family_and_prefers_longest_prefix():
    family = RowMajorPatchSimilarityLayout(pixel_field="p", grid_field="g", data_range=1.0)
    specific = RowMajorPatchSimilarityLayout(pixel_field="p2", grid_field="g2", data_range=1.0)
    register_similarity_layout("qwen", lambda: family)
    register_similarity_layout("qwen3_vl", lambda: specific)
    try:
        assert get_similarity_layout(SimpleNamespace(model_type="qwen3_vl")) is specific
        assert get_similarity_layout(SimpleNamespace(model_type="qwen2_vl")) is family
    finally:
        _SIMILARITY_LAYOUT_FACTORIES.pop("qwen", None)
        _SIMILARITY_LAYOUT_FACTORIES.pop("qwen3_vl", None)


def test_embedding_width_hint_reports_deepstack_width_only_for_qwen():
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(vision_config=SimpleNamespace(out_hidden_size=8, deepstack_visual_indexes=[0, 1]))
    )
    row_major = RowMajorPatchSimilarityLayout(pixel_field="p", grid_field="g", data_range=1.0)

    assert QwenVLSimilarityLayout().embedding_width_hint(model_config) == 24
    assert row_major.embedding_width_hint(model_config) is None
    assert QwenVLSimilarityLayout().embedding_width_hint(SimpleNamespace(hf_config=None)) is None


def test_store_takes_data_range_from_layout_unless_overridden():
    store = MemcacheResizedTensorStore(MagicMock(), DeepseekV4SimilarityLayout(), "model")
    overridden = MemcacheResizedTensorStore(MagicMock(), DeepseekV4SimilarityLayout(), "model", data_range=3.7)
    try:
        assert store._data_range == 2.0
        assert overridden._data_range == 3.7
    finally:
        store.shutdown()
        overridden.shutdown()


@pytest.mark.parametrize("merge_size", [0, -1])
def test_qwen_layout_rejects_non_positive_merge_size(merge_size):
    with pytest.raises(ValueError, match="merge_size"):
        QwenVLSimilarityLayout(merge_size=merge_size)
