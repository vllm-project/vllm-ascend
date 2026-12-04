# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from vllm_ascend.models.qwen4_exp.union_page_map import collect_union_pages


def test_shared_prefix_and_partial_final_manager_block():
    pages = collect_union_pages([[2, 7], [2, 4]], [257, 384], 256, 4)
    np.testing.assert_array_equal(pages, [8, 9, 16, 28])


def test_missing_manager_block():
    with pytest.raises(ValueError, match="Missing manager block"):
        collect_union_pages([[1]], [257], 256, 4)
