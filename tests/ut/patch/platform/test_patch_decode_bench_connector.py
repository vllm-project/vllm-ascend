# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic history loads must not mutate another live request's pages."""

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.patch.platform.patch_decode_bench_connector import (
    AscendDecodeBenchConnectorWorker as DecodeBenchConnectorWorker,
)
from vllm_ascend.patch.platform.patch_decode_bench_connector import (
    _physical_rows,
    _uses_spec_owned_cache_api,
)

pytestmark = pytest.mark.skipif(not _uses_spec_owned_cache_api(), reason="Spec-owned DecodeBench cache API")


@pytest.mark.parametrize("container", [tuple, list])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int8])
@pytest.mark.parametrize("kernel_pages_per_block", [1, 2, 96])
def test_decode_bench_fills_only_selected_tuple_pages(container, dtype, kernel_pages_per_block):
    rows = 9 * kernel_pages_per_block
    backing = torch.full((rows, 256), 7, dtype=dtype)
    key = backing.as_strided((rows, 4, 4), (256, 4, 1))
    value = backing.as_strided((rows, 2, 8), (256, 8, 1), 32)
    before = backing.clone()
    worker = DecodeBenchConnectorWorker.__new__(DecodeBenchConnectorWorker)
    worker.kv_caches = {"state": container([key, value])}
    worker._fp8_dtypes = {}
    worker._zero_fill_group_ids = set()
    worker.group_to_layers = {0: ["state"]}
    worker._logical_blocks_by_layer = {"state": 9}
    worker.fill_mean = worker.fill_std = 0.0
    worker._make_fill_values = Mock(wraps=worker._make_fill_values)
    worker._fill_blocks(0, [0, 2, 2, 6, -1, 99], 131071)
    selected = [index * kernel_pages_per_block + page for index in [2, 6] for page in range(kernel_pages_per_block)]
    assert torch.all(key[selected] == 0)
    assert torch.all(value[selected] == 0)
    untouched = [index for index in range(rows) if index not in selected]
    torch.testing.assert_close(backing[untouched], before[untouched])
    assert torch.all(backing[selected, 16:32] == 7)
    assert torch.all(backing[selected, 48:] == 7)
    assert worker._make_fill_values.call_count == 4
    assert all(call.args[0] == () for call in worker._make_fill_values.call_args_list)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("ratio", [1, 3])
def test_tensor_fill_expands_logical_blocks_and_preserves_fp8(dtype, ratio):
    cache = torch.full((5 * ratio, 8), 2.0, dtype=dtype)
    worker = DecodeBenchConnectorWorker.__new__(DecodeBenchConnectorWorker)
    worker.kv_caches = {"kv": cache}
    worker._logical_blocks_by_layer = {"kv": 5}
    worker._zero_fill_group_ids = set()
    worker._fp8_dtypes = {}
    worker.group_to_layers = {0: ["kv"]}
    worker.fill_mean, worker.fill_std = 0.5, 0.0
    worker._fill_blocks(0, [0, 2, 2, -1, 5], 1024)
    expected = torch.full((5 * ratio, 8), 2.0)
    expected[2 * ratio : 3 * ratio] = 0.5
    torch.testing.assert_close(cache.float(), expected)


@pytest.mark.parametrize("logical", [0, -1, 3])
def test_invalid_physical_layout_is_rejected(logical):
    with pytest.raises(ValueError, match="logical block count"):
        _physical_rows(torch.empty(8, 2), logical, [1])
