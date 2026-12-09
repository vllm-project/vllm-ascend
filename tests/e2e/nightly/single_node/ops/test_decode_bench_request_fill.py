# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU stores must preserve other requests' synthetic/history cache pages."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.patch.platform.patch_decode_bench_connector import (
    AscendDecodeBenchConnectorWorker,
    _uses_spec_owned_cache_api,
)

pytestmark = pytest.mark.skipif(not _uses_spec_owned_cache_api(), reason="Spec-owned DecodeBench cache API")


def _worker(cache, logical_blocks, *, mean=0.0):
    worker = object.__new__(AscendDecodeBenchConnectorWorker)
    worker.kv_caches = {"layer": cache}
    worker._logical_blocks_by_layer = {"layer": logical_blocks}
    worker.group_to_layers = {0: ["layer"]}
    worker._zero_fill_group_ids = set()
    worker._fp8_dtypes = {}
    worker.fill_mean, worker.fill_std = mean, 0.0
    return worker


@pytest.mark.parametrize("container", [tuple, list])
def test_npu_strided_recurrent_fill_is_request_scoped(container):
    backing = torch.full((18, 256), 7.0, dtype=torch.float32, device="npu")
    key = backing.as_strided((18, 4, 4), (256, 4, 1))
    value = backing.as_strided((18, 2, 8), (256, 8, 1), 32)
    expected = backing.cpu()
    expected[4:6, :16] = expected[12:14, :16] = 0
    expected[4:6, 32:48] = expected[12:14, 32:48] = 0
    _worker(container([key, value]), 9)._fill_blocks(0, [0, 2, 2, 6, -1, 99], 131071)
    torch.testing.assert_close(backing.cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_npu_fp8_fill_preserves_encoding_and_unselected_blocks(dtype):
    source = torch.full((15, 8), 2.0).to(dtype)
    cache = source.to("npu")
    expected = torch.full((15, 8), 2.0)
    expected[6:9] = 0.5
    expected = expected.to(dtype).view(torch.uint8)
    _worker(cache, 5, mean=0.5)._fill_blocks(0, [0, 2, 2, -1, 5], 1024)
    torch.testing.assert_close(cache.view(torch.uint8).cpu(), expected)
