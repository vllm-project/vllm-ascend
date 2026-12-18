# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
import torch_npu

from vllm_ascend._310p.ops.vocab_parallel_embedding import _make_nz_lookup
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


@torch.inference_mode()
def test_nz_lookup_peak_and_graph_replay():
    torch.npu.config.allow_internal_format = True
    torch.npu.set_compile_mode(jit_compile=False)
    weight = torch.randn(8192, 2048, device="npu", dtype=torch.float16)
    nz = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
    lookup = _make_nz_lookup(nz)
    assert lookup is not None
    assert lookup.blocks.data_ptr() == nz.data_ptr()

    ids = torch.arange(1024, device="npu", dtype=torch.int64)
    expected = torch.nn.functional.embedding(ids, weight)
    lookup(ids)
    torch.npu.synchronize()
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    actual = lookup(ids)
    torch.npu.synchronize()
    # Allow index buffers and allocator rounding, but no second output-sized copy.
    assert torch.npu.max_memory_allocated() - before < 2 * actual.nbytes
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = lookup(ids)
    ids.copy_(ids.flip(0))
    graph.replay()
    torch.testing.assert_close(output, expected.flip(0), atol=0, rtol=0)
