# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.ops.tilelang.qsfa import packed_fp8_attention as qsfa

SCALE = 0.0625


@pytest.fixture
def registry(monkeypatch, request):
    request.addfinalizer(qsfa._qsfa_for_device.cache_clear)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.npu, "get_device_properties", Mock())
    return make_registry(make_mock_vllm_config())


def _bind(decode):
    with patch.object(torch, "device", return_value=torch.device("cpu")):
        return qsfa._bind_qsfa(SCALE, decode=decode)


@pytest.mark.parametrize("decode", [False, True])
def test_qsfa_reuses_warmed_tiles_across_layers_and_dynamic_shapes(monkeypatch, registry, decode):
    torch.npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=32)
    backend = Mock()
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qsfa.packed_fp8_attention_kernel", backend)
    jit = backend.make_qsfa_kernel.return_value
    jit._kernel_cache = {}
    jit.func.parse_args.side_effect = lambda *key: (key, {})
    jit.side_effect = lambda *key: jit._kernel_cache[key]

    with registry.activate():
        target = _bind(decode)
        if not decode:
            peer = _bind(decode=False)
    if decode:
        peer = _bind(decode=True)

    def inputs(rows, ends, width):
        query = torch.empty(rows, 64, 512, dtype=torch.bfloat16)
        kv = torch.empty(4 * len(ends), 128, 1, 528, dtype=torch.float8_e4m3fn)
        indices = torch.empty(rows, 1, 2176, dtype=torch.int32)[..., :width]
        table = torch.arange(kv.size(0), dtype=torch.int32).view(len(ends), 4)
        metadata = SimpleNamespace(
            num_actual_tokens=ends[-1],
            num_prefills=0 if decode else len(ends),
            num_decode_tokens=rows if decode else 0,
            pcp_partitioned=not decode,
            max_seq_len=512,
        )
        ends = torch.tensor(ends, dtype=torch.int32)
        return query, kv, indices, table, ends, torch.full_like(ends, 512), SCALE, metadata

    small = inputs(2, [1, 2], 2051) if decode else inputs(8, [2, 5], 2051)
    assert target(*small) is None
    jit.compile.assert_not_called()
    registry.warmup()
    tiles = (16, 32, 64) if decode else (64,)
    assert set(jit._kernel_cache) == {(SCALE, tile) for tile in tiles}
    launch = jit.compile.return_value
    launch.assert_not_called()

    large = inputs(36, [6, 12, 18, 24, 30, 36], 2176)
    for run, batch, grid in ((target, small, 8), (peer, large, 32)):
        output = run(*batch)
        assert output.shape == batch[0].shape
        assert launch.call_args.args[-1] == grid
        assert launch.call_args.args[2].stride(0) == batch[2].stride(0)

    with patch.object(torch.compiler, "is_compiling", return_value=True):
        assert target(*small) is None
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        assert (target(*small) is not None) == decode
        assert target(*small[:-2], SCALE * 2, small[-1]) is None
    assert launch.call_count == 2 + int(decode)
    assert jit.compile.call_count == len(tiles)
