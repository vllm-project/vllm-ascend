# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.ops.tilelang import qsfa_nope as qsfa


@pytest.mark.parametrize("decode", [False, True])
def test_qsfa_skips_warmup_without_usable_cores(monkeypatch, request, decode):
    request.addfinalizer(qsfa._qsfa_for_device.cache_clear)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device: SimpleNamespace(cube_core_num=0))
    registry = make_registry(make_mock_vllm_config())
    with registry.activate(), patch.object(torch, "device", return_value=torch.device("cpu")):
        assert qsfa._bind_qsfa(0.0625, decode=decode, enable_jit_warmup=True) is None


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("error", [ImportError, OSError])
def test_unavailable_ascend_backend_skips_registration(monkeypatch, request, decode, error):
    request.addfinalizer(qsfa._qsfa_for_device.cache_clear)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device: SimpleNamespace(cube_core_num=28))
    registry = make_registry(make_mock_vllm_config(enable_jit_warmup=decode))
    with (
        registry.activate(),
        patch.object(torch, "device", return_value=torch.device("cpu")),
        patch.object(qsfa.PackedQsfa, "kernel", side_effect=error("Ascend backend unavailable")) as load,
    ):
        for _ in range(2):
            assert qsfa._bind_qsfa(0.0625, decode=decode, enable_jit_warmup=decode) is None
    load.assert_called_once_with()
    assert len(registry) == 0


@pytest.mark.parametrize(
    ("properties", "blocks"),
    [
        (SimpleNamespace(cube_core_num=28), 28),
        (SimpleNamespace(cube_core_num=32), 32),
        (SimpleNamespace(cube_core_num=40), 37),
        (SimpleNamespace(vector_core_num=48), 24),
        (SimpleNamespace(cube_core_num=0, vector_core_num=54), 27),
    ],
)
@pytest.mark.parametrize(("decode", "runner_warmup"), [(False, False), (False, True), (True, True)])
def test_qsfa_reuses_warmed_tiles_across_layers_and_dynamic_shapes(
    monkeypatch, request, properties, blocks, decode, runner_warmup
):
    request.addfinalizer(qsfa._qsfa_for_device.cache_clear)
    scale = 0.0625
    jit = Mock(_kernel_cache={})
    jit.func.parse_args.side_effect = lambda s, tile: ((s, tile), {})
    jit.side_effect = lambda s, tile: jit._kernel_cache[(s, tile)]
    factory = Mock(return_value=jit)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang.qsfa_nope_kernel",
        SimpleNamespace(make_qsfa_kernel=factory),
    )
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    get_properties = Mock(return_value=properties)
    monkeypatch.setattr(torch.npu, "get_device_properties", get_properties)
    registry = make_registry(make_mock_vllm_config(enable_jit_warmup=runner_warmup))
    with patch.object(torch, "device", return_value=torch.device("cpu")):
        with registry.activate():
            first = qsfa._bind_qsfa(scale, decode=decode, enable_jit_warmup=runner_warmup)
            if not decode:
                second = qsfa._bind_qsfa(scale, decode=False, enable_jit_warmup=runner_warmup)
        if decode:
            second = qsfa._bind_qsfa(scale, decode=True, enable_jit_warmup=True)
    assert first is not None and second is not None

    def inputs(rows, requests, pages, width, stride, columns=qsfa.KEYPOOL_CANDIDATES):
        metadata = SimpleNamespace(
            num_actual_tokens=rows,
            num_prefills=0 if decode else requests,
            num_decode_tokens=rows if decode else 0,
            uses_pcp_sharded_layout=not decode,
            max_seq_len=4096,
        )
        return (
            torch.empty(rows, 64, 512, dtype=torch.bfloat16),
            torch.empty(pages, 128, 1, 528, dtype=torch.float8_e4m3fn),
            torch.empty(rows, 1, stride, dtype=torch.int32)[:, :, :columns],
            torch.empty(requests, width, dtype=torch.int32),
            torch.empty(requests, dtype=torch.int32),
            torch.empty(requests, dtype=torch.int32),
            scale,
            metadata,
        )

    small = inputs(2, 1, 8, 4, 2051)
    if runner_warmup:
        assert first(*small) is None
        assert second(*small) is None
        jit.compile.assert_not_called()
        registry.warmup()
    else:
        assert len(registry) == 0
    factory.assert_called_once_with()
    expected_compiles = [call(scale, tile) for tile in ((16, 32, 64) if decode else (64,))]
    assert jit.compile.call_args_list == expected_compiles
    jit.assert_not_called()
    launch = jit.compile.return_value
    launch.assert_not_called()

    for run, batch, expected, tile in (
        (first, small, 8 if decode else 2, 16 if decode else 64),
        (second, inputs(11, 4, 5, 6, 2176), 22 if decode else 11, 32 if decode else 64),
        (second, inputs(5, 5, 18, 4, 2176, 2176), 20 if decode else 5, 16 if decode else 64),
        (second, inputs(37, 3, 16, 8, 2080), blocks, 64),
    ):
        output = run(*batch)
        jit.assert_called_with(scale, tile)
        assert output is launch.call_args.args[-2]
        assert output.shape == batch[0].shape
        assert launch.call_args.args[2].shape == (batch[0].shape[0], batch[2].shape[-1])
        assert launch.call_args.args[2].stride(0) == batch[2].stride(0)
        assert launch.call_args.args[-1] == expected
    get_properties.assert_called_once_with(small[0].device)

    assert first(*small[:-2], scale * 2, small[-1]) is None
    with patch.object(torch.compiler, "is_compiling", return_value=True):
        assert first(*small) is None
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        assert (first(*small) is not None) == decode
        jit._kernel_cache.clear()
        assert first(*small) is None
    assert launch.call_count == 4 + int(decode)
    assert jit.compile.call_args_list == expected_compiles
