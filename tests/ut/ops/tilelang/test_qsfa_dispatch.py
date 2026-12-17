# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from operator import attrgetter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.tilelang import qsfa_nope as qsfa


@pytest.fixture
def layer(monkeypatch):
    monkeypatch.setattr(qsfa, "HAS_TILELANG", True)
    monkeypatch.setattr(qsfa, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, enforce_eager=False, hf_text_config=SimpleNamespace(index_kpool=4, index_topk=2048)
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=4,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        kv_transfer_config=None,
    )
    return dict(
        config=config,
        scale=0.0625,
        cache_dtype=torch.float8_e4m3fn,
        num_heads=64,
        num_kv_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        is_kimi_k31=False,
    )


@pytest.mark.parametrize(
    ("role", "pcp", "dp", "eager", "expected"),
    [
        ("P", 4, 1, True, "prefill"),
        ("P", 8, 1, True, "prefill"),
        ("P", 8, 1, False, None),
        ("P", 1, 1, True, None),
        ("P", 4, 2, True, None),
        ("D", 8, 4, True, None),
        ("PD", 8, 1, True, None),
        ("", 8, 1, True, None),
        ("D", 1, 8, False, "decode"),
        ("D", 1, 4, True, None),
        ("PD", 1, 1, False, "decode"),
        ("", 1, 1, False, "decode"),
    ],
)
def test_qsfa_eligibility_by_role(layer, role, pcp, dp, eager, expected):
    config = layer["config"]
    if role:
        config.kv_transfer_config = SimpleNamespace(is_kv_consumer="D" in role, is_kv_producer="P" in role)
    config.parallel_config.data_parallel_size = dp
    config.parallel_config.prefill_context_parallel_size = pcp
    config.model_config.enforce_eager = eager
    config.kernel_config.enable_jit_warmup = not eager
    device = torch.device("cpu")
    with (
        patch.object(qsfa, "_qsfa_for_device") as factory,
        patch.object(torch.npu, "current_device", return_value=0),
        patch.object(torch, "device", return_value=device),
    ):
        run = qsfa.initialize_qsfa(**layer)
    if expected is None:
        assert run is None
        factory.assert_not_called()
    else:
        factory.assert_called_once_with(device, expected == "decode")
        assert run is factory.return_value.run


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cache_dtype", torch.int8),
        ("num_heads", 32),
        ("num_kv_heads", 2),
        ("kv_lora_rank", 256),
        ("qk_rope_head_dim", 64),
        ("is_kimi_k31", True),
        ("model_config.dtype", torch.float16),
        ("model_config.hf_text_config.index_topk", 1024),
        ("model_config.hf_text_config.index_kpool", 2),
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.decode_context_parallel_size", 2),
        ("kernel_config.enable_jit_warmup", False),
    ],
)
def test_unsupported_layer_never_registers(layer, field, value):
    if "." in field:
        target, name = field.rsplit(".", 1)
        setattr(attrgetter(target)(layer["config"]), name, value)
    else:
        layer[field] = value
    with patch.object(qsfa, "_qsfa_for_device") as get_kernel:
        assert qsfa.initialize_qsfa(**layer) is None
        get_kernel.assert_not_called()


@pytest.mark.parametrize("has_tilelang,device", [(False, AscendDeviceType.A5), (True, AscendDeviceType.A3)])
def test_unsupported_backend_skips_initialization(layer, monkeypatch, has_tilelang, device):
    monkeypatch.setattr(qsfa, "HAS_TILELANG", has_tilelang)
    monkeypatch.setattr(qsfa, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    with patch.object(qsfa, "_qsfa_for_device") as get_kernel:
        assert qsfa.initialize_qsfa(**layer) is None
        get_kernel.assert_not_called()


@pytest.mark.parametrize(
    ("decode", "prefills", "decodes", "sharded", "max_len", "expected"),
    [
        (False, 1, 0, True, 1023, False),
        (False, 1, 0, True, 1024, True),
        (False, 1, 0, True, 1025, True),
        (False, 0, 2, True, 4096, False),
        (False, 1, 1, True, 4096, False),
        (False, 1, 0, False, 4096, False),
        (True, 0, 2, False, 128, True),
        (True, 1, 0, False, 4096, False),
        (True, 1, 1, False, 4096, False),
        (True, 0, 2, True, 4096, False),
        (True, 0, 1, False, 4096, False),
        (True, 0, 0, False, 4096, False),
    ],
)
def test_batch_selection(decode, prefills, decodes, sharded, max_len, expected):
    metadata = SimpleNamespace(
        num_prefills=prefills,
        num_decode_tokens=decodes,
        uses_pcp_sharded_layout=sharded,
        num_actual_tokens=2,
        max_seq_len=max_len,
    )
    assert qsfa._use_tilelang_batch(metadata, decode=decode) is expected


@pytest.mark.parametrize(("width", "expected"), [(2048, False), (2051, True), (2052, False), (2176, True)])
def test_qsfa_index_views(width, expected):
    device = torch.device("cpu")
    query = torch.empty(2, 64, 512, dtype=torch.bfloat16)
    kv = torch.empty(1, 128, 1, 528, dtype=torch.float8_e4m3fn)
    indices = torch.empty(2, 1, 2176, dtype=torch.int32)[:, :, :width]
    table = torch.empty(2, 3, dtype=torch.int32)
    lengths = torch.empty(2, dtype=torch.int32)
    assert qsfa._supports_layout(device, query, kv, indices, table, lengths, lengths) is expected
    assert not qsfa._supports_layout(device, query, kv, indices[:1].expand_as(indices), table, lengths, lengths)


@pytest.mark.parametrize("cores", [1, 2, 3, 4, 7, 15, 23, 28, 31, 33, 48, 64])
def test_decode_splits_only_into_idle_blocks(monkeypatch, cores):
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device: SimpleNamespace(cube_core_num=cores))
    kernel = qsfa.PackedQsfa(torch.device("cpu"), decode=True)
    keys = kernel.get_warmup_keys(0.0625)
    for rows in range(1, 3 * cores + 1):
        tile, blocks = kernel._launch_shape(rows)
        assert kernel.dispatch(scale=0.0625, head_tile=tile) in keys
        assert blocks == min(rows * (64 // tile), cores)
        assert tile == 64 or blocks == rows * (64 // tile)
        assert tile == 16 or rows * (128 // tile) > cores
