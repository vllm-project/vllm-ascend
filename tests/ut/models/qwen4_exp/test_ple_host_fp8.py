# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEFp8EmbeddingMethod,
)

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


def _finite_e4m3fn_table(rows: int, width: int) -> torch.Tensor:
    finite_bytes = torch.tensor([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8)
    return finite_bytes[torch.arange(rows * width) % len(finite_bytes)].reshape(rows, width).view(torch.float8_e4m3fn)


@pytest.mark.parametrize("shared", [False, True])
def test_global_fp8_host_embedding_allocation_lookup_and_close(monkeypatch, shared):
    from vllm_ascend.models.qwen4_exp import ple_embedding

    method = Qwen4ExpPLEFp8EmbeddingMethod()
    allocations: list[SimpleNamespace] = []
    lookup_calls: list[dict[str, object]] = []

    def allocate(shape, dtype, device, *args):
        assert dtype == torch.float8_e4m3fn
        if shared:
            _group, buffer_name, owner = args
        else:
            buffer_name, owner = args
        pointer = torch.tensor([1234], dtype=torch.int64)
        owner.register_buffer(f"{buffer_name}_ptrs", pointer, persistent=False)
        owner_buf = SimpleNamespace(
            tensor=torch.empty(shape, dtype=dtype),
            ptrs=pointer,
            close=Mock(),
        )
        allocations.append(owner_buf)
        return owner_buf

    def fake_init(self, *args, **kwargs):
        nn.Module.__init__(self)
        self.embedding_dim = 160
        self.embedding_method = method
        self.shard_indices = SimpleNamespace(org_vocab_start_index=10, org_vocab_end_index=14)
        method.create_weights(self, 160, [4], 160, 4, torch.bfloat16)

    def fake_lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False, is_fp8=False):
        lookup_calls.append(
            dict(
                ptrs=ptrs,
                shape=tuple(output.shape),
                dtype=output.dtype,
                start=start,
                end=end,
                global_rows=global_rows,
                is_fp8=is_fp8,
            )
        )
        owned = (ids >= start) & (ids < end)
        decoded = allocations[0].tensor[(ids - start).clamp(0, end - start - 1)].to(torch.bfloat16)
        output.copy_(torch.where(owned.unsqueeze(-1), decoded, 0))

    monkeypatch.setattr(
        ple_embedding, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(ple_embedding, "HostUvaBuffer", allocate)
    monkeypatch.setattr(ple_embedding, "SharedUvaBuffer", allocate)
    monkeypatch.setattr(ple_embedding.torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(ple_embedding.dist, "barrier", Mock())
    monkeypatch.setattr(ple_embedding.ple_lookup, "lookup", fake_lookup)
    monkeypatch.setattr(Qwen4ExpPLEEmbedding, "__init__", fake_init)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)
    engram_cfg = SimpleNamespace(dp_shared_memory=shared)
    monkeypatch.setattr(ple_embedding, "get_current_vllm_config", lambda: SimpleNamespace(engram_config=engram_cfg))
    if shared:
        group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
        monkeypatch.setattr(ple_embedding, "get_engram_dp_group", lambda: group)
        monkeypatch.setattr(ple_embedding, "in_the_same_node_as", lambda _g: [True, True])

    layer = ple_embedding.AscendPLEHostEmbedding(embedding_method=method, params_dtype=torch.bfloat16)
    assert layer._fp8_global is True
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.dtype == torch.float32
    assert len(allocations) == 1

    raw = _finite_e4m3fn_table(4, 160)
    layer.weight.data.view(torch.uint8).copy_(raw.view(torch.uint8))
    scale_val = 1.375
    layer.weight_scale.data.fill_(scale_val)

    ids = torch.tensor([[9, 10, 11, 14]], dtype=torch.int64)
    out = layer._lookup(ids)
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (1, 4, 160)
    assert lookup_calls == [
        dict(
            ptrs=allocations[0].ptrs,
            shape=(1, 4, 160),
            dtype=torch.bfloat16,
            start=10,
            end=14,
            global_rows=False,
            is_fp8=True,
        )
    ]

    dequantized = layer.dequantize(out, torch.bfloat16)
    owned = (ids >= 10) & (ids < 14)
    expected = torch.where(owned.unsqueeze(-1), (raw[(ids - 10).clamp(0, 3)].float() * scale_val).to(torch.bfloat16), 0)
    torch.testing.assert_close(dequantized, expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="prefetch output"):
        layer._lookup(ids, output=torch.empty((1, 4, 320), dtype=torch.bfloat16)[:, :, ::2])

    layer.close_host_offload()
    assert layer.weight is None and layer.weight_scale is None and layer._host_table is None
    allocations[0].close.assert_called_once()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P])
def test_global_fp8_host_rejects_non_a5(monkeypatch, device_type):
    from vllm_ascend.models.qwen4_exp import ple_embedding

    monkeypatch.setattr(ple_embedding, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    method = Qwen4ExpPLEFp8EmbeddingMethod()
    with pytest.raises(NotImplementedError, match="Atlas A5"):
        ple_embedding.AscendPLEHostEmbedding(embedding_method=method, params_dtype=torch.bfloat16)


def test_global_fp8_host_rejects_non_bf16_and_shared_ple(monkeypatch):
    from vllm_ascend.models.qwen4_exp import ple_embedding

    monkeypatch.setattr(
        ple_embedding, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    method = Qwen4ExpPLEFp8EmbeddingMethod()
    with pytest.raises(ValueError, match="BF16 activations"):
        ple_embedding.AscendPLEHostEmbedding(embedding_method=method, params_dtype=torch.float16)

    monkeypatch.setattr(ple_embedding, "get_current_vllm_config", lambda: SimpleNamespace(engram_config=None))
    monkeypatch.setattr(ple_embedding, "shared_ple_config", lambda _cfg: SimpleNamespace(backend="a3"))
    with pytest.raises(ValueError, match="Shared PLE requires BF16"):
        ple_embedding.AscendPLEHostEmbedding(embedding_method=method, params_dtype=torch.bfloat16)


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P])
def test_ple_lookup_fp8_rejects_non_a5_while_bf16_proceeds(monkeypatch, device_type):
    from vllm_ascend.ops.triton.qwen4_exp import ple_lookup

    monkeypatch.setattr(ple_lookup, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    ptrs = torch.zeros(1, dtype=torch.int64)
    ids = torch.zeros((2,), dtype=torch.int64)
    out = torch.empty((2, 160), dtype=torch.bfloat16)

    with pytest.raises(NotImplementedError, match="Atlas A5"):
        ple_lookup.lookup(ptrs, ids, out, 0, 10, 10, is_fp8=True)
    with pytest.raises(NotImplementedError, match="Atlas A5"):
        ple_lookup.lookup(ptrs, ids[:0], out[:0], 0, 10, 10, is_fp8=True)
    # BF16 host lookup remains supported on non-A5 devices.
    ple_lookup.lookup(ptrs, ids[:0], out[:0], 0, 10, 10, is_fp8=False)


def test_ple_lookup_validates_fp8_and_metadata(monkeypatch):
    from vllm_ascend.ops.triton.qwen4_exp import ple_lookup

    monkeypatch.setattr(ple_lookup, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    ptrs = torch.zeros(1, dtype=torch.int64)
    ids = torch.zeros((2,), dtype=torch.int64)
    out = torch.empty((2, 160), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="is_fp8 must be a bool"):
        ple_lookup.lookup(ptrs, ids, out, 0, 10, 10, is_fp8=1)
    with pytest.raises(ValueError, match="does not support global_rows"):
        ple_lookup.lookup(ptrs, ids, out, 0, 10, 10, global_rows=True, is_fp8=True)
    with pytest.raises(ValueError, match="int32 or int64"):
        ple_lookup.lookup(ptrs, ids.float(), out, 0, 10, 10, is_fp8=True)
    with pytest.raises(ValueError, match="contiguous BF16"):
        ple_lookup.lookup(ptrs, ids, torch.empty((2, 320), dtype=torch.bfloat16)[:, ::2], 0, 10, 10, is_fp8=True)
    with pytest.raises(ValueError, match="integers"):
        ple_lookup.lookup(ptrs, ids, out, True, 10, 10, is_fp8=True)
    with pytest.raises(ValueError, match="contiguous 1-D int64"):
        ple_lookup.lookup(ptrs.int(), ids, out, 0, 10, 10, is_fp8=True)
    with pytest.raises(ValueError, match="cover the requested row range"):
        ple_lookup.lookup(ptrs, ids, out, 0, 20, 10, is_fp8=True)
    with pytest.raises(ValueError, match="on an NPU"):
        ple_lookup.lookup(ptrs, ids, out, 0, 10, 10, is_fp8=True)
    # Empty IDs exit cleanly on A5 after metadata checks without launching Triton.
    ple_lookup.lookup(ptrs, ids[:0], out[:0], 0, 10, 10, is_fp8=True)
