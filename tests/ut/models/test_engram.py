# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Focused tests for the Ascend Engram configuration and storage path."""

import ctypes
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip(
    "vllm.models.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

from vllm.model_executor.model_loader import weight_utils
from vllm.models.deepseek_v41.common import engram as upstream_engram

from vllm_ascend.models.deepseek_v41.engram import embedding as embedding_mod
from vllm_ascend.models.deepseek_v41.engram import npu
from vllm_ascend.models.deepseek_v41.engram.common import engram_gate, load_engram_rotation_block
from vllm_ascend.models.deepseek_v41.engram.hash_state import DEAD_ID, AscendNgramHashState
from vllm_ascend.models.deepseek_v41.engram.parallel import resolve_dp_shared_memory


@pytest.mark.skipif(
    not hasattr(weight_utils, "finalize_model_weights"),
    reason="This vLLM revision does not dispatch module post-load hooks",
)
def test_finalize_ascend_engram_without_gpu_peer_storage():
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    table.weight = weight

    weight_utils.finalize_model_weights(torch.nn.Sequential(table))

    assert table.weight is weight


def test_vmm_allocation_failure_disables_vmm_for_later_layers(monkeypatch):
    group = SimpleNamespace(_engram_local_vmm_available=True)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    device = torch.device
    monkeypatch.setattr(torch, "device", lambda *_args, **_kwargs: device("cpu"))
    vmm = Mock(side_effect=embedding_mod.EngramSharedInitError("all ranks cleaned up"))
    registered = Mock(return_value=SimpleNamespace(tensor=object()))
    monkeypatch.setattr(embedding_mod, "LocalSharedVmmBuffer", vmm)
    monkeypatch.setattr(embedding_mod, "SharedUvaBuffer", registered)

    def layer(local_vmm, checkpoint_layer_id):
        table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
        torch.nn.Module.__init__(table)
        table.part_num_embeddings, table.dim, table.block_size = 8, 64, 32
        table.storage_dtype, table.scale_dtype = torch.int8, torch.float32
        table.cpu_offload, table.local_vmm = True, local_vmm
        table.checkpoint_layer_id = checkpoint_layer_id
        table._offload_pool = None
        table._shared_group, table._shared_pool_spec = group, (None, None, None)
        table._scales_uva = None
        return table

    first = layer(True, 1)
    first._allocate_weights()
    assert not first.local_vmm and group._engram_local_vmm_available is False
    second = layer(embedding_mod.local_vmm_available(group), 14)
    second._allocate_weights()
    assert not second.local_vmm
    assert vmm.call_count == 1
    assert [(call.kwargs["checkpoint_layer_id"], call.args[4]) for call in registered.call_args_list] == [
        (1, "_codes_uva"),
        (1, "_scales_uva"),
        (14, "_codes_uva"),
        (14, "_scales_uva"),
    ]


def test_remote_host_offload_close_retires_reader():
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    reader = Mock()
    table._remote_reader = reader
    table.close_host_offload()
    reader.close.assert_called_once_with()


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("quantized", [False, True])
def test_lookup_overwrites_dirty_output_before_exchange(monkeypatch, tp, dp, tokens, quantized):
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table.dim, table.block_size = 64, 32
    table.n_hash_cols, table.part_n_hash_cols = 24, 24 // tp
    table.head_start = 24 - table.part_n_hash_cols
    table.vocab_start_idx, table.vocab_end_idx = 5, 8
    table.tp_size, table.dp_size = tp, dp
    table._codes_uva = None
    table._offload_pool = None
    codes = torch.arange(3 * 64).reshape(3, 64).remainder(31).sub(15)
    table.weight = torch.nn.Parameter(codes.to(torch.int8 if quantized else torch.bfloat16), requires_grad=False)
    table.weight_scale_inv = torch.nn.Parameter(torch.full((3, 2), 0.125), requires_grad=False) if quantized else None
    # Match the non-contiguous layer slice passed by prepare_engram.
    ids = torch.tensor([-1, 5, 6, 8]).repeat(tokens * dp * 12).reshape(tokens * dp, 2, 24)[:, 1]
    columns = ids[:, table.head_start :]
    owned = (columns >= 5) & (columns < 8)
    local = torch.where(owned, columns - 5, 0)
    expected = (codes[local].float() * (0.125 if quantized else 1)).bfloat16()
    expected = torch.where(owned.unsqueeze(-1), expected, 0)
    original_empty = torch.empty

    def dirty_empty(*args, **kwargs):
        return original_empty(*args, **kwargs).fill_(float("nan"))

    def exchange(out, count):
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        return out[-count:] if count else out[:0]

    def gather(out, dim):
        torch.testing.assert_close(out, expected[:tokens], rtol=0, atol=0)
        return torch.cat([out] * tp, dim=dim)

    monkeypatch.setattr(embedding_mod.torch, "empty", dirty_empty)
    monkeypatch.setattr(embedding_mod, "exchange_engram_rows", exchange)
    monkeypatch.setattr(embedding_mod, "tensor_model_parallel_all_gather", gather)
    result = table.embed_gathered(ids, tokens)
    torch.testing.assert_close(result, torch.cat([expected[:tokens]] * tp, dim=1), rtol=0, atol=0)


@pytest.mark.parametrize("failure", [None, "malloc", "null", "register", "device_pointer"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("offset", [0, 4096, 65535])
def test_host_uva_aligns_registration_and_frees_original_allocation(monkeypatch, failure, dtype, offset):
    alignment, size = 65536, 4096

    class Library:
        def __init__(self):
            self.storage = ctypes.create_string_buffer(size + 4 * alignment)
            base = ctypes.addressof(self.storage)
            self.original = (base + alignment - 1) // alignment * alignment + offset
            self.registered = self.unregistered = self.freed = None
            self.free_count = self.unregister_count = 0

        def aclrtMallocHost(self, output, count, flags):
            assert count == size + alignment - 1
            if failure == "malloc":
                return 1
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p)).contents.value = (
                None if failure == "null" else self.original
            )
            return 0

        def aclrtHostRegisterV2(self, pointer, count, flags):
            assert count == size and pointer.value % alignment == 0
            self.registered = pointer.value
            return 1 if failure == "register" else 0

        def aclrtHostGetDevicePointer(self, pointer, output, flags):
            assert pointer.value == self.registered
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x100000000
            return 1 if failure == "device_pointer" else 0

        def aclrtHostUnregister(self, pointer):
            self.unregistered = pointer.value
            self.unregister_count += 1
            return 0

        def aclrtFreeHost(self, pointer):
            self.freed = pointer.value
            self.free_count += 1
            return 0

    lib = Library()
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    shape = (size // torch.empty((), dtype=dtype).element_size(),)
    owner = torch.nn.Module()
    if failure:
        message = "NULL pointer" if failure == "null" else "failed: rc=1"
        with pytest.raises(RuntimeError, match=message):
            npu.HostUvaBuffer(shape, dtype, "cpu", "_codes_uva", owner)
    else:
        buffer = npu.HostUvaBuffer(shape, dtype, "cpu", "_codes_uva", owner)
        assert buffer.tensor is not None
        assert buffer.tensor.data_ptr() == lib.registered
        assert lib.original <= lib.registered and lib.registered + size <= lib.original + size + alignment - 1
        buffer.tensor.fill_(17)
        value = torch.frombuffer(
            lib.storage, dtype=dtype, count=1, offset=lib.registered - ctypes.addressof(lib.storage)
        )
        assert value.item() == 17
        buffer.close()
        buffer.close()
    if failure in ("malloc", "null"):
        assert lib.registered is lib.unregistered is lib.freed is None
        assert lib.free_count == lib.unregister_count == 0
    else:
        assert lib.unregistered == (None if failure == "register" else lib.registered)
        assert lib.freed == lib.original
        assert lib.free_count == 1
        assert lib.unregister_count == int(failure != "register")


def test_shared_memory_needs_a_local_dp_peer(monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import parallel

    monkeypatch.setattr(parallel, "get_engram_dp_size", lambda: 1)
    assert not resolve_dp_shared_memory(True)
    monkeypatch.setattr(parallel, "get_engram_dp_size", lambda: 2)
    assert resolve_dp_shared_memory(True)
    assert not resolve_dp_shared_memory(False)


@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float32), (torch.float8_e4m3fn, torch.uint8)])
def test_remote_embedding_accepts_quantized_rows_without_allocating_table(monkeypatch, dtype, scale_dtype):
    group = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setattr(embedding_mod, "in_the_same_node_as", lambda group: [True, True])
    monkeypatch.setattr(embedding_mod, "get_tp_group", lambda: SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(embedding_mod, "get_engram_dp_group", lambda: group)
    monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(upstream_engram, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    device = torch.device
    monkeypatch.setattr(torch, "device", lambda *args, **kwargs: device("cpu"))
    table = embedding_mod.AscendParallelEngramEmbedding(
        8, 64, (4, 4), 0, cpu_offload=True, dp_shared_memory=True, storage_dtype=dtype, remote_reader=object()
    )
    assert table.weight.device.type == table.weight_scale_inv.device.type == "meta"
    assert table.weight.dtype == dtype and table.weight_scale_inv.dtype == scale_dtype
    assert table.dp_size == 1 and table._shared_group is group

    with pytest.raises(ValueError, match="Remote Engram requires"):
        embedding_mod.AscendParallelEngramEmbedding(
            8,
            64,
            (4, 4),
            0,
            cpu_offload=True,
            dp_shared_memory=True,
            storage_dtype=torch.bfloat16,
            remote_reader=object(),
        )


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_loader_preserves_checkpoint_shards_across_dp_pcp_tp(tmp_path, monkeypatch, quantized, shared):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    head_sizes = (1, 2, 3, 4, 5, 6, 7, 8)
    source = torch.linspace(-12, 12, 36 * 64).reshape(36, 64).bfloat16()
    codes, scales = npu.quantize_engram_rows(source)
    save_file({key: source}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "model.safetensors"}}))
    if quantized:
        save_file({key: codes, scale_key: scales}, tmp_path / "quant.safetensors")
        (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
            json.dumps({"weight_map": {key: "quant.safetensors", scale_key: "quant.safetensors"}})
        )
    expected = codes if quantized else source
    storage: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor | None]] = {}
    writers, barriers = [], []

    def allocate(table):
        rows = table.part_num_embeddings
        return storage.setdefault(
            (table.vocab_start_idx, table.vocab_end_idx),
            (
                torch.zeros(rows, 64, dtype=expected.dtype),
                torch.zeros(rows, 2, dtype=scales.dtype) if quantized else None,
            ),
        )

    original_load = embedding_mod.AscendParallelEngramEmbedding._load_into_storage

    def load(table, *args):
        writers.append((table.vocab_start_idx, table.vocab_end_idx))
        original_load(table, *args)

    def synchronize(errors, error, *, group):
        assert error is None
        barriers.append(group)
        errors[:] = [None] * len(errors)

    monkeypatch.setattr(embedding_mod.AscendParallelEngramEmbedding, "_allocate_weights", allocate)
    monkeypatch.setattr(embedding_mod.AscendParallelEngramEmbedding, "_load_into_storage", load)
    monkeypatch.setattr(embedding_mod.dist, "all_gather_object", synchronize)
    monkeypatch.setattr(embedding_mod, "in_the_same_node_as", lambda group: [True] * 4)
    monkeypatch.setattr(embedding_mod, "get_tp_group", lambda: SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(embedding_mod, "get_engram_dp_size", lambda: 4)
    shared_ranges = [(0, 10), (10, 36)]
    split_ranges = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 15), (15, 21), (21, 28), (28, 36)]
    loaded_ranges = []
    for dp_rank in range(2):
        for pcp_rank in range(2):
            for tp_rank in range(2):
                group = SimpleNamespace(world_size=4, rank_in_group=dp_rank * 2 + pcp_rank, cpu_group=object())
                monkeypatch.setattr(embedding_mod, "get_engram_dp_group", lambda group=group: group)
                monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_rank", lambda rank=tp_rank: rank)
                monkeypatch.setattr(upstream_engram, "get_engram_dp_group", lambda group=group: group)
                monkeypatch.setattr(upstream_engram, "get_tensor_model_parallel_rank", lambda rank=tp_rank: rank)
                table = embedding_mod.AscendParallelEngramEmbedding(
                    36, 64, head_sizes, 0, cpu_offload=True, dp_shared_memory=shared, storage_dtype=expected.dtype
                )
                start, end = shared_ranges[tp_rank] if shared else split_ranges[tp_rank * 4 + dp_rank * 2 + pcp_rank]
                assert (table.vocab_start_idx, table.vocab_end_idx) == (start, end)
                assert table.dp_size == (1 if shared else 4)
                assert table._shared_group is (group if shared else None)
                table.load_checkpoint(tmp_path, key, chunk_rows=7)
                assert torch.equal(table.weight, expected[start:end])
                if quantized:
                    assert torch.equal(table.weight_scale_inv, scales[start:end])
                loaded_ranges.append((start, end))
    assert sorted(set(loaded_ranges)) == (shared_ranges if shared else split_ranges)
    assert sorted(writers) == (shared_ranges if shared else split_ranges)
    assert len(barriers) == (8 if shared else 0)


@pytest.mark.parametrize(
    "enabled,shared,tp,mode,expected",
    [
        (True, True, 1, "FULL", True),
        (True, True, 1, "NONE", True),
        (False, True, 1, "FULL", False),
        (True, False, 1, "FULL", True),
        (True, True, 2, "FULL", True),
        (True, False, 2, "NONE", True),
        (True, True, 1, "PIECEWISE", False),
    ],
)
def test_preparation_overlap_supports_dp_tp_and_checks_runtime(monkeypatch, enabled, shared, tp, mode, expected):
    from vllm.config import CUDAGraphMode

    from vllm_ascend.models.deepseek_v41 import model as model_module

    model = SimpleNamespace(has_engram=True, _engram_overlap_enabled=enabled, engram_dp_shared_memory=shared)
    monkeypatch.setattr(model_module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(model_module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        model_module, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode[mode])
    )
    assert model_module.DeepseekV41Model._can_overlap_engram_preparation(model) is expected


def test_bf16_gate_without_rotation():
    hidden = torch.ones(2, 4, 64, dtype=torch.bfloat16)
    value = torch.full((2, 64), 0.25, dtype=torch.bfloat16)
    mask = torch.tensor([True, False])
    result = engram_gate(hidden, hidden * 2, value, torch.ones(4, 64), None, mask, 1e-20)
    # Normalized dot is sqrt(64) = 8; the gate applies signed sqrt, then sigmoid.
    expected = (1 + 0.25 * torch.sigmoid(torch.tensor(8.0).sqrt())).bfloat16()
    assert torch.all(result[0] == expected)
    assert torch.equal(result[1], hidden[1])


def test_loader_accepts_distinct_block_diagonal_rotation(tmp_path):
    first = torch.eye(32)
    second = torch.flip(torch.eye(32), dims=(0,))
    rotation = torch.block_diag(first, second)
    rotation_path = tmp_path / "quarot.safetensors"
    save_file({"global_rotation": rotation}, rotation_path)

    blocks = load_engram_rotation_block(str(tmp_path), 64, rotation_path)

    assert blocks.shape == (2, 32, 32)
    torch.testing.assert_close(blocks[0], first)
    torch.testing.assert_close(blocks[1], second)


def test_loader_rejects_invalid_rotation_layouts(tmp_path):
    wrong_shape_path = tmp_path / "wrong_shape.safetensors"
    save_file({"global_rotation": torch.eye(32)}, wrong_shape_path)
    with pytest.raises(ValueError, match="Expected global_rotation shape"):
        load_engram_rotation_block(str(tmp_path), 64, wrong_shape_path)

    dense_path = tmp_path / "dense.safetensors"
    rotation = torch.eye(64)
    rotation[:32, 32:] = 1
    save_file({"global_rotation": rotation}, dense_path)
    with pytest.raises(ValueError, match="requires block-diagonal global rotation"):
        load_engram_rotation_block(str(tmp_path), 64, dense_path)


def test_loader_requires_declared_rotation_file(tmp_path):
    declared_path = tmp_path / "optional" / "quarot.safetensors"
    with pytest.raises(FileNotFoundError, match="QuaRot global rotation"):
        load_engram_rotation_block(str(tmp_path), 64, declared_path)


def test_loader_uses_identity_when_rotation_is_not_declared(tmp_path):
    blocks = load_engram_rotation_block(str(tmp_path), 64)
    torch.testing.assert_close(blocks, torch.eye(32))


def test_gate_accepts_distinct_rotation_blocks():
    first = torch.eye(32)
    second = torch.flip(torch.eye(32), dims=(0,))
    blocks = torch.stack((first, second))
    hidden = torch.arange(2 * 3 * 64, dtype=torch.float32).reshape(2, 3, 64).bfloat16()
    key = torch.linspace(-1.0, 1.0, 2 * 3 * 64).reshape(2, 3, 64).bfloat16()
    value = torch.full((2, 64), 0.25, dtype=torch.bfloat16)
    channel_weight = torch.linspace(0.5, 1.5, 3 * 64).reshape(3, 64)
    mask = torch.tensor([True, False])

    result = engram_gate(hidden, key, value, channel_weight, blocks, mask, 1e-6)

    assert result.shape == hidden.shape
    assert result.dtype == hidden.dtype
    assert not torch.equal(result[0], hidden[0])
    assert torch.equal(result[1], hidden[1])


def _dense_block_diag_engram_gate_ref(
    hidden: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    channel_weight: torch.Tensor,
    dense_rotation: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dim = hidden.shape[-1]
    original = hidden.float() @ dense_rotation.float().T
    key_f = key.float()
    rstd = torch.rsqrt(original.square().mean(-1) + eps) * torch.rsqrt(key_f.square().mean(-1) + eps)
    dot = (original * channel_weight.float() * key_f).sum(-1) * rstd * dim**-0.5
    magnitude = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(torch.signbit(dot), -magnitude, magnitude))
    gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (hidden.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


class _FakeNpuTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self):
        return SimpleNamespace(type="npu")


def _make_ascend_engram(dim: int, hc_mult: int, kv_tensor: torch.Tensor):
    from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram

    layer = object.__new__(AscendEngram)
    torch.nn.Module.__init__(layer)
    layer.dim = dim
    layer.hc_mult = hc_mult
    layer.eps = 1e-6
    layer.wkv = lambda _rows: kv_tensor
    layer.q_weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, hc_mult * dim).reshape(hc_mult, dim).bfloat16())
    layer.k_weight = torch.nn.Parameter(torch.linspace(0.75, 1.25, hc_mult * dim).reshape(hc_mult, dim).bfloat16())
    return layer


def test_loader_3d_rotation_routes_through_a3_fallback_and_matches_dense_matmul(tmp_path, monkeypatch):
    from vllm_ascend.device.hardware_profile import HardwareCapability
    from vllm_ascend.models.deepseek_v41.engram import layer as layer_mod

    torch.manual_seed(0)
    dim, hc_mult, tokens = 64, 3, 4
    first = torch.linalg.qr(torch.randn(32, 32)).Q
    second = torch.linalg.qr(torch.randn(32, 32)).Q
    assert not torch.equal(first, second)
    dense_rotation = torch.block_diag(first, second)
    rotation_path = tmp_path / "quarot.safetensors"
    save_file({"global_rotation": dense_rotation}, rotation_path)

    rotation = load_engram_rotation_block(str(tmp_path), dim, rotation_path)
    assert rotation.shape == (2, 32, 32)

    hidden = torch.randn(tokens, hc_mult, dim, dtype=torch.bfloat16)
    kv = torch.randn(tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16)
    mask = torch.tensor([True, False, True, True])
    layer = _make_ascend_engram(dim, hc_mult, kv)

    fused_mock = Mock(side_effect=AssertionError("3D rotation must not dispatch to fused_engram_gate_a3"))
    monkeypatch.setattr(layer_mod, "fused_engram_gate_a3", fused_mock)
    monkeypatch.setattr(
        layer_mod,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap == HardwareCapability.ENGRAM_ROTATED_GATE),
    )

    out = layer.forward(_FakeNpuTensor(hidden), torch.zeros(tokens, 1), mask, rotation)
    fused_mock.assert_not_called()

    key, value = kv.split([hc_mult * dim, dim], -1)
    expected = _dense_block_diag_engram_gate_ref(
        hidden,
        key.view(tokens, hc_mult, dim),
        value,
        layer.q_weight.float() * layer.k_weight.float(),
        dense_rotation,
        mask,
        layer.eps,
    )
    torch.testing.assert_close(out.as_subclass(torch.Tensor), expected, rtol=0, atol=0)


@pytest.mark.parametrize("block_size,num_blocks", [(16, 4), (64, 2)])
def test_engram_gate_3d_dynamic_block_width_matches_dense_matmul(block_size, num_blocks):
    torch.manual_seed(block_size)
    dim, hc_mult, tokens = num_blocks * block_size, 2, 3
    blocks = torch.stack([torch.linalg.qr(torch.randn(block_size, block_size)).Q for _ in range(num_blocks)])
    dense_rotation = torch.block_diag(*list(blocks))
    hidden = torch.randn(tokens, hc_mult, dim, dtype=torch.bfloat16)
    key = torch.randn(tokens, hc_mult, dim, dtype=torch.bfloat16)
    value = torch.randn(tokens, dim, dtype=torch.bfloat16)
    channel_weight = torch.randn(hc_mult, dim)
    mask = torch.tensor([True, False, True])

    out = engram_gate(hidden, key, value, channel_weight, blocks, mask, 1e-6)
    expected = _dense_block_diag_engram_gate_ref(hidden, key, value, channel_weight, dense_rotation, mask, 1e-6)
    torch.testing.assert_close(out.as_subclass(torch.Tensor), expected, rtol=0, atol=0)


@pytest.mark.parametrize("non_contig_target", ["hidden", "kv"])
def test_a3_dispatch_routes_non_contiguous_inputs_to_reference_fallback(monkeypatch, non_contig_target):
    from vllm_ascend.device.hardware_profile import HardwareCapability
    from vllm_ascend.models.deepseek_v41.engram import layer as layer_mod

    torch.manual_seed(7)
    dim, hc_mult, tokens = 64, 2, 3
    rot_2d = torch.linalg.qr(torch.randn(32, 32)).Q
    hidden_contig = torch.randn(tokens, hc_mult, dim, dtype=torch.bfloat16)
    kv_contig = torch.randn(tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16)
    mask = torch.tensor([True, True, False])

    if non_contig_target == "hidden":
        hidden_in = torch.stack((hidden_contig, torch.zeros_like(hidden_contig)), dim=-1)[..., 0]
        assert hidden_in.stride(-1) != 1
        kv_in = kv_contig
    else:
        hidden_in = hidden_contig
        kv_in = torch.stack((kv_contig, torch.zeros_like(kv_contig)), dim=-1)[..., 0]
        assert kv_in.stride(-1) != 1

    layer = _make_ascend_engram(dim, hc_mult, kv_in)
    fused_mock = Mock(side_effect=AssertionError("non-contiguous input must not dispatch to fused_engram_gate_a3"))
    monkeypatch.setattr(layer_mod, "fused_engram_gate_a3", fused_mock)
    monkeypatch.setattr(
        layer_mod,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap == HardwareCapability.ENGRAM_ROTATED_GATE),
    )

    out = layer.forward(_FakeNpuTensor(hidden_in), torch.zeros(tokens, 1), mask, rot_2d)
    fused_mock.assert_not_called()

    key, value = kv_contig.split([hc_mult * dim, dim], -1)
    expected = engram_gate(
        hidden_contig,
        key.view(tokens, hc_mult, dim),
        value,
        layer.q_weight.float() * layer.k_weight.float(),
        rot_2d,
        mask,
        layer.eps,
    )
    torch.testing.assert_close(out.as_subclass(torch.Tensor), expected, rtol=0, atol=0)


def test_a3_dispatch_keeps_contiguous_2d_rotation_on_fused_kernel(monkeypatch):
    from vllm_ascend.device.hardware_profile import HardwareCapability
    from vllm_ascend.models.deepseek_v41.engram import layer as layer_mod

    dim, hc_mult, tokens = 64, 2, 3
    rot_2d = torch.eye(32)
    hidden = torch.randn(tokens, hc_mult, dim, dtype=torch.bfloat16)
    kv = torch.randn(tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16)
    mask = torch.tensor([True, True, False])
    layer = _make_ascend_engram(dim, hc_mult, kv)
    sentinel = torch.zeros_like(hidden)
    fused_mock = Mock(return_value=sentinel)
    monkeypatch.setattr(layer_mod, "fused_engram_gate_a3", fused_mock)
    monkeypatch.setattr(
        layer_mod,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap == HardwareCapability.ENGRAM_ROTATED_GATE),
    )

    out = layer.forward(_FakeNpuTensor(hidden), torch.zeros(tokens, 1), mask, rot_2d)
    assert out is sentinel
    fused_mock.assert_called_once()


@pytest.mark.parametrize(
    "bad_shape",
    [
        (16, 32),  # non-square 2D
        (0, 0),  # zero-width 2D
        (48, 48),  # non-divisible 2D for dim=64
        (2, 16, 32),  # non-square 3D
        (3, 32, 32),  # num_blocks * block_size != dim
        (2, 0, 0),  # zero-width 3D
        (32,),  # 1D
        (1, 2, 32, 32),  # 4D
    ],
)
def test_engram_gate_and_a3_forward_reject_illegal_rotation_shapes(monkeypatch, bad_shape):
    from vllm_ascend.device.hardware_profile import HardwareCapability
    from vllm_ascend.models.deepseek_v41.engram import layer as layer_mod

    dim, hc_mult, tokens = 64, 2, 2
    hidden = torch.randn(tokens, hc_mult, dim, dtype=torch.bfloat16)
    kv = torch.randn(tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16)
    mask = torch.tensor([True, True])
    bad_rot = torch.zeros(bad_shape)
    layer = _make_ascend_engram(dim, hc_mult, kv)

    fused_mock = Mock(side_effect=AssertionError("illegal rotation must not dispatch to fused_engram_gate_a3"))
    monkeypatch.setattr(layer_mod, "fused_engram_gate_a3", fused_mock)
    monkeypatch.setattr(
        layer_mod,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap == HardwareCapability.ENGRAM_ROTATED_GATE),
    )

    with pytest.raises(ValueError, match="rotation_block"):
        layer.forward(_FakeNpuTensor(hidden), torch.zeros(tokens, 1), mask, bad_rot)
    fused_mock.assert_not_called()


@pytest.mark.parametrize("ndim", [2, 3])
def test_engram_gate_handles_noncontiguous_fp32_hidden(ndim):
    torch.manual_seed(17 + ndim)
    tokens, hc_mult, dim, block_size = 3, 2, 64, 32
    hidden_backing = torch.randn(tokens, hc_mult, dim * 2, dtype=torch.float32)
    hidden_noncontig = hidden_backing[..., ::2]
    assert not hidden_noncontig.is_contiguous()
    assert hidden_noncontig.dtype == torch.float32
    key = torch.randn(tokens, hc_mult, dim, dtype=torch.float32)
    value = torch.randn(tokens, dim, dtype=torch.float32)
    channel_weight = torch.randn(dim, dtype=torch.float32)
    mask = torch.tensor([True, True, False])
    rot = torch.randn(block_size, block_size) if ndim == 2 else torch.randn(dim // block_size, block_size, block_size)

    actual = engram_gate(hidden_noncontig, key, value, channel_weight, rot, mask, 1e-6)
    expected = engram_gate(hidden_noncontig.contiguous(), key, value, channel_weight, rot, mask, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_loader_applies_mxfp8_checkpoint_scales(tmp_path):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    source = torch.linspace(-0.5, 0.5, 19 * 64).reshape(19, 64)
    checkpoint_scale = torch.full((19, 2), 1 / 128, dtype=torch.float32).to(torch.float8_e8m0fnu)
    checkpoint_weight = (source * 128).to(torch.float8_e4m3fn)
    save_file({key: checkpoint_weight, scale_key: checkpoint_scale}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors", scale_key: "model.safetensors"}})
    )
    embedding_mod.preflight_engram_checkpoint(tmp_path, [1])
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table._shared_group = None
    table.vocab_start_idx = 0
    table.vocab_end_idx = 19
    table._offload_pool = None
    table.storage_start_idx, table.storage_end_idx = 0, 19
    table.block_size = 32
    table.weight = torch.nn.Parameter(torch.empty((19, 64), dtype=torch.int8), requires_grad=False)
    table.weight_scale_inv = torch.nn.Parameter(torch.empty((19, 2), dtype=torch.float32), requires_grad=False)
    table.load_checkpoint(tmp_path, key, chunk_rows=7)
    decoded = npu.dequantize_engram_rows(table.weight, table.weight_scale_inv)
    expected = (checkpoint_weight.float().unflatten(-1, (-1, 32)) * checkpoint_scale.float().unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(decoded.float(), expected, rtol=0, atol=0.02)


def _fake_host_library(device_offset):
    class Library:
        def aclrtHostRegisterV2(self, pointer, size, flags):
            return 0

        def aclrtHostGetDevicePointer(self, pointer, out, flags):
            out._obj.value = pointer.value + device_offset
            return 0

        def aclrtHostUnregister(self, pointer):
            return 0

    return Library()


@pytest.fixture
def host_engram_table_on_cpu(monkeypatch):
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table.part_num_embeddings, table.dim, table.block_size = 8, 64, 32
    table.storage_dtype, table.scale_dtype = torch.int8, torch.float32
    table.cpu_offload, table.local_vmm = True, False
    table.checkpoint_layer_id = 14
    table._offload_pool = None
    table._shared_group = None
    table._shared_pool_spec = (None, None, None)
    table._codes_uva = table._scales_uva = None
    device = torch.device("cpu")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(torch, "device", lambda *_: device)
    return table


@pytest.mark.parametrize("rank", [0, 1], ids=["owner", "follower"])
def test_dummy_shared_table_only_owner_initializes_scales(host_engram_table_on_cpu, monkeypatch, rank):
    table = host_engram_table_on_cpu
    table._dummy = True
    table._shared_group = SimpleNamespace(rank_in_group=rank, cpu_group=object())
    codes = torch.zeros((8, 64), dtype=torch.int8)
    scales = torch.full((8, 2), 7.0)
    allocate = Mock(side_effect=[SimpleNamespace(tensor=codes), SimpleNamespace(tensor=scales)])
    monkeypatch.setattr(embedding_mod, "SharedUvaBuffer", allocate)
    barrier = Mock()
    monkeypatch.setattr(embedding_mod.dist, "barrier", barrier)

    table._allocate_weights()

    assert (scales == (1 if rank == 0 else 7)).all()
    barrier.assert_called_once_with(group=table._shared_group.cpu_group)


def test_failed_private_scales_allocation_closes_codes(host_engram_table_on_cpu, monkeypatch):
    table = host_engram_table_on_cpu
    codes = Mock()
    allocate = Mock(side_effect=[codes, RuntimeError("scales allocation failed")])
    monkeypatch.setattr(embedding_mod, "HostUvaBuffer", allocate)
    with pytest.raises(RuntimeError, match="scales allocation failed"):
        table._allocate_weights()
    assert [call.args[3] for call in allocate.call_args_list] == ["_codes_uva", "_scales_uva"]
    codes.close.assert_called_once_with()
    assert table._codes_uva is table._scales_uva is None


@pytest.mark.parametrize("failure", ["register", "end_clock", "codes_cleanup"])
def test_failed_shared_scales_allocation_releases_codes(host_engram_table_on_cpu, monkeypatch, caplog, failure):
    table = host_engram_table_on_cpu
    table._shared_group = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=2)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: (1, 3)[rank])
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(0, error))
    lib = _fake_host_library(0)
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu, "DeviceOperator", SimpleNamespace(host_register_flags=lambda: 0))
    lib.aclrtHostRegisterV2 = Mock(side_effect=[0, 0 if failure == "end_clock" else 207001])
    lib.aclrtHostUnregister = Mock(return_value=0)
    message = "rc=207001"
    if failure == "end_clock":
        caplog.set_level(logging.INFO, logger=npu.logger.name)
        monkeypatch.setattr(npu, "monotonic", Mock(side_effect=[1.0, 2.0, 3.0, OSError("scales end clock failed")]))
        message = "scales end clock failed"
    elif failure == "codes_cleanup":
        lib.aclrtHostUnregister.side_effect = [1, 0]

    try:
        with pytest.raises(RuntimeError, match=message) as caught:
            table._allocate_weights()
        codes, scales = (call.args[0] for call in lib.aclrtHostRegisterV2.call_args_list)
        if failure == "codes_cleanup":
            assert isinstance(caught.value, npu.HostUvaBufferCleanupError)
            assert caught.value.host_buffer is table._codes_uva
            assert caught.value.host_buffer.pointer.value == codes.value
            caught.value.host_buffer.close()
            expected = [codes, codes]
        else:
            assert table._codes_uva is None
            assert "_codes_uva_ptrs" not in table._buffers
            expected = [scales, codes] if failure == "end_clock" else [codes]
        assert [call.args[0] for call in lib.aclrtHostUnregister.call_args_list] == expected
    finally:
        lib.aclrtHostUnregister.side_effect = None
        if table._codes_uva is not None:
            table._codes_uva.close()


@pytest.mark.parametrize("leader_rank", [0, 16])
def test_shared_uva_uses_one_python_shared_memory_segment(monkeypatch, leader_rank):
    name_ready = threading.Event()
    attached = threading.Barrier(2)
    names: list[str] = []
    monkeypatch.setattr(npu, "_host_library", lambda: _fake_host_library(1 << 40))
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: leader_rank)
    monkeypatch.setattr(npu.dist, "barrier", lambda group: attached.wait(timeout=10))
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, group: None)

    def broadcast(payload, src, group):
        assert src == leader_rank
        if payload[0] is None:
            assert name_ready.wait(timeout=10)
            payload[0] = names[0]
        else:
            names.append(payload[0])
            name_ready.set()

    monkeypatch.setattr(npu.dist, "broadcast_object_list", broadcast)

    def create(rank):
        group = SimpleNamespace(cpu_group=None, rank_in_group=rank, world_size=2)
        owner = torch.nn.Module()
        return npu.SharedUvaBuffer((8, 32), torch.int8, "cpu", group, "shared", owner)

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader, follower = list(pool.map(create, (0, 1)))
    leader.tensor.fill_(7)
    assert follower.tensor.tolist() == leader.tensor.tolist()
    assert len(names) == 1
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=names[0])
    leader.close()
    follower.close()


def test_shared_table_skips_per_step_dp_gather(monkeypatch):
    calls = []

    def gather(ids, *, dp_shared_memory=False):
        calls.append(dp_shared_memory)
        return ids if dp_shared_memory else torch.cat((ids + 100, ids))

    monkeypatch.setattr(embedding_mod, "gather_engram_hashes", gather)
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    setattr(table, "embed_gathered", lambda ids, count: ids[:count])  # noqa: B010 - instance stub
    table._shared_group = object()
    table._offload_pool = None
    ids = torch.tensor([[7, 8]])
    assert table.forward(ids).tolist() == [[7, 8]]
    table._shared_group = None
    table.dp_size = 2
    setattr(table, "embed_gathered", lambda gathered, count: gathered[count : 2 * count])  # noqa: B010
    assert table.forward(ids).tolist() == [[7, 8]]
    assert calls == [True, False]


@pytest.mark.parametrize("num_tokens", [0, 2])
def test_idle_hashes_have_no_valid_rows(num_tokens):
    state = object.__new__(AscendNgramHashState)
    torch.nn.Module.__init__(state)
    state.multipliers = torch.empty(2, 3, dtype=torch.int64)
    state.primes = torch.empty(2, 2, 4, dtype=torch.int64)
    hashes, keep = state.dummy_hashes(torch.zeros(num_tokens, dtype=torch.int64))
    assert hashes.shape == (num_tokens, 2, 8)
    assert hashes.dtype == torch.int32
    assert (hashes == DEAD_ID).all()
    assert keep.shape == (num_tokens,)
    assert keep.dtype == torch.bool
    assert not keep.any()


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("remote_group", ["tp", "edp"])
def test_engram_rejects_nonlocal_groups_before_allocation(monkeypatch, shared, remote_group):
    monkeypatch.setattr(embedding_mod, "get_tp_group", lambda: SimpleNamespace(cpu_group="tp"))
    monkeypatch.setattr(embedding_mod, "get_engram_dp_group", lambda: SimpleNamespace(cpu_group="edp"))
    monkeypatch.setattr(embedding_mod, "in_the_same_node_as", lambda pg: [True, pg != remote_group])
    error = "TP ranks" if remote_group == "tp" else "same node and shared-memory namespace"
    with pytest.raises(ValueError, match=error):
        embedding_mod.AscendParallelEngramEmbedding(96, 64, (4,) * 24, 0, dp_shared_memory=shared)


@pytest.mark.parametrize("dp_rank,num_tokens", [(2, 3), (3, 2), (3, 0)])
def test_engram_gather_uses_the_local_edp_token_slice(monkeypatch, dp_rank, num_tokens):
    """A replica pads to its own EDP slot, never to another node's prefill."""
    from vllm_ascend.models.deepseek_v41.engram import parallel as parallel_mod

    edp_group = SimpleNamespace(world_size=2, rank_in_group=dp_rank - 2, all_gather=lambda ids, dim=0: ids.repeat(2, 1))
    monkeypatch.setattr(parallel_mod, "get_engram_dp_group", lambda: edp_group)
    monkeypatch.setattr(parallel_mod, "get_dp_group", lambda: SimpleNamespace(rank_in_group=dp_rank))
    monkeypatch.setattr(parallel_mod, "is_pd_decode_recompute_scheduler_enabled", lambda: False)
    # This EDP starts at global DP rank 2, so its slice is (4, 2) and not the
    # 9 tokens another node is prefilling.
    monkeypatch.setattr(
        parallel_mod,
        "get_forward_context",
        lambda: SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([1, 9, 4, 2]))),
    )
    ids = torch.full((num_tokens, 5), dp_rank + 10, dtype=torch.int32)
    gathered = embedding_mod.gather_engram_hashes(ids)
    assert gathered.shape == (8, 5)
    for replica in gathered.reshape(2, 4, 5):
        torch.testing.assert_close(replica[:num_tokens], ids)
        assert (replica[num_tokens:] == parallel_mod.DEAD_ID).all()


def test_native_mxfp8_preserves_shard_bits_and_lookup(tmp_path, monkeypatch):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    codes = torch.linspace(-32, 32, 19 * 64).reshape(19, 64).to(torch.float8_e4m3fn)
    scale_bits = (torch.arange(19 * 2).reshape(19, 2) % 7 + 123).to(torch.uint8)
    scales = scale_bits.view(torch.float8_e8m0fnu)
    save_file({key: codes, scale_key: scales}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors", scale_key: "model.safetensors"}})
    )
    assert embedding_mod.engram_storage_dtype(tmp_path, 1) == torch.float8_e4m3fn
    embedding_mod.preflight_engram_checkpoint(tmp_path, [1])
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table._shared_group = None
    table.vocab_start_idx, table.vocab_end_idx = 5, 17
    table._offload_pool = None
    table.storage_start_idx, table.storage_end_idx = 5, 17
    table.block_size, table.dim = 32, 64
    table.head_start, table.part_n_hash_cols = 1, 2
    table.weight = torch.nn.Parameter(torch.empty((12, 64), dtype=torch.float8_e4m3fn), requires_grad=False)
    table.weight_scale_inv = torch.nn.Parameter(torch.empty((12, 2), dtype=torch.uint8), requires_grad=False)
    monkeypatch.setattr(embedding_mod, "quantize_engram_rows", Mock(side_effect=AssertionError("requantization")))
    table.load_checkpoint(tmp_path, key, chunk_rows=5)
    torch.testing.assert_close(table.weight.view(torch.uint8), codes[5:17].view(torch.uint8))
    torch.testing.assert_close(table.weight_scale_inv, scale_bits[5:17])
    ids = torch.tensor([[0, 5, 16], [0, -1, 19]])
    out = torch.empty((2, 2, 64), dtype=torch.bfloat16)
    embedding_mod._torch_lookup(table, ids, out)
    reference = (codes.float().unflatten(-1, (-1, 32)) * scales.float().unsqueeze(-1)).flatten(-2).bfloat16()
    torch.testing.assert_close(out[0], reference[[5, 16]], rtol=0, atol=0)
    assert not out[1].any()


def test_native_mxfp8_requires_e8m0_scales_before_allocation(tmp_path):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    save_file(
        {key: torch.zeros(8, 64).to(torch.float8_e4m3fn), scale_key: torch.ones(8, 2)},
        tmp_path / "model.safetensors",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors", scale_key: "model.safetensors"}})
    )
    with pytest.raises(ValueError, match="requires E8M0 scales"):
        embedding_mod.preflight_engram_checkpoint(tmp_path, [1])


@pytest.mark.parametrize("quantized", [False, True])
def test_embed_gathered_walks_strided_hashes_without_a_copy(monkeypatch, quantized):
    """Strided per-layer hash slices must reach the lookup uncopied.

    The lookup kernels walk ids with an explicit token stride and only need a
    unit inner stride, which the per-layer slice of the
    ``[tokens, layers, columns]`` hash buffer already has -- forcing it through
    ``contiguous()`` is a dead copy on the preparation hot path.
    """
    source = torch.linspace(-12, 12, 36 * 64).reshape(36, 64).bfloat16()
    codes, scales = npu.quantize_engram_rows(source)
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table._shared_group = None
    table._codes_uva = None
    table._scales_uva = None
    table._offload_pool = None
    table.vocab_start_idx, table.vocab_end_idx = 5, 17
    table.block_size, table.dim = 32, 64
    table.head_start, table.part_n_hash_cols = 1, 2
    table.n_hash_cols, table.dp_size, table.tp_size = 2, 1, 1
    table.weight = torch.nn.Parameter((codes if quantized else source)[5:17], requires_grad=False)
    table.weight_scale_inv = torch.nn.Parameter(scales[5:17], requires_grad=False) if quantized else None

    hashes = torch.zeros(4, 3, 3, dtype=torch.int64)
    hashes[:, :, 1:] = torch.randint(5, 17, (4, 3, 2))
    hashes[1, :, 1:] = DEAD_ID
    gathered = hashes[:, 1]  # the per-layer slice keeps the outer layer stride
    assert not gathered.is_contiguous()

    def refuse(unit, *args, **kwargs):
        raise AssertionError("strided hash slices must reach lookup without a contiguity copy")

    monkeypatch.setattr(torch.Tensor, "contiguous", refuse)
    out = table.embed_gathered(gathered, 4)
    monkeypatch.undo()

    if quantized:
        reference = (codes.float().unflatten(-1, (-1, 32)) * scales.float().unsqueeze(-1)).flatten(-2).bfloat16()
    else:
        reference = source
    columns = gathered[:, table.head_start : table.head_start + table.part_n_hash_cols].long()
    owned = (columns >= table.vocab_start_idx) & (columns < table.vocab_end_idx)
    # The lookup gathers rows of the *shard* by local index; mirror that on the
    # matching slice of the reference table (global id = start + local index).
    shard = reference[table.vocab_start_idx : table.vocab_end_idx]
    rows = shard[torch.where(owned, columns - table.vocab_start_idx, 0)]
    expected = torch.where(owned.unsqueeze(-1), rows, torch.zeros(1, dtype=reference.dtype))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
