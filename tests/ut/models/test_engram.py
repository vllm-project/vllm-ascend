# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Focused tests for the Ascend Engram configuration and storage path."""

import ctypes
import errno
import gc
import json
import logging
import os
import socket
import threading
import weakref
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

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.deepseek_v41.engram import embedding as embedding_mod
from vllm_ascend.models.deepseek_v41.engram import layer as layer_mod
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


@pytest.mark.parametrize("dp_rank", [1, 2])
@pytest.mark.parametrize(
    ("storage_dtype", "host"),
    [(torch.bfloat16, False), (torch.float8_e4m3fn, False), (torch.float8_e4m3fn, True)],
    ids=["bf16", "mxfp8", "host-mxfp8"],
)
def test_edp_row_shard_loads_checkpoint_offset_and_preserves_padding(
    tmp_path, monkeypatch, dp_rank, storage_dtype, host
):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    source = torch.linspace(-32, 32, 130 * 64).reshape(130, 64).to(storage_dtype)
    tensors = {key: source}
    if storage_dtype == torch.float8_e4m3fn:
        scale_bits = (torch.arange(130 * 2).reshape(130, 2) % 19 + 110).to(torch.uint8)
        tensors[scale_key] = scale_bits.view(torch.float8_e8m0fnu)
    save_file(tensors, tmp_path / "model.safetensors")
    weight_map = dict.fromkeys(tensors, "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    group = SimpleNamespace(
        world_size=4,
        rank_in_group=dp_rank,
        cpu_group=object(),
        device_group=object(),
    )
    monkeypatch.setattr(embedding_mod, "in_the_same_node_as", lambda _group: [True] * 4)
    monkeypatch.setattr(embedding_mod, "get_tp_group", lambda: SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(embedding_mod, "get_engram_dp_group", lambda: group)
    monkeypatch.setattr(embedding_mod, "get_engram_dp_size", lambda: 4)
    monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(upstream_engram, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    original_device = torch.device
    monkeypatch.setattr(torch, "device", lambda *_args, **_kwargs: original_device("cpu"))

    # Force row sharding even when local sharing and divisible heads would
    # normally select a single rank-zero UVA allocation.
    heads = (32, 32, 32, 34) if host else (44, 43, 43)
    table = embedding_mod.AscendParallelEngramEmbedding(
        130,
        64,
        heads,
        0,
        storage_dtype=storage_dtype,
        cpu_offload=host,
        dp_shared_memory=host,
        deep_ep_offload=host,
    )
    assert table._shared_group is None
    start, end = dp_rank * 64, (dp_rank + 1) * 64
    assert table.edp_row_sharded and table._engram_dp_group is group
    assert table.n_hash_cols == table.part_n_hash_cols == len(heads)
    assert table.head_start == 0
    assert (table.vocab_start_idx, table.vocab_end_idx) == (start, end)

    table.bind_checkpoint(tmp_path, key)
    table.load_checkpoint(tmp_path, key, chunk_rows=11)

    live = min(end, 130) - start
    source_bytes = source.view(torch.uint8)
    expected_bytes = source_bytes.new_zeros((64, source_bytes.shape[1]))
    expected_bytes[:live].copy_(source_bytes[start : start + live])
    torch.testing.assert_close(table.weight.view(torch.uint8), expected_bytes)
    if storage_dtype == torch.float8_e4m3fn:
        expected_scales = torch.zeros((64, 2), dtype=torch.uint8)
        expected_scales[:live].copy_(scale_bits[start : start + live])
        torch.testing.assert_close(table.weight_scale_inv, expected_scales)
    else:
        assert table.weight_scale_inv is None


def test_deep_ep_offload_rejects_conflicting_host_backend():
    with pytest.raises(ValueError, match="cannot be combined with another host storage backend"):
        embedding_mod.AscendParallelEngramEmbedding(
            130,
            64,
            (32, 32, 32, 34),
            0,
            storage_dtype=torch.float8_e4m3fn,
            cpu_offload=True,
            dp_shared_memory=True,
            deep_ep_offload=True,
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


@pytest.mark.parametrize(
    "hardware,per_block,channel_strided,expect_fused",
    [
        ("A2", False, False, True),
        ("A3", False, False, True),
        ("A2", False, True, False),
        ("A2", True, False, False),
        ("A3", True, False, False),
    ],
)
def test_rotated_gate_dispatch(monkeypatch, hardware, per_block, channel_strided, expect_fused):
    class NpuTensor(torch.Tensor):
        device = torch.device("npu")

    profile = get_hardware_profile(AscendDeviceType[hardware])
    monkeypatch.setattr(layer_mod, "get_current_hardware_profile", lambda: profile)
    fused = Mock()
    monkeypatch.setattr(layer_mod, "fused_engram_gate_a3", fused)

    layer = object.__new__(layer_mod.AscendEngram)
    torch.nn.Module.__init__(layer)
    layer.wkv = torch.nn.Identity()
    layer.hc_mult, layer.dim, layer.eps = 4, 64, 1e-6
    gen = torch.Generator().manual_seed(17)
    layer.q_weight = torch.randn(4, 64, generator=gen).bfloat16()
    layer.k_weight = torch.randn(4, 64, generator=gen).bfloat16()
    hidden = torch.randn(2, 4, 128 if channel_strided else 64, generator=gen).bfloat16()
    if channel_strided:
        hidden = hidden[..., ::2]
    kv = torch.randn(2, 5 * 64, generator=gen).bfloat16()
    mask = torch.tensor([True, False])
    blocks = torch.stack((torch.eye(32), torch.eye(32).roll(1, 0)))
    rotation = blocks if per_block else blocks[1]

    out = layer(hidden.as_subclass(NpuTensor), kv, mask, rotation)
    if expect_fused:
        assert out is fused.return_value
        return

    fused.assert_not_called()
    key, value = kv.split([4 * 64, 64], -1)
    weight = layer.q_weight.float() * layer.k_weight.float()
    dense = torch.block_diag(*blocks) if per_block else rotation
    expected = engram_gate(hidden, key.view_as(hidden), value, weight, dense, mask, layer.eps)
    torch.testing.assert_close(out.as_subclass(torch.Tensor), expected, rtol=0, atol=0)
    assert not torch.equal(out[0], hidden[0])
    assert torch.equal(out[1], hidden[1])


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
    setattr(table, "embed_gathered", lambda ids, count: ids[:count])  # noqa: B010 - instance-level stub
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
    monkeypatch.setattr(embedding_mod, "get_engram_dp_group", lambda: SimpleNamespace(cpu_group="edp", world_size=2))
    monkeypatch.setattr(embedding_mod, "get_tensor_model_parallel_world_size", lambda: 1)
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


# --- weight loader: install an update's rows, stream the bound shard at startup ---
#
# The class needs CANN for its real constructor, so these tests build an instance and
# attach only the attributes the loader touches.

LOADER_VOCAB_START = 2
LOADER_PART_ROWS = 3
LOADER_WIDTH = 4
# One block of the group quantization. The loader copies the scale parameter as
# bytes, so a zero-width scale tensor would satisfy the assertion without ever
# exercising the copy.
LOADER_SCALE_WIDTH = 2


def _loader_embedding():
    host = torch.zeros(LOADER_PART_ROWS, LOADER_WIDTH)
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table.weight = torch.nn.Parameter(host, requires_grad=False)
    table.weight.engram_vocab_start = LOADER_VOCAB_START
    table.weight_scale_inv = None
    table._codes_uva = SimpleNamespace(tensor=host)
    table._scales_uva = None
    table._shared_pool_client = None
    table._remote_reader = None
    table._shared_group = None
    table._update_payloads = weakref.WeakValueDictionary()
    table._checkpoint_path = "/checkpoint"
    table._checkpoint_key = "layers.0.engram.embed.weight"
    table.streamed = None

    def load_checkpoint(*args, **kwargs):
        table.streamed = args

    setattr(table, "load_checkpoint", load_checkpoint)  # noqa: B010 - instance-level stub
    return table


def _loader_payload(rows: int = 6, width: int = LOADER_WIDTH, dtype: torch.dtype = torch.float32):
    return torch.arange(rows * width, dtype=torch.float32).reshape(rows, width).to(dtype)


def _loader_slice(payload):
    return payload[LOADER_VOCAB_START : LOADER_VOCAB_START + LOADER_PART_ROWS]


@pytest.fixture
def closed_update_window(monkeypatch):
    """A weight update does not own the model for the tests that request it."""
    monkeypatch.setattr(embedding_mod, "weight_update_active", lambda: False)


def _update_active(monkeypatch) -> None:
    monkeypatch.setattr(embedding_mod, "weight_update_active", lambda: True)


def test_weight_loader_installs_the_transferred_rows(monkeypatch):
    table = _loader_embedding()
    payload = _loader_payload()

    _update_active(monkeypatch)
    table._weight_loader(table.weight, payload)

    torch.testing.assert_close(table.weight.data, _loader_slice(payload))
    assert table.streamed is None, "an update must not re-read the bound shard"


def test_weight_loader_streams_the_bound_shard_at_startup(closed_update_window):
    table = _loader_embedding()
    host_before = table.weight.data.clone()

    table._weight_loader(table.weight, _loader_payload())

    assert table.streamed == ("/checkpoint", "layers.0.engram.embed.weight")
    torch.testing.assert_close(table.weight.data, host_before)


def test_weight_loader_installs_into_a_parameter_the_reload_rebuilt(monkeypatch):
    """``finish_reload`` clears the flag before it replays the buffered loads.

    The replay hands back the payload the update installed, so a parameter the
    reload rebuilt is still identified by that payload.
    """
    table = _loader_embedding()
    table.vocab_start_idx = LOADER_VOCAB_START
    payload = _loader_payload()
    _update_active(monkeypatch)
    table._weight_loader(table.weight, payload)
    monkeypatch.setattr(embedding_mod, "weight_update_active", lambda: False)

    rebuilt = torch.nn.Parameter(torch.zeros(LOADER_PART_ROWS, LOADER_WIDTH), requires_grad=False)
    table.weight = rebuilt
    table._weight_loader(rebuilt, payload)

    torch.testing.assert_close(rebuilt.data, _loader_slice(payload))
    assert table.streamed is None, "the replay must install the payload, not re-read the checkpoint"


def test_weight_loader_rejects_a_shard_that_does_not_fit(monkeypatch):
    table = _loader_embedding()
    _update_active(monkeypatch)

    # Right row range, wrong width: the assertion must catch it instead of copying a
    # partial row set into the table.
    with pytest.raises(AssertionError, match="does not fit"):
        table._weight_loader(table.weight, _loader_payload(width=LOADER_WIDTH + 1))


def test_weight_loader_copies_ue8m0_scales_as_bytes(monkeypatch):
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is None:
        pytest.skip("this torch build has no float8_e8m0fnu")
    table = _loader_embedding()
    scales_host = torch.zeros(LOADER_PART_ROWS, LOADER_SCALE_WIDTH, dtype=torch.uint8)
    table.weight_scale_inv = torch.nn.Parameter(scales_host, requires_grad=False)
    table.weight_scale_inv.engram_vocab_start = LOADER_VOCAB_START
    table._scales_uva = SimpleNamespace(tensor=scales_host)
    # Hand the loader the checkpoint's own dtype: converting to uint8 here would
    # take the same branch the loader is supposed to take.
    payload = torch.arange(6 * LOADER_SCALE_WIDTH, dtype=torch.float32).reshape(6, LOADER_SCALE_WIDTH).to(e8m0)
    assert payload.dtype == e8m0

    _update_active(monkeypatch)
    table._weight_loader(table.weight_scale_inv, payload)

    torch.testing.assert_close(table.weight_scale_inv.data, _loader_slice(payload.view(torch.uint8)))


def test_weight_loader_rejects_a_payload_the_storage_cannot_take(monkeypatch):
    """An FP8/E8M0 checkpoint row set cannot be copied into INT8/FP32 storage.

    The startup path decodes the E8M0 group scales and requantizes; the loader has
    one tensor at a time and cannot, so it has to refuse instead of writing codes
    that mean something else.
    """
    table = _loader_embedding()
    codes_host = torch.zeros(LOADER_PART_ROWS, LOADER_WIDTH, dtype=torch.int8)
    table.weight = torch.nn.Parameter(codes_host, requires_grad=False)
    table.weight.engram_vocab_start = LOADER_VOCAB_START
    table._codes_uva = SimpleNamespace(tensor=codes_host)
    payload = torch.zeros(6, LOADER_WIDTH, dtype=torch.float8_e4m3fn)

    _update_active(monkeypatch)
    with pytest.raises(ValueError, match="needs the payload quantized"):
        table._weight_loader(table.weight, payload)
    assert torch.equal(table.weight.data, torch.zeros_like(codes_host))


def test_weight_loader_keeps_the_remote_reader_path_as_a_no_op(closed_update_window):
    """Startup leaves remote-reader rows to the external owner; an update is rejected."""

    table = _loader_embedding()
    host_before = table.weight.data.clone()
    table._remote_reader = object()

    table._weight_loader(table.weight, _loader_payload())

    assert table.streamed is None, "the remote reader must not fall through to streaming"
    torch.testing.assert_close(table.weight.data, host_before)


def test_layerwise_replay_installs_the_payload_for_a_device_resident_table(monkeypatch):
    """Without host storage there is no range to compare, so the payload identifies it."""

    table = _loader_embedding()
    table._codes_uva = None
    payload = _loader_payload()

    _update_active(monkeypatch)
    table._weight_loader(table.weight, payload)
    monkeypatch.setattr(embedding_mod, "weight_update_active", lambda: False)
    table.weight.data.zero_()

    table._weight_loader(table.weight, payload)

    torch.testing.assert_close(table.weight.data, _loader_slice(payload))
    assert table.streamed is None


def test_weight_update_is_rejected_for_external_engram_storage(monkeypatch):
    table = _loader_embedding()
    table._remote_reader = object()
    _update_active(monkeypatch)

    with pytest.raises(NotImplementedError, match="remote or shared-pool"):
        table._weight_loader(table.weight, _loader_payload())

    table = _loader_embedding()
    table._shared_pool_client = object()

    with pytest.raises(NotImplementedError, match="remote or shared-pool"):
        table._weight_loader(table.weight, _loader_payload())


@pytest.mark.parametrize(
    ("storage_attr", "error"),
    [("edp_row_sharded", "EDP row-sharded"), ("_offload_pool", "MemFabric"), ("local_vmm", "local VMM")],
)
def test_weight_update_rejects_unsupported_engram_storage(monkeypatch, storage_attr, error):
    table = _loader_embedding()
    setattr(table, storage_attr, object() if storage_attr == "_offload_pool" else True)
    # EDP releases the original storage and MemFabric non-owners have no local rows.
    weight = (
        torch.empty_like(table.weight, device="meta") if storage_attr == "local_vmm" else torch.empty(0, LOADER_WIDTH)
    )
    table.weight = torch.nn.Parameter(weight, requires_grad=False)
    _update_active(monkeypatch)

    with pytest.raises(NotImplementedError, match=error):
        table._weight_loader(table.weight, _loader_payload())

    assert not table._update_payloads


@pytest.mark.parametrize("rank", [0, 1], ids=["owner", "follower"])
def test_shared_weight_update_only_owner_writes(monkeypatch, rank):
    table = _loader_embedding()
    table._shared_group = SimpleNamespace(rank_in_group=rank, world_size=2, cpu_group=object())
    payload = _loader_payload()
    _update_active(monkeypatch)
    gather = Mock()
    monkeypatch.setattr(embedding_mod.dist, "all_gather_object", gather)

    table._weight_loader(table.weight, payload)

    expected = _loader_slice(payload) if rank == 0 else torch.zeros_like(table.weight)
    torch.testing.assert_close(table.weight, expected)
    gather.assert_called_once_with([None, None], None, group=table._shared_group.cpu_group)


def test_weight_loader_preserves_native_mxfp8_bits(monkeypatch):
    table = _loader_embedding()
    table.weight = torch.nn.Parameter(torch.empty_like(table.weight, dtype=torch.float8_e4m3fn), requires_grad=False)
    table.weight.engram_vocab_start = LOADER_VOCAB_START
    # Include signed zero and both NaN encodings in the selected rows.
    bits = torch.tensor([0x80, 0x7F, 0xFF, 0x01], dtype=torch.uint8).repeat(6, 1)
    _update_active(monkeypatch)

    table._weight_loader(table.weight, bits.view(torch.float8_e4m3fn))

    torch.testing.assert_close(table.weight.view(torch.uint8), _loader_slice(bits))


def test_weight_loader_installs_int8_codes(monkeypatch):
    table = _loader_embedding()
    table.weight = torch.nn.Parameter(
        torch.zeros(LOADER_PART_ROWS, LOADER_WIDTH, dtype=torch.int8), requires_grad=False
    )
    table.weight.engram_vocab_start = LOADER_VOCAB_START
    payload = _loader_payload(dtype=torch.int8)

    _update_active(monkeypatch)
    table._weight_loader(table.weight, payload)

    torch.testing.assert_close(table.weight.data, _loader_slice(payload))


def test_sparse_hccl_rejects_engram_models():
    sparse = pytest.importorskip("vllm_ascend.distributed.weight_transfer.sparse_hccl_engine")
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(2))
    model.weight.engram_vocab_start = 0

    with pytest.raises(NotImplementedError, match="Sparse HCCL does not support Engram"):
        sparse._reject_engram_parameters(model)


def test_update_payload_is_forgotten_when_the_tensor_dies(monkeypatch):
    """An ``id`` may be reused once the payload is gone, so the entry must go with it."""

    table = _loader_embedding()
    _update_active(monkeypatch)
    payload = _loader_payload()

    table._weight_loader(table.weight, payload)
    assert table._update_payloads

    del payload
    gc.collect()

    assert not table._update_payloads


def test_update_payload_must_be_the_full_table(monkeypatch):
    table = _loader_embedding()
    _update_active(monkeypatch)
    shard = _loader_payload(rows=LOADER_VOCAB_START + LOADER_PART_ROWS - 1)

    with pytest.raises(ValueError, match="must be the full table"):
        table._weight_loader(table.weight, shard)


def test_map_memfd_2m_aligned_prefault_and_cleanup(monkeypatch):
    if not hasattr(os, "memfd_create"):
        pytest.skip("os.memfd_create unavailable on this platform")
    libc = npu._libc_mmap()
    assert libc.memset.argtypes == [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    assert libc.memset.restype is ctypes.c_void_p
    assert libc.memset is not ctypes.memset
    # _prefault_parallel must call CDLL libc.memset rather than ctypes.memset.
    monkeypatch.setattr(npu.ctypes, "memset", Mock(side_effect=AssertionError("expected libc.memset")))

    map_size = 2 * npu._THP_2M
    fd = os.memfd_create("engram_ut_align", 0)
    addr = 0
    mapped = 0
    try:
        os.ftruncate(fd, map_size)
        addr, mapped = npu._map_memfd_2m_aligned(fd, map_size)
        assert mapped == map_size
        assert addr % npu._THP_2M == 0

        npu._prefault_parallel(addr, mapped, workers=2)
        buf = (ctypes.c_uint8 * mapped).from_address(addr)
        # Pre-fault writes zeros without corrupting the kernel-zeroed pages.
        assert buf[0] == 0 and buf[npu._THP_2M] == 0
        buf[0] = 0x5A
        buf[npu._THP_2M] = 0xA5
        assert buf[0] == 0x5A and buf[npu._THP_2M] == 0xA5
        del buf

        if os.path.exists("/proc/self/maps"):
            # Slack VMAs before and after the aligned mapping must be unmapped.
            expected_range = f"{addr:x}-{addr + mapped:x}"
            with open("/proc/self/maps", encoding="utf-8") as maps_file:
                maps_text = maps_file.read()
            assert expected_range in maps_text
    finally:
        if addr:
            assert npu._libc_mmap().munmap(ctypes.c_void_p(addr), mapped) == 0
        os.close(fd)


def test_prefault_parallel_calls_libc_memset_per_page(monkeypatch):
    recorded: list[tuple[int, int, int]] = []
    lock = threading.Lock()

    def fake_memset(ptr: int, value: int, count: int) -> int:
        with lock:
            recorded.append((ptr, value, count))
        return ptr

    monkeypatch.setattr(npu, "_libc_mmap", lambda: SimpleNamespace(memset=fake_memset))
    monkeypatch.setattr(npu.ctypes, "memset", Mock(side_effect=AssertionError("expected libc.memset")))

    base = 0x10000000
    npu._prefault_parallel(base, 3 * npu._THP_2M, workers=2)
    assert sorted(recorded) == [(base + page_idx * npu._THP_2M, 0, 1) for page_idx in range(3)]


def test_scm_rights_send_recv_fd_shares_memfd_pages():
    if not (hasattr(os, "memfd_create") and hasattr(socket, "SCM_RIGHTS")):
        pytest.skip("memfd_create or SCM_RIGHTS unavailable on this platform")
    sock_a, sock_b = socket.socketpair()
    fd_a = os.memfd_create("engram_ut_scm", 0)
    fd_b: int | None = None
    addr_a = mapped_a = addr_b = mapped_b = 0
    try:
        os.ftruncate(fd_a, 4096)
        npu._send_fd(sock_a, fd_a)
        fd_b = npu._recv_fd(sock_b)
        assert fd_b != fd_a

        addr_a, mapped_a = npu._map_memfd_2m_aligned(fd_a, 4096)
        addr_b, mapped_b = npu._map_memfd_2m_aligned(fd_b, 4096)
        assert addr_a % npu._THP_2M == 0 and addr_b % npu._THP_2M == 0

        view_a = (ctypes.c_uint8 * 64).from_address(addr_a)
        view_b = (ctypes.c_uint8 * 64).from_address(addr_b)
        for i in range(64):
            view_a[i] = (i * 7 + 3) & 0xFF
        assert bytes(view_b) == bytes(view_a)
        del view_a, view_b
    finally:
        sock_a.close()
        sock_b.close()
        if addr_a:
            npu._libc_mmap().munmap(ctypes.c_void_p(addr_a), mapped_a)
        if addr_b:
            npu._libc_mmap().munmap(ctypes.c_void_p(addr_b), mapped_b)
        os.close(fd_a)
        if fd_b is not None:
            os.close(fd_b)


def _run_two_rank_shared_uva(monkeypatch, shape, dtype, *, host_library=None):
    """Run leader and follower ``SharedUvaBuffer`` construction across two threads."""
    name_ready = threading.Event()
    attached = threading.Barrier(2)
    payloads: list[str] = []
    lib = _fake_host_library(1 << 40) if host_library is None else host_library
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "barrier", lambda group: attached.wait(timeout=10))
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, group: None)

    def broadcast(payload, src, group):
        assert src == 0
        if payload[0] is None:
            assert name_ready.wait(timeout=10)
            payload[0] = payloads[0]
        else:
            payloads.append(payload[0])
            name_ready.set()

    monkeypatch.setattr(npu.dist, "broadcast_object_list", broadcast)

    def create(rank):
        group = SimpleNamespace(cpu_group=None, rank_in_group=rank, world_size=2)
        return npu.SharedUvaBuffer(shape, dtype, "cpu", group, "_codes_uva", torch.nn.Module(), checkpoint_layer_id=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader, follower = list(pool.map(create, (0, 1)))
    return leader, follower, payloads


def test_shared_uva_memfd_multi_rank_alignment_and_cleanup(monkeypatch):
    if not (hasattr(os, "memfd_create") and hasattr(socket, "SCM_RIGHTS")):
        pytest.skip("memfd_create or SCM_RIGHTS unavailable on this platform")
    events: list[tuple[str, int, int]] = []
    events_lock = threading.Lock()
    real_mbind = npu._mbind_interleave
    real_prefault = npu._prefault_parallel
    lib = _fake_host_library(1 << 40)
    real_register = lib.aclrtHostRegisterV2

    def tracked_mbind(addr: int, size: int) -> None:
        with events_lock:
            events.append(("mbind", addr, size))
        real_mbind(addr, size)

    def tracked_prefault(addr: int, size: int, workers: int | None = None) -> None:
        with events_lock:
            events.append(("prefault", addr, size))
        real_prefault(addr, size, workers=workers)

    def tracked_register(pointer, size, flags):
        with events_lock:
            events.append(("register", pointer.value, size))
        return real_register(pointer, size, flags)

    lib.aclrtHostRegisterV2 = tracked_register
    monkeypatch.setattr(npu, "_mbind_interleave", tracked_mbind)
    monkeypatch.setattr(npu, "_prefault_parallel", tracked_prefault)
    monkeypatch.setattr(npu.ctypes, "memset", Mock(side_effect=AssertionError("expected libc.memset")))

    # 4 MiB exceeds the 2 MiB THP threshold and exercises memfd + SCM_RIGHTS.
    leader, follower, payloads = _run_two_rank_shared_uva(monkeypatch, (16384, 256), torch.int8, host_library=lib)
    try:
        assert len(payloads) == 1 and payloads[0].startswith(npu._MEMFD_PAYLOAD_PREFIX)
        sock_id = payloads[0].removeprefix(npu._MEMFD_PAYLOAD_PREFIX)
        assert not os.path.exists(npu._memfd_socket_path(sock_id))
        assert leader.shm is None and follower.shm is None
        assert leader._memfd is not None and follower._memfd is not None
        assert leader._mmap_addr != follower._mmap_addr
        assert leader.pointer.value % npu._THP_2M == 0
        assert follower.pointer.value % npu._THP_2M == 0

        expected_size = 16384 * 256
        expected_map_size = npu._memfd_map_size(expected_size)
        for rank_addr in (leader._mmap_addr, follower._mmap_addr):
            rank_events = [(kind, size) for kind, addr, size in events if addr == rank_addr]
            assert rank_events == [
                ("mbind", expected_map_size),
                ("prefault", expected_map_size),
                ("register", expected_size),
            ]
        assert sum(1 for kind, _, _ in events if kind == "prefault") == 2
        assert sum(1 for kind, _, _ in events if kind == "mbind") == 2

        leader.tensor[0].fill_(42)
        leader.tensor[-1].fill_(-19)
        assert torch.equal(follower.tensor[0], leader.tensor[0])
        assert torch.equal(follower.tensor[-1], leader.tensor[-1])
    finally:
        leader.close()
        leader.close()
        follower.close()
        follower.close()
    assert leader._memfd is None and leader._mmap_addr == 0
    assert follower._memfd is None and follower._mmap_addr == 0


def test_shared_uva_memfd_fallback_and_unregister_retry(monkeypatch):
    if not hasattr(os, "memfd_create"):
        pytest.skip("os.memfd_create unavailable on this platform")
    # Fallback to SharedMemory when memfd_create raises OSError.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(npu.os, "memfd_create", Mock(side_effect=OSError(errno.ENOSYS, "memfd disabled")))
        leader, follower, payloads = _run_two_rank_shared_uva(mp, (8192, 256), torch.int8)
        try:
            assert len(payloads) == 1 and not payloads[0].startswith(npu._MEMFD_PAYLOAD_PREFIX)
            assert leader.shm is not None and follower.shm is not None
            assert leader._memfd is None and follower._memfd is None
            leader.tensor[0].fill_(13)
            assert torch.equal(follower.tensor[0], leader.tensor[0])
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=payloads[0])
        finally:
            leader.close()
            follower.close()

    # Failed aclrtHostUnregister during memfd rollback retains the mapping for retry.
    lib = _fake_host_library(0)
    lib.aclrtHostGetDevicePointer = Mock(return_value=1)
    lib.aclrtHostUnregister = Mock(side_effect=[1, 0])
    monkeypatch.setattr(npu, "_host_library", lambda: lib)
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", lambda: 0)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    payload_seen: list[str] = []
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda payload, **kw: payload_seen.append(payload[0]))
    monkeypatch.setattr(npu.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(npu.dist, "all_gather_object", lambda errors, error, **kw: errors.__setitem__(0, error))
    group = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=2)
    with pytest.raises(npu.HostUvaBufferCleanupError, match="cleanup failed") as caught:
        npu.SharedUvaBuffer((8192, 256), torch.int8, "cpu", group, "_codes_uva", torch.nn.Module())
    owner = caught.value.host_buffer
    assert payload_seen and payload_seen[0].startswith(npu._MEMFD_PAYLOAD_PREFIX)
    sock_path = npu._memfd_socket_path(payload_seen[0].removeprefix(npu._MEMFD_PAYLOAD_PREFIX))
    assert not os.path.exists(sock_path)
    assert owner.pointer.value and owner._memfd is not None and owner._mmap_addr != 0
    owner.close()
    assert not owner.pointer.value and owner._memfd is None and owner._mmap_addr == 0
    assert lib.aclrtHostUnregister.call_count == 2


def _make_mxfp8_cpu_table(start: int, end: int, rows: int, dim: int = 64, *, contiguous: bool = True):
    table = object.__new__(embedding_mod.AscendParallelEngramEmbedding)
    torch.nn.Module.__init__(table)
    table._shared_group = None
    table._offload_pool = None
    table.storage_start_idx, table.storage_end_idx = start, end
    table.vocab_start_idx, table.vocab_end_idx = start, end
    table.block_size, table.dim = 32, dim
    if contiguous:
        weight = torch.zeros((rows, dim), dtype=torch.float8_e4m3fn)
        scales = torch.zeros((rows, dim // 32), dtype=torch.uint8)
    else:
        weight = torch.zeros((rows * 2, dim), dtype=torch.float8_e4m3fn)[::2]
        scales = torch.zeros((rows * 2, dim // 32), dtype=torch.uint8)[::2]
    table.weight = torch.nn.Parameter(weight, requires_grad=False)
    table.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
    return table


@pytest.mark.parametrize(
    ("layout", "start", "end", "dst_rows", "split_shards"),
    [
        ("full", 0, 32, 32, False),
        ("slice", 5, 29, 24, False),
        ("edp_padded", 20, 48, 28, False),
        ("split_shards", 7, 25, 18, True),
    ],
)
def test_mxfp8_parallel_pread_matches_safe_open(tmp_path, monkeypatch, layout, start, end, dst_rows, split_shards):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    codes = torch.linspace(-40, 40, 32 * 64).reshape(32, 64).to(torch.float8_e4m3fn)
    scale_bits = (torch.arange(32 * 2).reshape(32, 2) % 23 + 115).to(torch.uint8)
    scales = scale_bits.view(torch.float8_e8m0fnu)
    if split_shards:
        save_file({key: codes}, tmp_path / "weights.safetensors")
        save_file({scale_key: scales}, tmp_path / "scales.safetensors")
        weight_map = {key: "weights.safetensors", scale_key: "scales.safetensors"}
    else:
        save_file({key: codes, scale_key: scales}, tmp_path / "model.safetensors")
        weight_map = {key: "model.safetensors", scale_key: "model.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    table_fast = _make_mxfp8_cpu_table(start, end, dst_rows)
    table_ref = _make_mxfp8_cpu_table(start, end, dst_rows)

    # Use a small stripe size so the parallel ThreadPoolExecutor path executes multiple stripes.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(embedding_mod, "_PREAD_STRIPE_BYTES", 256)
        mp.setattr(embedding_mod, "safe_open", Mock(side_effect=AssertionError("expected parallel pread path")))
        table_fast._load_into_storage(tmp_path, key, chunk_rows=7)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(embedding_mod, "_libc_pread", lambda: None)
        table_ref._load_into_storage(tmp_path, key, chunk_rows=7)

    assert torch.equal(table_fast.weight.view(torch.uint8), table_ref.weight.view(torch.uint8))
    assert torch.equal(table_fast.weight_scale_inv, table_ref.weight_scale_inv)


@pytest.mark.parametrize("case", ["libc_unavailable", "pread_oserror", "wrong_scale_dtype", "non_contiguous"])
def test_mxfp8_parallel_pread_fallbacks(tmp_path, monkeypatch, case):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    codes = torch.linspace(-16, 16, 16 * 64).reshape(16, 64).to(torch.float8_e4m3fn)
    scale_bits = (torch.arange(16 * 2).reshape(16, 2) % 11 + 120).to(torch.uint8)
    scale_tensor = (
        torch.ones((16, 2), dtype=torch.float32)
        if case == "wrong_scale_dtype"
        else scale_bits.view(torch.float8_e8m0fnu)
    )
    save_file({key: codes, scale_key: scale_tensor}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model.safetensors", scale_key: "model.safetensors"}})
    )

    table = _make_mxfp8_cpu_table(2, 14, 12, contiguous=(case != "non_contiguous"))
    if case == "libc_unavailable":
        monkeypatch.setattr(embedding_mod, "_libc_pread", lambda: None)
    elif case == "pread_oserror":

        def failing_pread(*_args):
            ctypes.set_errno(errno.EIO)
            return -1

        monkeypatch.setattr(embedding_mod, "_libc_pread", lambda: SimpleNamespace(pread=failing_pread))

    if case == "wrong_scale_dtype":
        with pytest.raises(ValueError, match="MXFP8 requires E8M0 scales"):
            table._load_into_storage(tmp_path, key, chunk_rows=5)
        return

    table._load_into_storage(tmp_path, key, chunk_rows=5)
    assert torch.equal(table.weight.view(torch.uint8), codes[2:14].view(torch.uint8))
    assert torch.equal(table.weight_scale_inv, scale_bits[2:14])


def test_mxfp8_parallel_pread_rejects_malformed_header(tmp_path):
    key = "layers.1.engram.embed.weight"
    scale_key = "layers.1.engram.embed.scale"
    (tmp_path / "broken.safetensors").write_bytes(b"\x04\x00\x00\x00\x00\x00\x00\x00{bad")
    index = {key: "broken.safetensors", scale_key: "broken.safetensors"}
    table = _make_mxfp8_cpu_table(0, 4, 4)
    assert table._load_mxfp8_parallel_pread(tmp_path, index, key, scale_key, 0, 4) is False
