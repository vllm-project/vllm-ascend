# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""Engram hashing, projection packing, shared storage and checkpoint reload."""

import gc
import weakref
from types import SimpleNamespace
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

import torch

from vllm_ascend.models.deepseek_v41.engram import npu
from vllm_ascend.models.deepseek_v41.engram.npu import SharedUvaBuffer
from vllm_ascend.models.hy_v4_flash import attention_backend as metadata
from vllm_ascend.models.hy_v4_flash import engram
from vllm_ascend.models.hy_v4_flash import engram as runtime
from vllm_ascend.models.hy_v4_flash.engram import FlashEngram, ReadOnlySharedUvaBuffer, batched_hashes

# SPDX-License-Identifier: Apache-2.0


class NpuOutput:
    """Only model the device/address contract for cache dispatch checks."""

    device = SimpleNamespace(type="npu")

    def __init__(self, layers):
        self.shape = (layers, 1, 4)

    def data_ptr(self):
        return id(self)

    def stride(self):
        return (4, 4, 1)


@pytest.fixture(params=[2, 4])
def hash_state(request):
    return SimpleNamespace(
        layout=SimpleNamespace(lookup_table=[0], pad_token_id=31),
        lookback_depth=2,
        token_map=torch.arange(32).flip(0),
        multipliers=torch.tensor([[1000000007, 1000000009, 1000000033]]).expand(request.param, -1),
        primes=torch.tensor([[[13, 17], [19, 23]]]).expand(request.param, -1, -1),
        offsets=torch.tensor([0, 13, 30, 49]).expand(request.param, -1),
        pad_id=0,
        visual_token_ids=(30,),
    )


def test_dynamic_npu_outputs_are_not_retained(hash_state, monkeypatch):
    calls = 0

    def eager_hashes(*args):
        nonlocal calls
        calls += 1
        return args[-1]

    monkeypatch.setattr(engram, "batched_hashes", eager_hashes)
    # As in production, each graph would keep a strong reference to its output.
    monkeypatch.setattr(engram, "DecodeHashGraph", lambda *args: SimpleNamespace(run=lambda *unused: args[-1]))
    ids = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.int32)
    history = torch.zeros((1, 2), dtype=torch.int32)
    references = []
    for _ in range(256):
        output = NpuOutput(hash_state.offsets.shape[0])
        references.append(weakref.ref(output))
        assert engram.FlashNgramHashState.prepare_batch_hashes(hash_state, ids, history, [0, 1], output) is output
        del output
    gc.collect()
    assert all(reference() is None for reference in references)
    assert calls == 256
    assert not getattr(hash_state, "_decode_hash_graphs", {})


def test_executor_owned_output_reuses_graph(hash_state, monkeypatch):
    graph_factory = Mock(side_effect=lambda *args: SimpleNamespace(run=Mock(return_value=args[-1])))
    monkeypatch.setattr(engram, "DecodeHashGraph", graph_factory)
    ids = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.int32)
    history = torch.zeros((1, 2), dtype=torch.int32)
    output = NpuOutput(hash_state.offsets.shape[0])
    for _ in range(16):
        assert (
            engram.FlashNgramHashState.prepare_batch_hashes(hash_state, ids, history, [0, 1], output, use_graph=True)
            is output
        )
    assert graph_factory.call_count == 1
    assert len(hash_state._decode_hash_graphs) == 1


@pytest.mark.parametrize("lengths", [[0, 0], [1], [1, 6, 0, 3], [6] * 8, [7, 0, 2]])
@pytest.mark.parametrize("padding", [0, 4])
def test_hash_results_match_request_local_reference(hash_state, lengths, padding):
    count = sum(lengths)
    generator = torch.Generator().manual_seed(1024)
    ids = torch.randint(-2, 34, (count + padding,), generator=generator)
    history = torch.randint(-2, 34, (len(lengths), 2), generator=generator)
    starts = np.cumsum([0, *lengths]).tolist()
    output = torch.full((hash_state.offsets.shape[0], count + padding, 4), 999, dtype=torch.int32)
    expected = torch.full_like(output, -1)
    for request, (start, stop) in enumerate(zip(starts, starts[1:])):
        if start != stop:
            expected[:, start:stop] = engram.hash_ngrams(
                ids[start:stop],
                history[request],
                hash_state.token_map,
                hash_state.multipliers,
                hash_state.primes,
                hash_state.offsets,
                hash_state.pad_id,
                hash_state.layout.pad_token_id,
                hash_state.visual_token_ids,
            )
    engram.FlashNgramHashState.prepare_batch_hashes(hash_state, ids, history, starts, output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("missing_map", [False, True])
def test_invalid_hash_state_is_rejected(missing_map):
    state = NS(layout=NS(lookup_table=None if missing_map else [0]), lookback_depth=2)
    lookback = torch.zeros(1, 2, dtype=torch.long) if missing_map else None
    error = (
        "Missing checkpoint Engram token map" if missing_map else "Flash Engram requires per-request lookback_token_ids"
    )
    with pytest.raises(ValueError, match=f"^{error}$"):
        engram.FlashNgramHashState.prepare_batch_hashes(state, None, lookback, [0, 1], None)


def test_captured_hash_layout_masks_inactive_rows_without_losing_history():
    from vllm_ascend.models.hy_v4_flash.engram import _write_ngram_hashes

    ids = torch.tensor([3, 4, 6, 15, 2])
    history = torch.tensor([[1], [7]])
    token_map = torch.arange(16)
    multipliers = torch.tensor([[11, 17]])
    primes, offsets = torch.tensor([[[23]]]), torch.tensor([[5]])
    expected = torch.empty(1, 5, 1, dtype=torch.int32)
    batched_hashes(ids, history, [0, 2, 3], token_map, multipliers, primes, offsets, 0, 15, [], expected)
    actual = torch.empty_like(expected)
    position = torch.arange(5)
    _write_ngram_hashes(
        ids,
        history,
        torch.tensor([0, 0, 1, 0, 0]),
        torch.tensor([0, 1, 0, 0, 0]),
        position,
        token_map,
        multipliers,
        primes,
        offsets,
        0,
        15,
        [],
        actual,
        live=position < 3,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def make_engram(tp=1, dtype=torch.bfloat16):
    layer = FlashEngram.__new__(FlashEngram)
    torch.nn.Module.__init__(layer)
    layer.hidden_size, layer.total_width, layer.hc_mult = 8, 16, 4
    layer.start, layer.stop, layer.rank = 0, 16, 0
    layer.multi_head_embedding = cast(Any, SimpleNamespace(tp_size=tp))
    layer.use_packed_decode_projection = True
    layer.register_buffer("_decode_kv_weight", None, persistent=False)
    layer.register_buffer("_decode_kv_bias", None, persistent=False)
    layer._decode_pack_constants = None
    layer.key_projs = torch.nn.ModuleList([torch.nn.Linear(16, 8, dtype=dtype) for _ in range(layer.hc_mult)])
    layer.value_proj = torch.nn.Linear(16, 8, dtype=dtype)
    with torch.no_grad():
        for channel, projection in enumerate((*layer.key_projs, layer.value_proj)):
            # Exact, bounded arithmetic isolates packing/layout from GEMM rounding.
            projection.weight.copy_(torch.arange(128).reshape(8, 16).remainder(3) - 1)
            projection.bias.fill_(channel)
    return layer


@pytest.mark.parametrize("rows", [1, 2, 6, 18, 192, 768])
def test_packed_projection_preserves_key_value_order_and_strided_views(rows):
    layer = make_engram()
    parameter_ids = [id(p) for p in layer.parameters()]
    layer.pack_decode_weights()
    x = torch.arange(rows * 16).reshape(rows, 16).remainder(3).bfloat16()
    parts = layer._project_decode_kv(x)
    assert len(parts) == layer.hc_mult + 1
    for actual, projection in zip(parts, (*layer.key_projs, layer.value_proj), strict=True):
        torch.testing.assert_close(actual, projection(x), rtol=0, atol=0)
        assert actual.stride() == ((layer.hc_mult + 1) * layer.hidden_size, 1)
    assert [id(p) for p in layer.parameters()] == parameter_ids
    assert not any("_decode_kv" in name for name in layer.state_dict())


@pytest.mark.parametrize(
    "tp,dtype,enabled", [(2, torch.bfloat16, True), (1, torch.float32, True), (1, torch.bfloat16, False)]
)
def test_unsupported_or_disabled_packing_preserves_fallback(tp, dtype, enabled):
    layer = make_engram(tp=tp, dtype=dtype)
    layer.use_packed_decode_projection = enabled
    layer.pack_decode_weights()
    assert layer._decode_kv_weight is None
    assert layer._project_decode_kv(torch.zeros(6, 16, dtype=dtype)) is None


@pytest.mark.parametrize("case", ["empty", "dtype", "strided", "disabled"])
def test_runtime_input_guards(case):
    layer = make_engram()
    layer.pack_decode_weights()
    x = torch.zeros(6, 16, dtype=torch.bfloat16)
    if case == "empty":
        x = x[:0]
    elif case == "dtype":
        x = x.float()
    elif case == "strided":
        x = torch.zeros(6, 32, dtype=torch.bfloat16)[:, ::2]
    else:
        layer.use_packed_decode_projection = False
    assert layer._project_decode_kv(x) is None


@pytest.mark.parametrize("reload_bias", [False, True])
def test_weight_reload_invalidates_pack_and_repacking_uses_new_values(reload_bias):
    layer = make_engram()
    layer.pack_decode_weights()
    layer._decode_pack_constants = object()
    projection = layer.key_projs[0]
    with torch.no_grad():
        if reload_bias:
            layer._load_bias(projection.bias, torch.full_like(projection.bias, 7))
        else:
            layer._load_projection(projection.weight, torch.zeros_like(projection.weight))
    assert layer._decode_kv_weight is None
    assert layer._decode_kv_bias is None
    assert layer._decode_pack_constants is None
    layer.pack_decode_weights()
    x = torch.ones(6, 16, dtype=torch.bfloat16)
    torch.testing.assert_close(layer._project_decode_kv(x)[0], projection(x), rtol=0, atol=0)


@pytest.fixture
def shared_embedding(monkeypatch):
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    buffers: dict[tuple, torch.Tensor] = {}

    class SharedBuffer:
        def __init__(self, shape, dtype, *args, read_only=False):
            key = (tuple(shape), dtype)
            self.tensor = buffers.setdefault(key, torch.empty(shape, dtype=dtype, device="cpu"))
            self.shm = SimpleNamespace(name="test-shared-table")
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(engram, "get_dp_group", lambda: group)
    monkeypatch.setattr(engram, "in_the_same_node_as", lambda _: [True, True])
    monkeypatch.setattr(engram, "SharedUvaBuffer", SharedBuffer)
    monkeypatch.setattr(engram, "ReadOnlySharedUvaBuffer", SharedBuffer)
    monkeypatch.setattr(engram, "PageableEngramBuffer", SharedBuffer)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    original = engram.FlashEmbedding._allocate_storage

    def allocate(self, shape, dtype, leaf):
        if not shape[0]:
            return torch.empty(shape, dtype=dtype, device="cpu")
        return original(self, shape, dtype, leaf)

    monkeypatch.setattr(engram.FlashEmbedding, "_allocate_storage", allocate)

    def gather(output, error, group):
        output[:] = [error, None]

    monkeypatch.setattr(engram.dist, "all_gather_object", gather)
    return group


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("fp8", [False, True])
def test_shared_table_preserves_shards_and_lookup_without_dp_collectives(shared_embedding, monkeypatch, tp_rank, fp8):
    group = shared_embedding
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: tp_rank)
    weight = (torch.arange(36).reshape(18, 2).float() / 8).to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    scales = torch.arange(1, 19).bfloat16() / 4
    leader = engram.FlashEmbedding([3, 4, 5, 6], 2, None, True, True)
    leader.load_weight("weight", weight)
    if fp8:
        leader.load_weight("weight_scale_inv", scales)
    group.rank_in_group = 1
    follower = engram.FlashEmbedding([3, 4, 5, 6], 2, None, True, True)
    # A peer must attach to the writer's values instead of overwriting them.
    follower.load_weight("weight", (weight.float() + 1).to(weight.dtype))
    if fp8:
        follower.load_weight("weight_scale_inv", scales + 1)
    assert leader.embedding.weight.data_ptr() == follower.embedding.weight.data_ptr()
    expected = weight[leader.vocab_start : leader.vocab_end]
    stored = expected.view(torch.uint8) if fp8 else expected
    torch.testing.assert_close(leader.embedding.weight, stored, atol=0, rtol=0)
    if fp8:
        torch.testing.assert_close(
            follower.embedding.weight_scale_inv,
            scales[leader.vocab_start : leader.vocab_end],
            atol=0,
            rtol=0,
        )

    def forbid_collective(*args, **kwargs):
        pytest.fail("DP-shared lookup must not communicate across replicas")

    monkeypatch.setattr(engram.dist, "all_gather_object", forbid_collective)
    hashes = torch.tensor([[0, 3, 7, 12], [2, 6, 11, 17]])
    ids = hashes[:, leader.head_start : leader.head_end]
    expected_rows = weight.float()[ids]
    if fp8:
        expected_rows *= scales.float()[ids, None]
    torch.testing.assert_close(leader(hashes), expected_rows, atol=0, rtol=0)
    torch.testing.assert_close(follower(hashes), expected_rows, atol=0, rtol=0)


def test_shared_table_propagates_writer_load_failure(shared_embedding, monkeypatch):
    embedding = engram.FlashEmbedding([3, 4, 5, 6], 2, None, True, True)

    def fail(*args):
        raise ValueError("writer copy failed")

    monkeypatch.setattr(engram, "default_weight_loader", fail)
    with pytest.raises(RuntimeError, match="writer copy failed"):
        embedding.load_weight("weight", torch.zeros(18, 2, dtype=torch.bfloat16))


def test_shared_table_rejects_unsupported_topologies(shared_embedding, monkeypatch):
    with pytest.raises(ValueError, match="CPU offload"):
        engram.FlashEmbedding([3, 4], 2, None, False, True)
    shared_embedding.world_size = 1
    with pytest.raises(ValueError, match="DP > 1"):
        engram.FlashEmbedding([3, 4], 2, None, True, True)
    shared_embedding.world_size = 2
    monkeypatch.setattr(engram, "in_the_same_node_as", lambda _: [True, False])
    with pytest.raises(ValueError, match="same node"):
        engram.FlashEmbedding([3, 4], 2, None, True, True)


def test_shared_table_cleanup_keeps_alias_on_unregister_failure(shared_embedding, monkeypatch):
    embedding = engram.FlashEmbedding([3, 4], 2, None, True, True)
    embedding.load_weight("weight", torch.zeros(7, 2, dtype=torch.bfloat16))
    buffer = embedding._host_buffers["weight"]
    pointer = embedding.embedding.weight.data_ptr()

    def fail():
        raise RuntimeError("unregister failed")

    with monkeypatch.context() as patcher:
        patcher.setattr(buffer, "close", fail)
        with pytest.raises(RuntimeError, match="unregister failed"):
            embedding.close_host_offload()
    assert embedding.embedding.weight.data_ptr() == pointer
    assert embedding._host_buffers["weight"] is buffer
    embedding.close_host_offload()
    embedding.close_host_offload()
    assert buffer.closed
    assert embedding.embedding.weight.numel() == 0
    assert not embedding._host_buffers


def test_private_table_load_preserves_parameter_device(shared_embedding):
    embedding = engram.FlashEmbedding([3, 4], 2, None, False, False)
    weight = torch.arange(14).reshape(7, 2).bfloat16()
    with torch.device("meta"):
        embedding.load_weight("weight", weight)
    assert embedding.embedding.weight.device.type == "cpu"
    torch.testing.assert_close(embedding.embedding.weight, weight[:3], atol=0, rtol=0)


@pytest.mark.parametrize(
    "message, fallback",
    [
        ("aclrtHostRegisterV2 failed: rc=507899 size=12", True),
        ("aclrtHostRegisterV2 failed: rc=1 size=12", False),
        ("aclrtMallocHost failed: rc=507899 size=12", False),
    ],
)
def test_private_mapped_table_registration_fallback(shared_embedding, monkeypatch, message, fallback):
    def fail(*args, read_only=False):
        assert not read_only
        raise RuntimeError(message)

    monkeypatch.setattr(engram, "HostUvaBuffer", fail)
    original_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(engram.torch, "empty", cpu_empty)
    embedding = engram.FlashEmbedding([3, 4], 2, None, True, False, map_host_weight=True)
    weight = torch.arange(14).reshape(7, 2).bfloat16()
    if fallback:
        embedding.load_weight("weight", weight)
        assert not embedding.map_host_weight
        assert not embedding._host_buffers
        torch.testing.assert_close(embedding.embedding.weight, weight[:3], rtol=0, atol=0)
    else:
        with pytest.raises(RuntimeError, match="failed"):
            embedding.load_weight("weight", weight)
        assert embedding.map_host_weight


@pytest.mark.parametrize(
    "mapped,decode_uva,tp,dtype,expected",
    [
        (False, False, 2, torch.bfloat16, "pageable"),
        (True, False, 2, torch.bfloat16, "uva"),
        (False, True, 1, torch.bfloat16, "ro"),
        (False, True, 2, torch.bfloat16, "ro"),
        (False, True, 1, torch.int8, "ro"),
        (True, False, 2, torch.int8, "ro"),
        (False, True, 1, torch.float8_e4m3fn, "pageable"),
    ],
)
def test_shared_storage_follows_mapping_requirements(
    shared_embedding, monkeypatch, mapped, decode_uva, tp, dtype, expected
):
    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: tp)
    calls = []
    flags = []

    class Buffer:
        def __init__(self, shape, dtype, group):
            calls.append("pageable")
            self.tensor = torch.empty(shape, dtype=dtype)
            self.shm = SimpleNamespace(name="route-test")

    def device_pointer(host, out, flags):
        out._obj.value = host.value
        return 0

    def register_host(ptr, size, flag):
        flags.append(flag)
        return 0

    library = SimpleNamespace(
        aclrtHostRegisterV2=register_host,
        aclrtHostGetDevicePointer=device_pointer,
        aclrtHostUnregister=lambda *args: 0,
    )
    monkeypatch.setattr(npu, "_host_library", lambda: library)
    monkeypatch.setattr(npu.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(npu.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(npu.dist, "broadcast_object_list", lambda *args, **kwargs: None)

    def mapped_buffer(shape, dtype, device, group, buffer_name, module, *, read_only=False):
        assert group is shared_embedding and device.type == "npu"
        assert buffer_name in ("_host_weight", "_host_scale") and module is embedding
        calls.append("ro" if read_only else "uva")
        # Use the real V4.1 allocation and ownership code with a CPU pointer table.
        buffer_cls = ReadOnlySharedUvaBuffer if read_only else SharedUvaBuffer
        return buffer_cls(shape, dtype, "cpu", group, buffer_name, module)

    monkeypatch.setattr(engram, "SharedUvaBuffer", mapped_buffer)
    monkeypatch.setattr(engram, "ReadOnlySharedUvaBuffer", lambda *args: mapped_buffer(*args, read_only=True))
    monkeypatch.setattr(engram, "PageableEngramBuffer", Buffer)
    embedding = engram.FlashEmbedding([3, 4], 2, None, True, True, map_host_weight=mapped, map_decode_bf16=decode_uva)
    embedding.load_weight("weight", torch.zeros(7, 2, dtype=dtype))
    if dtype == torch.int8:
        embedding.load_weight("scale", torch.ones(7, 1))
    expected_fields = 2 if dtype == torch.int8 else 1
    assert calls == [expected] * expected_fields
    assert embedding.has_decode_bf16_mapping == (expected == "ro" and dtype == torch.bfloat16)
    if expected != "pageable":
        assert flags == [npu.DeviceOperator.host_register_flags() | (0x8 if expected == "ro" else 0)] * expected_fields
        ptrs = embedding._host_buffers["weight"].ptrs
        assert dict(embedding.named_buffers())["_host_weight_ptrs"] is ptrs
        assert "_host_weight_ptrs" not in embedding.state_dict()
        if dtype == torch.int8:
            assert "_host_scale_ptrs" in dict(embedding.named_buffers())
        embedding.close_host_offload()
        assert "_host_weight_ptrs" not in dict(embedding.named_buffers())
        assert "_host_scale_ptrs" not in dict(embedding.named_buffers())
        assert not embedding.has_decode_bf16_mapping


def test_int8_storage_loads_group_scales_and_matches_cpu_lookup(monkeypatch):
    monkeypatch.setattr(engram, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(engram, "get_tensor_model_parallel_rank", lambda: 0)
    embedding = engram.FlashEmbedding([3, 4], 4, torch.int8, True)
    codes = torch.arange(-14, 14, dtype=torch.int8).view(7, 4)
    scales = torch.arange(1, 15).float().view(7, 2) / 8
    embedding.load_weight("weight", codes)
    embedding.load_weight("scale", scales)
    hashes = torch.tensor([[2, 4], [-1, 3], [1, 6]])
    expected = codes[torch.tensor([2, 0, 1])].float().view(3, 2, 2) * scales[torch.tensor([2, 0, 1]), :, None]
    expected[1] = 0
    torch.testing.assert_close(embedding.prefetch_rows(hashes), expected.view(3, 1, 4), rtol=0, atol=0)


def test_dummy_graph_inputs_clear_replayed_rows_without_reallocating():
    state = runtime.FlashModelState.__new__(runtime.FlashModelState)
    state.model = NS(token_lookback_depth=2)
    state.device = torch.device("cpu")
    state._decode_optimizations, state._graph_decode = False, True
    state._graph_hashes = torch.full((2, 8, 4), 17, dtype=torch.int32)
    state._graph_rows = (torch.full((8, 4, 3), 17.0), torch.full((8, 2, 3), 17.0))
    pointers = [x.data_ptr() for x in (state._graph_hashes, *state._graph_rows)]
    batch = NS(is_dummy=True, num_reqs=2, num_reqs_after_padding=2, num_tokens_after_padding=8)
    for count in (8, 3):
        state._graph_hashes.fill_(17)
        for row in state._graph_rows:
            row.fill_(17)
        batch.num_tokens_after_padding = count
        result = state.prepare_engram_inputs(batch, None)
        hashes, rows = result["prepared_engram"]
        assert hashes.shape == (2, count, 4) and torch.all(hashes == -1)
        assert all(row.shape[0] == count and not row.any() for row in rows)
        assert [x.data_ptr() for x in (hashes, *rows)] == pointers
        assert torch.all(state._graph_hashes[:, count:] == 17)
        assert all(torch.all(row[count:] == 17) for row in state._graph_rows)
    state._graph_decode = False
    result = state.prepare_engram_inputs(batch, None)
    assert result["lookback_token_ids"].tolist() == [[-1, -1], [-1, -1]]
    state.model.token_lookback_depth = 0
    assert state.prepare_engram_inputs(batch, None) == {}


@pytest.mark.parametrize(
    "dummy,tokens,mapping,starts,expected",
    [
        (False, 3, [1, 0], [0, 1, 3], True),
        (False, 12, [1, 0], [0, 6, 12], True),
        (True, 3, [1, 0], [0, 1, 3], False),
        (False, 0, [1, 0], [0, 0, 0], False),
        (False, 3, [1, 0, 0], [0, 1, 3], False),
        (False, 3, [[1, 0]], [0, 1, 3], False),
        (False, 8, [1, 0], [0, 1, 8], False),
        (False, 3, [1, 0], [0, 3, 2], False),
    ],
)
def test_rope_hash_fusion_requires_matching_live_request_layout(dummy, tokens, mapping, starts, expected):
    state = runtime.FlashModelState.__new__(runtime.FlashModelState)
    state._decode_optimizations, state._graph_decode = True, True
    state._graph_hashes = torch.empty(2, 16, 4, dtype=torch.int32)
    state.model, state.rope_state = NS(token_lookback_depth=2), object()
    batch = NS(
        is_dummy=dummy,
        num_reqs=2,
        num_tokens_after_padding=tokens,
        idx_mapping=torch.tensor(mapping),
        query_start_loc_np=np.array(starts),
    )
    assert state._can_fuse_rope_hash(batch) == expected


@pytest.mark.parametrize("buffer_cls", [engram.ReadOnlyHostUvaBuffer, engram.ReadOnlySharedUvaBuffer])
def test_readonly_registration_is_private_to_hy4_instance(buffer_cls):
    register = Mock(return_value=17)
    unregister = Mock(return_value=0)
    library = SimpleNamespace(aclrtHostRegisterV2=register, aclrtHostUnregister=unregister)
    buffer = buffer_cls.__new__(buffer_cls)
    # The inherited constructor makes this same assignment. It must not
    # replace the callable used by other models sharing this library.
    buffer.lib = library
    flags = npu.DeviceOperator.host_register_flags()
    assert library.aclrtHostRegisterV2(1, 64, flags) == 17
    assert buffer.lib.aclrtHostRegisterV2(2, 64, flags) == 17
    assert library.aclrtHostRegisterV2(3, 64, flags) == 17
    assert [call.args[2] for call in register.call_args_list] == [flags, flags | 0x8, flags]
    assert library.aclrtHostRegisterV2 is register
    assert buffer.lib.aclrtHostUnregister(2) == 0
    unregister.assert_called_once_with(2)


@pytest.mark.parametrize(
    "tp,fusable,route,storage",
    [
        (1, True, "fused", "bf16"),
        (2, True, "layer", "bf16"),
        (1, False, "layer", "bf16"),
        (1, True, "layer", "int8"),
        (1, True, "layer", "mixed"),
    ],
)
def test_decode_lookup_uses_one_route_for_hash_storage_and_gather(monkeypatch, tp, fusable, route, storage):
    torch = MagicMock()
    fused = Mock(return_value=fusable)
    hash_kernel = Mock()
    monkeypatch.setattr(runtime, "torch", torch)
    monkeypatch.setattr(runtime, "try_gather_decode_engram_rows", fused)
    monkeypatch.setattr(runtime, "fused_engram_hashes", hash_kernel)
    prepare = runtime.FlashModelState.prepare_engram_inputs
    gather = runtime.FlashModelState._prepare_engram_rows
    hashes = MagicMock(shape=(4, 48, 16))
    hashes.__iter__.return_value = range(4)
    rows = tuple(SimpleNamespace(shape=(48, 16 // tp, 96)) for _ in range(4))
    int8_storage = storage == "int8"
    embeddings = tuple(
        SimpleNamespace(
            has_decode_bf16_mapping=not (int8_storage or (storage == "mixed" and i % 2)),
            int8=int8_storage or (storage == "mixed" and bool(i % 2)),
            map_decode_bf16=True,
            _host_buffers={name: NS(ptrs=i) for name in ("weight", "scale")},
            tp_size=tp,
            head_start=0,
            head_end=16 // tp,
            vocab_start=0,
            vocab_end=100 + i,
            _host_weight_ptrs=i,
            fp8=False,
            embedding=SimpleNamespace(
                weight=NS(device=NS(type="cpu"), dtype=torch.bfloat16 if storage == "bf16" else torch.int8)
            ),
            prefetch_rows=Mock(),
        )
        for i in range(4)
    )
    state = SimpleNamespace(
        model=SimpleNamespace(token_lookback_depth=2),
        _graph_decode=True,
        _decode_optimizations=True,
        _engram_embeddings=embeddings,
        _flash_model=Mock(),
        _graph_hashes=hashes,
        prepare_engram_dummy_inputs=lambda *_: {"prepared_engram": (hashes, rows)},
    )
    state._prepare_engram_rows = gather.__get__(state)
    batch = Mock(is_dummy=False)
    prepare(cast(Any, state), batch, Mock(), rope_state=object())
    assert hash_kernel.call_args.kwargs["packed_output"] is None
    if tp == 1 and storage == "bf16":
        fused.assert_called_once_with(hashes, (0, 1, 2, 3), (100, 101, 102, 103), rows)
    else:
        fused.assert_not_called()
    for i, embedding in enumerate(embeddings):
        if route == "layer":
            embedding.prefetch_rows.assert_called_once_with(i, out=rows[i])
        else:
            embedding.prefetch_rows.assert_not_called()


@pytest.mark.parametrize("precise", [False, True])
@pytest.mark.parametrize("mask", [None, [], [True] * 4, [False] * 4, [True, False, True, False]])
def test_fields_match_original_and_groups_remain_independent(precise, mask):
    n = 0 if mask == [] else 4
    common = SimpleNamespace(
        num_reqs=n,
        query_start_loc_cpu=torch.arange(n + 1, dtype=torch.int32) * 6,
        seq_lens_cpu=torch.arange(n, dtype=torch.int32) + 131072,
        is_prefilling=None if mask is None else torch.tensor(mask, dtype=torch.bool),
    )
    prefill = () if mask is None else tuple(mask)
    builder = metadata.FlashMetadataBuilder(
        None, ["attn"], NS(speculative_config=object() if precise else None), torch.device("cpu")
    )
    with metadata.flash_metadata_batch():
        groups = []
        for i in range(7):
            source = NS(**vars(common), block_table_tensor=torch.tensor([i]), slot_mapping=torch.tensor([i + 1]))
            group = builder.build(0, source)
            assert group.block_table is source.block_table_tensor
            assert group.slot_mapping is source.slot_mapping
            assert group.query_start_loc == tuple(common.query_start_loc_cpu.tolist())
            assert group.seq_lens == tuple(common.seq_lens_cpu.tolist())
            assert group.precise_decode_reqs == (tuple(not x for x in prefill) if precise else ())
            assert group.prefill_reqs == prefill
            groups.append(group)
        assert len({id(group) for group in groups}) == 7
        for group in groups[1:]:
            assert group.query_start_loc is groups[0].query_start_loc
            assert group.seq_lens is groups[0].seq_lens
            assert group.precise_decode_reqs is groups[0].precise_decode_reqs
            assert group.prefill_reqs is groups[0].prefill_reqs
        assert [group.block_table.item() for group in groups] == list(range(7))
        assert [group.slot_mapping.item() for group in groups] == list(range(1, 8))
    assert metadata._metadata_batch_fields.get() is None
    # Reused request buffers must acquire fresh fields in the next batch.
    common.seq_lens_cpu.add_(1)
    with metadata.flash_metadata_batch():
        source = NS(**vars(common), block_table_tensor=torch.tensor([0]), slot_mapping=torch.tensor([1]))
        assert builder.build(0, source).seq_lens == tuple(common.seq_lens_cpu.tolist())


def test_distinct_sources_and_request_counts_do_not_alias():
    a = SimpleNamespace(
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 6, 12]),
        seq_lens_cpu=torch.tensor([10, 20]),
        is_prefilling=None,
    )
    b = SimpleNamespace(**vars(a))
    b.seq_lens_cpu = torch.tensor([30, 40])
    with metadata.flash_metadata_batch():
        assert metadata.flash_request_fields(a, True)[1] == (10, 20)
        assert metadata.flash_request_fields(b, True)[1] == (30, 40)
        b.num_reqs = 1
        assert metadata.flash_request_fields(b, True)[1] == (30,)


def test_nested_and_failed_scopes_reset():
    with metadata.flash_metadata_batch():
        outer = metadata._metadata_batch_fields.get()
        with pytest.raises(RuntimeError), metadata.flash_metadata_batch():
            assert metadata._metadata_batch_fields.get() is not outer
            raise RuntimeError("metadata failure")
        assert metadata._metadata_batch_fields.get() is outer
    assert metadata._metadata_batch_fields.get() is None
