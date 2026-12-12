# SPDX-License-Identifier: Apache-2.0
"""Model-state graph selection, attention metadata and Engram input preparation."""

from importlib.util import find_spec
from types import SimpleNamespace
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.models.hy_v4_flash import attention_metadata as metadata
from vllm_ascend.models.hy_v4_flash import config as flash_config
from vllm_ascend.models.hy_v4_flash import model_state as runtime
from vllm_ascend.models.hy_v4_flash.model_state import FlashAclGraphManager as Manager
from vllm_ascend.models.hy_v4_flash.model_state import FlashModelState as State
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def make_state(**fields):
    state = cast(Any, State.__new__(State))
    state.__dict__.update(fields)
    return state


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16])
def test_shared_cache_pool_requires_only_packed_target_specs(dtype):
    from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, MLAAttentionSpec

    from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec

    geometry = dict(block_size=64, num_kv_heads=1, head_size=1000, dtype=dtype)
    full = MLAAttentionSpec(**geometry, cache_dtype_str=flash_config.PACKED_CACHE_FORMAT)
    sliding = SlidingWindowMLASpec(**geometry, cache_dtype_str=flash_config.PACKED_CACHE_FORMAT, sliding_window=512)
    ordinary = MLAAttentionSpec(**geometry, cache_dtype_str="auto")
    hidden = HiddenStateCacheSpec(**geometry)
    for specs, expected in (((full, sliding), True), ((full, ordinary), False), ((hidden,), False)):
        assert State.uses_shared_kv_cache_pool(specs) is expected


def Graph(tasks=(), providers=None):
    return Mock(spec=UpdatableGraph, tasks=list(tasks), provider_sizes=providers or {})


@pytest.fixture(autouse=True)
def replay_boundary(monkeypatch):
    def replay(manager, desc):
        manager.selected = manager.graphs[desc]
        if getattr(manager, "fail", False):
            raise RuntimeError("replay failed")
        return manager.selected

    monkeypatch.setattr(ModelAclGraphManager, "run_fullgraph", replay)
    monkeypatch.setattr(AscendModelState, "prepare_attn", lambda self, batch, *a, **kw: batch)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("length", [2048, 2049])
def test_capture_selection_uses_metadata_and_restores_graph_on_failure(length, fail):
    state = make_state(attn_metadata={"layer": NS(seq_lens=(length, length))})
    manager = cast(Any, Manager.__new__(Manager))
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=12, num_reqs=2)
    long_graph, short_graph = Graph(), Graph()
    manager.graphs = {desc: long_graph}
    manager._short_graphs = {desc: short_graph}
    manager._short_limits = {"layer": 2048}
    manager.model_runner = NS(model_state=state)
    manager.fail = fail
    expected = short_graph if length <= 2048 else long_graph
    if fail:
        with pytest.raises(RuntimeError, match="replay failed"):
            manager.run_fullgraph(desc)
    else:
        assert manager.run_fullgraph(desc) is expected
    assert manager.selected is expected and manager.graphs[desc] is long_graph


lookup = runtime._lookup_engram_rows


def test_native_error_is_not_swallowed():
    with pytest.raises(RuntimeError, match="contract failed: -2"):
        lookup(lambda *args: -2, (1, 2))


@pytest.mark.parametrize(
    "mapped,tp,fusable,route,storage",
    [
        (4, 1, True, "fused", "bf16"),
        (4, 2, True, "layer", "bf16"),
        (4, 1, False, "layer", "bf16"),
        (3, 1, True, "cpu", "bf16"),
        (0, 1, True, "cpu", "bf16"),
        (4, 1, True, "layer", "int8"),
        (4, 1, True, "layer", "mixed"),
        (3, 1, True, "cpu", "int8"),
        (4, 1, True, "cpu", "int8_weight_only"),
        (4, 1, True, "cpu", "int8_scale_only"),
    ],
)
def test_decode_lookup_uses_one_route_for_hash_storage_and_gather(monkeypatch, mapped, tp, fusable, route, storage):
    torch = MagicMock()
    fused = Mock(return_value=fusable)
    cpu = Mock(return_value=True)
    hash_kernel = Mock()
    monkeypatch.setattr(runtime, "torch", torch)
    monkeypatch.setattr(runtime, "try_prepare_engram_rows", cpu)
    monkeypatch.setattr(runtime, "try_gather_decode_engram_rows", fused)
    monkeypatch.setattr(runtime, "fused_engram_hashes", hash_kernel)
    prepare = runtime.FlashModelState.prepare_engram_inputs
    gather = runtime.FlashModelState._prepare_engram_rows
    hashes = MagicMock(shape=(4, 48, 16))
    hashes.__iter__.return_value = range(4)
    rows = tuple(SimpleNamespace(shape=(48, 16 // tp, 96)) for _ in range(4))
    int8_storage = storage.startswith("int8")
    fields = {"int8_weight_only": ("weight",), "int8_scale_only": ("scale",)}.get(storage, ("weight", "scale"))
    embeddings = tuple(
        SimpleNamespace(
            has_decode_bf16_mapping=i < mapped and not (int8_storage or (storage == "mixed" and i % 2)),
            int8=int8_storage or (storage == "mixed" and bool(i % 2)),
            map_decode_bf16=True,
            _host_buffers={name: NS(ptrs=i) for name in fields} if i < mapped else {},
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
    prepare(state, batch, Mock(), rope_state=object())
    packed = hash_kernel.call_args.kwargs["packed_output"]
    assert (packed is not None) == (route == "cpu" and storage == "bf16")
    assert hasattr(state, "_engram_packed_hash_storage") == (route == "cpu" and storage == "bf16")
    assert cpu.call_count == (route == "cpu")
    if route == "cpu":
        assert cpu.call_args.args[3] is packed
    if mapped == 4 and tp == 1 and storage == "bf16":
        fused.assert_called_once_with(hashes, (0, 1, 2, 3), (100, 101, 102, 103), rows)
    else:
        fused.assert_not_called()
    for i, embedding in enumerate(embeddings):
        if route == "layer":
            embedding.prefetch_rows.assert_called_once_with(i, out=rows[i])
        else:
            embedding.prefetch_rows.assert_not_called()


@pytest.mark.parametrize("n", [0, 1, 8, 32])
@pytest.mark.parametrize("precise", [False, True])
@pytest.mark.parametrize("mask", ["none", "decode", "mixed"])
def test_fields_match_original_and_groups_remain_independent(n, precise, mask):
    meta = SimpleNamespace(
        num_reqs=n,
        query_start_loc_cpu=torch.arange(n + 1, dtype=torch.int32) * 6,
        seq_lens_cpu=torch.arange(n, dtype=torch.int32) + 131072,
        is_prefilling=None
        if mask == "none"
        else torch.tensor([mask == "mixed" and i % 2 == 0 for i in range(n)], dtype=torch.bool),
    )
    prefill = () if meta.is_prefilling is None else tuple(meta.is_prefilling[:n].tolist())
    expected = (
        tuple(meta.query_start_loc_cpu[: n + 1].tolist()),
        tuple(meta.seq_lens_cpu[:n].tolist()),
        tuple(not x for x in prefill) if precise else (),
        prefill,
    )
    with metadata.flash_metadata_batch():
        results = [metadata.flash_request_fields(meta, precise) for _ in range(7)]
        assert all(x == expected and x is results[0] for x in results)
        groups = [
            metadata.FlashAttentionMetadata(
                results[i][0],
                results[i][1],
                torch.tensor([i]),
                torch.tensor([i + 1]),
                results[i][2],
                prefill_reqs=results[i][3],
            )
            for i in range(7)
        ]
        assert len({id(x) for x in groups}) == 7
        assert [x.block_table.item() for x in groups] == list(range(7))
        assert [x.slot_mapping.item() for x in groups] == list(range(1, 8))
    assert metadata._metadata_batch_fields.get() is None
    # Same buffers contain the next batch: old values must never survive the scope.
    meta.seq_lens_cpu.add_(1)
    with metadata.flash_metadata_batch():
        assert metadata.flash_request_fields(meta, precise)[1] == tuple(meta.seq_lens_cpu.tolist())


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


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer", "kv_both"])
@pytest.mark.parametrize("ascend_950", [True, False])
def test_decode_policy_distinguishes_mixed_service_from_kv_consumer(monkeypatch, role, ascend_950):
    config = SimpleNamespace(kv_transfer_config=None if role is None else SimpleNamespace(kv_role=role))
    monkeypatch.setattr(flash_config, "is_950", lambda: ascend_950)
    assert flash_config.is_decode_consumer(config) == (role == "kv_consumer")
    assert flash_config.uses_decode_fusions(config) == (ascend_950 and role != "kv_producer")
