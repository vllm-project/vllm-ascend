# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CompilationMode, ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport
from vllm.v1.attention.ops import metadata as upstream_metadata_ops
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.attention.utils import BatchSpec, create_common_attn_metadata
from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.models.qwen4_exp import gbsa, input_adapter, model, model_state, qsa
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

if vllm_version_is("0.36.0"):
    from vllm.v1.worker import cp_utils  # type: ignore[import-not-found]
else:
    from vllm.v1.worker.gpu import cp_utils


@pytest.fixture(autouse=True)
def mock_attention_stream_for_cpu_contracts(monkeypatch):
    # ABI contracts run eagerly, independently of other tests' device mocks.
    monkeypatch.setattr(qsa, "attention_calculation_stream", Mock(), raising=False)
    monkeypatch.setattr(qsa, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)


def test_replicated_qsa_draft_passes_pcp_compatibility(monkeypatch) -> None:
    impl = qsa.AscendQSAImpl(2, 256, 0.0625, 1, "auto")
    layers = {"mtp.layers.0.self_attn": SimpleNamespace(impl=impl)}
    monkeypatch.setattr(cp_utils, "get_layers_from_vllm_config", lambda *_: layers)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2, decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        speculative_config=object(),
    )

    cp_utils.check_attention_cp_compatibility(config, target_layer_names=set())


def test_indexer_accepts_main_packed_inputs_without_fused_preparation() -> None:
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    metadata = SimpleNamespace(num_actual_tokens=2)
    layer._metadata = Mock(return_value=(metadata, metadata))
    layer.skip_topk = False
    query = torch.empty((2, 4, 128))
    keys = torch.empty((2, 1, 128))
    layer.project_qk = Mock(return_value=(query, keys))
    layer._update_and_compress = Mock()
    selected = torch.zeros((2, 3), dtype=torch.int32)
    layer._select = Mock(return_value=selected)
    # Deterministic input: assert_close treats NaN as unequal to itself, so
    # uninitialized memory would make the slice comparison below flaky.
    hidden_states = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    positions = torch.arange(4)
    gate = torch.full((2, 2, 4), 7.0)

    indices, main_outputs = layer(
        hidden_states,
        positions,
        selected,
        attn=SimpleNamespace(use_fused_qsa_prepare=True),
        qkv=torch.empty((2, 24)),
        slot_mapping=torch.arange(2),
        gate_out=gate,
    )

    assert indices is selected and main_outputs is None
    projected_hidden, projected_positions = layer.project_qk.call_args.args
    torch.testing.assert_close(projected_hidden, hidden_states[:2])
    torch.testing.assert_close(projected_positions, positions[:2])
    layer._update_and_compress.assert_called_once_with(keys, projected_positions, metadata, metadata, pcp_payload=None)
    layer._select.assert_called_once_with(
        query,
        metadata,
        selected,
        main_key=None,
        main_value=None,
        main_key_cache=None,
        main_value_cache=None,
        main_slot_mapping=None,
        main_source_row_map=None,
        union_only=False,
    )
    torch.testing.assert_close(gate, torch.full_like(gate, 7.0))


@pytest.mark.parametrize("axes", [1, 3])
def test_indexer_rotary_passes_full_cache_and_strided_positions(monkeypatch, axes) -> None:
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    cache = torch.arange(5 * 64, dtype=torch.float32).reshape(5, 64)
    layer.rotary_emb = SimpleNamespace(
        _match_cos_sin_cache_dtype=Mock(return_value=cache),
        mrope_section=[11, 11, 10],
        rotary_dim=64,
    )
    storage = torch.tensor([[-1, 0, 2, 0, 8, 0]]).expand(3, -1).clone()
    positions = storage[:, ::2] if axes == 3 else storage[0, ::2]
    tensor = torch.empty((3, 4, 128), dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6)
    kernel = Mock(return_value=tensor)
    monkeypatch.setattr(torch.ops.vllm, "triton_qsa_rmsnorm_mrope", kernel)

    assert layer._fused_norm_rope(tensor, norm, positions) is tensor
    arguments = kernel.call_args.kwargs
    assert arguments["cos_sin"] is cache
    assert arguments["positions"] is positions
    assert arguments["tensor"] is tensor
    assert arguments["weight"] is norm.weight


def test_main_falls_back_when_fused_projection_abi_is_not_satisfied(monkeypatch) -> None:
    upstream_projection = Mock(return_value=("q", "k", "v", "gate"))
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAAttention,
        "_project_qkv_gate",
        upstream_projection,
    )
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.self_attn.attn"
    layer._main_fused_norm_rope_eligible = Mock(return_value=False)
    qkv = torch.empty((2, 8))
    positions = torch.arange(2)

    assert layer._project_qkv_gate(qkv, positions) == ("q", "k", "v", "gate")
    upstream_projection.assert_called_once_with(qkv, positions)


def test_indexer_query_falls_back_when_fused_abi_is_not_satisfied(monkeypatch) -> None:
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.index_n_heads, layer.index_head_dim, layer.index_kv_heads = 2, 4, 1
    projected = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    layer.index_qk_proj = Mock(return_value=(projected, None))
    layer._fused_norm_rope_eligible = Mock(return_value=False)
    layer.q_layernorm, layer.rotary_emb = object(), object()
    layer.indexer_dtype = projected.dtype
    norm = Mock(side_effect=lambda _norm, rows: rows + 1)
    rope = Mock(side_effect=lambda _rotary, _positions, rows: rows + 2)
    monkeypatch.setattr(qsa.upstream_indexer, "apply_qsa_rmsnorm", norm)
    monkeypatch.setattr(qsa.upstream_indexer, "apply_qsa_rope", rope)
    hidden, positions = torch.zeros(2, 8), torch.arange(2)
    query, key = layer.project_qk(hidden, positions)
    # Fallback reuses the first projection; calling upstream project_qk again
    # would duplicate its matmul and fail the once-only assertion.
    layer.index_qk_proj.assert_called_once_with(hidden)
    norm.assert_called_once()
    rope.assert_called_once()
    torch.testing.assert_close(query, projected[:, :8].reshape(2, 2, 4) + 3)
    torch.testing.assert_close(key, projected[:, 8:].reshape(2, 1, 4))


def test_indexer_compressed_key_falls_back_when_fused_abi_is_not_satisfied(monkeypatch) -> None:
    upstream_projection = Mock(return_value="keys")
    monkeypatch.setattr(
        qsa.upstream_indexer.QSAIndexer,
        "normalize_compressed_keys",
        upstream_projection,
    )
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.index_head_dim = 4
    layer.rotary_emb = SimpleNamespace(mrope_section=[1, 1, 0])
    layer._fused_norm_rope_eligible = Mock(return_value=False)
    pooled = torch.empty((2, 4))
    first_positions = torch.arange(6).reshape(2, 3)

    assert layer.normalize_compressed_keys(pooled, first_positions) == "keys"
    upstream_projection.assert_called_once_with(pooled, first_positions)


def test_text_only_indexer_uses_fused_rope_without_mrope_sections(monkeypatch) -> None:
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = 4
    indexer.index_kv_heads = 1
    indexer.index_head_dim = 128
    norm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    indexer.q_layernorm = norm
    indexer.k_layernorm = norm
    cache = torch.arange(256, dtype=torch.bfloat16).reshape(4, 64)
    indexer.rotary_emb = SimpleNamespace(rotary_dim=64, is_neox_style=True, _match_cos_sin_cache_dtype=lambda _: cache)
    projection = torch.ones(2, 5 * 128, dtype=torch.bfloat16)
    indexer.index_qk_proj = lambda _: (projection, None)
    fused = Mock(side_effect=lambda **kwargs: kwargs["tensor"])
    monkeypatch.setattr(torch.ops.vllm, "triton_qsa_rmsnorm_mrope", fused, raising=False)
    positions = torch.tensor([1, 3])

    queries, keys = indexer.project_qk(torch.empty(2, 16), positions)
    indexer.normalize_compressed_keys(keys, positions[:, None])

    assert queries.shape == (2, 4, 128)
    assert keys.shape == (2, 1, 128)
    assert fused.call_count == 2
    for call in fused.call_args_list:
        assert call.kwargs["mrope_section"] == []
        assert call.kwargs["cos_sin"] is cache
        torch.testing.assert_close(call.kwargs["positions"], positions)


@pytest.mark.parametrize("precomputed_index", [False, True])
@pytest.mark.parametrize("pcp_mode", ["none", "restore", "row_map", "skip_topk"])
def test_fused_prepare_upstream_abi_materializes_qkv_and_gate(monkeypatch, pcp_mode, precomputed_index) -> None:
    pcp = pcp_mode != "none"
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: pcp_mode in ("row_map", "skip_topk"))
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.self_attn.attn"
    layer.num_heads = 2
    layer.num_kv_heads = 1
    layer.head_dim = 4
    layer.kv_cache = (torch.empty(1), torch.empty(1))
    layer.topk_indices_buffer = torch.empty((2, 3), dtype=torch.int32)

    main_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.tensor([0, 1]),
    )
    side_prefix = "model.layers.0.self_attn.indexer.raw_key_cache"
    side_metadata = SimpleNamespace(
        num_actual_tokens=2,
        token_to_req=torch.tensor([0, 0]),
        logical_positions=torch.tensor([0, 1]),
        seq_lens=torch.tensor([2]),
    )
    if pcp:
        side_metadata.pcp_context = SimpleNamespace(
            local_num_tokens=2,
            global_batch=SimpleNamespace(num_tokens=4),
            hidden_restore_idx=torch.tensor([0, 2, 3, 1]),
        )
        monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
        gather = Mock(side_effect=lambda rows, *args, **kwargs: (torch.cat((rows, rows + 100)), None))
        monkeypatch.setattr(qsa, "all_gather_async", gather)
        main_metadata.slot_mapping = torch.tensor([4, 5, 6, 7])
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={
                layer.layer_name: main_metadata,
                side_prefix: side_metadata,
            }
        ),
    )

    selected = torch.zeros((2, 3), dtype=torch.int32)
    # Main's indexer returns (selection, prepared main outputs).
    indexer = Mock(return_value=(selected, None))
    indexer.output_width = 3
    indexer.skip_topk = pcp_mode == "skip_topk"
    indexer.raw_key_cache = SimpleNamespace(prefix=side_prefix)
    layer.indexer = indexer
    layer.impl = Mock()

    projected_q = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    projected_k = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    projected_v = projected_k + 10
    projected_gate = projected_q + 20

    def project_into_gate(qkv, positions, *, gate_out):
        gate_out.copy_(projected_gate.view_as(gate_out))
        return projected_q, projected_k, projected_v, gate_out

    layer._project_qkv_gate = Mock(side_effect=project_into_gate)

    hidden_states = torch.empty((2, 8))
    positions = torch.arange(2)
    qkv = torch.empty((2, 24))
    output = torch.empty((2, 2, 4))
    gate = torch.empty_like(output)

    index_query = torch.ones(2, 4, 128) if precomputed_index else None
    index_key = torch.ones(2, 1, 128) if precomputed_index else None
    layer._run_qsa(
        hidden_states,
        positions,
        None,
        None,
        None,
        output,
        qkv=qkv,
        gate=gate,
        projected_index_query=index_query,
        projected_index_key=index_key,
    )

    assert indexer.call_args.kwargs["projected_index_query"] is index_query
    assert indexer.call_args.kwargs["projected_index_key"] is index_key
    layer._project_qkv_gate.assert_called_once_with(qkv, positions, gate_out=gate)
    torch.testing.assert_close(gate, projected_gate.view_as(gate))
    layer.impl.do_kv_cache_update.assert_called_once()
    update_args = layer.impl.do_kv_cache_update.call_args.args
    expected_key = projected_k.view(2, 1, 4)
    expected_value = projected_v.view(2, 1, 4)
    if pcp_mode in ("restore", "skip_topk"):
        order = [0, 2, 3, 1]
        expected_key = torch.cat((expected_key, expected_key + 100))[order]
        expected_value = torch.cat((expected_value, expected_value + 100))[order]
    elif pcp_mode == "row_map":
        expected_key = torch.cat((expected_key, expected_key + 100))
        expected_value = torch.cat((expected_value, expected_value + 100))
    torch.testing.assert_close(update_args[1], expected_key)
    torch.testing.assert_close(update_args[2], expected_value)
    torch.testing.assert_close(update_args[4], main_metadata.slot_mapping)
    update_kwargs = layer.impl.do_kv_cache_update.call_args.kwargs
    if pcp_mode == "row_map":
        torch.testing.assert_close(update_kwargs["source_row_map"], side_metadata.pcp_context.hidden_restore_idx)
    else:
        assert update_kwargs == {}
    assert layer.impl.forward_qsa.call_count + layer.impl.forward.call_count == 1
    forward_call = layer.impl.forward
    forward_args = forward_call.call_args.args
    torch.testing.assert_close(forward_args[1], projected_q.view(2, 2, 4))


def test_pcp_row_map_keeps_full_graph_padding_slots_as_destinations(monkeypatch) -> None:
    local_rows = torch.arange(3, dtype=torch.float32).view(3, 1, 1)
    gathered_rows = torch.arange(6, dtype=torch.float32).view(6, 1, 1)
    restore_idx = torch.tensor([0, 3, 4, 1, 0, 0], dtype=torch.int64)
    context = SimpleNamespace(local_num_tokens=3, hidden_restore_idx=restore_idx)
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
    monkeypatch.setattr(qsa, "all_gather_async", lambda *_args, **_kwargs: (gathered_rows, None))

    rows, source_row_map = qsa._gather_pcp_cache_rows_for_store(
        local_rows,
        context,
        6,
        allow_source_row_map=True,
    )

    assert rows is gathered_rows
    assert source_row_map.data_ptr() == restore_idx.data_ptr()
    torch.testing.assert_close(source_row_map, restore_idx)
    assert source_row_map.shape == (6,)
    torch.testing.assert_close(source_row_map[-2:], torch.zeros(2, dtype=torch.int64))

    slots = torch.tensor([40, 41, 42, 43, -1, -1])
    stores = Mock()
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", stores)
    key_cache, value_cache = torch.empty(1, 128, 1, 1), torch.empty(1, 128, 1, 1)
    qsa.AscendQSAImpl.do_kv_cache_update(
        object(),
        object(),
        rows,
        rows + 100,
        (key_cache, value_cache),
        slots,
        source_row_map=source_row_map,
    )

    assert stores.call_count == 2
    assert stores.call_args_list[0].args[0] is key_cache
    assert stores.call_args_list[1].args[0] is value_cache
    for call in stores.call_args_list:
        torch.testing.assert_close(call.args[1], slots)
        assert call.args[3] is source_row_map
        torch.testing.assert_close(call.args[1][-2:], torch.tensor([-1, -1]))


@pytest.fixture
def non_dcp_config():
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )


def test_fused_prepare_zeros_gate_without_runtime_metadata(monkeypatch, non_dcp_config) -> None:
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.vllm_config = non_dcp_config
    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    output = torch.ones((2, 2, 4))
    gate = torch.ones_like(output)

    layer._run_qsa(
        torch.empty((2, 8)),
        torch.arange(2),
        None,
        None,
        None,
        output,
        qkv=torch.empty((2, 24)),
        gate=gate,
    )

    assert not output.any()
    assert not gate.any()


@pytest.mark.parametrize(
    ("hotpath", "skip_topk", "row_map_enabled"),
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_pcp_indexer_compresses_complete_groups_across_ranks(monkeypatch, hotpath, skip_topk, row_map_enabled) -> None:
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compress_ratio = 4
    indexer.skip_topk = skip_topk
    indexer._fused_norm_rope_eligible = Mock(return_value=False)
    indexer._fused_compression_eligible = Mock(return_value=False)
    indexer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: torch.empty(1))
    indexer.raw_key_cache = SimpleNamespace(key_cache=torch.empty(1), rope_position_cache=None)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=torch.empty(1))
    indexer.normalize_compressed_keys = lambda keys, positions: keys
    global_keys = torch.tensor([10, 11, 12, 13]).view(4, 1, 1)
    raw_write = SimpleNamespace(
        num_actual_tokens=4,
        block_table=torch.tensor([[1]]),
        token_to_req=torch.tensor([0, 0, 0, 0]),
        query_start_loc=torch.tensor([0, 4]),
        logical_positions=torch.arange(4),
        slot_mapping=torch.tensor([4, 5, 6, 7]),
    )
    compressed_write = SimpleNamespace(slot_mapping=torch.tensor([-1, -1, -1, 8]))
    local_keys = global_keys[[0, 3, 0]]
    gathered = torch.cat((local_keys, global_keys[[1, 2, 0]]))
    context = SimpleNamespace(
        local_num_tokens=3, global_batch=SimpleNamespace(num_tokens=4), hidden_restore_idx=torch.tensor([0, 3, 4, 1, 0])
    )
    raw = SimpleNamespace(pcp_context=context, write_metadata=raw_write)
    compressed = SimpleNamespace(write_metadata=compressed_write)
    compress = Mock(return_value=(torch.empty(1), torch.empty(1)))
    store = Mock()
    group = object()
    all_gather = Mock(return_value=(gathered, None))
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: group)
    monkeypatch.setattr(qsa, "all_gather_async", all_gather)
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: hotpath)
    monkeypatch.setattr(qsa, "_compress_qsa_groups", compress)
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", store)

    indexer._update_and_compress(local_keys, torch.tensor([0, 3, 0]), raw, compressed)

    all_gather.assert_called_once_with(local_keys, group, async_op=False)
    compression_args = compress.call_args.args
    compression_kwargs = compress.call_args.kwargs
    if row_map_enabled:
        torch.testing.assert_close(compression_args[0], gathered)
        torch.testing.assert_close(compression_kwargs["source_row_map"], context.hidden_restore_idx[:4])
        torch.testing.assert_close(
            compression_args[0].index_select(0, compression_kwargs["source_row_map"]), global_keys
        )
    else:
        torch.testing.assert_close(compression_args[0], global_keys)
        assert compression_kwargs == {}
    torch.testing.assert_close(compression_args[6], raw_write.logical_positions)
    torch.testing.assert_close(compression_args[7], compressed_write.slot_mapping)
    torch.testing.assert_close(store.call_args_list[1].args[1], raw_write.slot_mapping)
    if row_map_enabled:
        torch.testing.assert_close(store.call_args_list[1].args[3], context.hidden_restore_idx[:4])
    else:
        assert len(store.call_args_list[1].args) == 3


def test_pcp_indexer_row_map_keeps_raw_key_and_position_slots_logical(monkeypatch) -> None:
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compress_ratio = 4
    indexer.skip_topk = False
    indexer._fused_norm_rope_eligible = Mock(return_value=False)
    indexer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: torch.empty(1))
    raw_cache = torch.empty(1)
    position_cache = torch.empty(1)
    indexer.raw_key_cache = SimpleNamespace(key_cache=raw_cache, rope_position_cache=position_cache)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=torch.empty(1))
    indexer.normalize_compressed_keys = lambda keys, positions: keys
    local_keys = torch.tensor([10, 13, 10]).view(3, 1, 1)
    local_positions = torch.tensor([[0, 3, 0], [10, 13, 10], [20, 23, 20]])
    gathered_keys = torch.tensor([10, 13, 10, 11, 12, 10]).view(6, 1, 1)
    gathered_positions = torch.tensor([[0, 10, 20], [3, 13, 23], [0, 10, 20], [1, 11, 21], [2, 12, 22], [0, 10, 20]])
    row_map = torch.tensor([0, 3, 4, 1, 0, 0], dtype=torch.int64)
    context = SimpleNamespace(local_num_tokens=3, hidden_restore_idx=row_map)
    raw_write = SimpleNamespace(
        num_actual_tokens=6,
        block_table=torch.tensor([[1]]),
        token_to_req=torch.tensor([0, 0, 0, 0, 0, 0]),
        query_start_loc=torch.tensor([0, 4]),
        logical_positions=torch.arange(6),
        slot_mapping=torch.tensor([40, 41, 42, 43, -1, -1]),
    )
    compressed_write = SimpleNamespace(slot_mapping=torch.tensor([-1, -1, -1, 80, -1, -1]))
    raw = SimpleNamespace(pcp_context=context, write_metadata=raw_write)
    compressed = SimpleNamespace(write_metadata=compressed_write)
    gathers = iter((gathered_keys, gathered_positions))
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
    monkeypatch.setattr(qsa, "all_gather_async", lambda *_args, **_kwargs: (next(gathers), None))
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(
        qsa.qsa_indexer,
        "canonical_qsa_rope_positions",
        lambda positions: positions.movedim(0, -1).unsqueeze(1),
    )
    compress = Mock(return_value=(torch.empty(1), torch.empty(1)))
    monkeypatch.setattr(qsa, "_compress_qsa_groups", compress)
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", Mock())
    paired_store = Mock()
    monkeypatch.setattr(qsa, "qsa_store_key_position_rows_fused", paired_store)

    indexer._update_and_compress(local_keys, local_positions, raw, compressed)

    compression_args = compress.call_args.args
    torch.testing.assert_close(compression_args[0], gathered_keys)
    torch.testing.assert_close(compression_args[1], gathered_positions.unsqueeze(1))
    torch.testing.assert_close(compress.call_args.kwargs["source_row_map"], row_map)
    store_args = paired_store.call_args.args
    assert store_args[0] is raw_cache and store_args[1] is position_cache
    torch.testing.assert_close(store_args[2], raw_write.slot_mapping)
    torch.testing.assert_close(store_args[3], gathered_keys)
    torch.testing.assert_close(store_args[4], gathered_positions.unsqueeze(1))
    torch.testing.assert_close(store_args[5], row_map)
    torch.testing.assert_close(store_args[2][-2:], torch.tensor([-1, -1]))
    torch.testing.assert_close(compression_args[7][-2:], torch.tensor([-1, -1]))


@pytest.mark.parametrize("draft_tokens,expected", [(3, 8), (5, 16)])
def test_raw_key_ring_covers_drafts_and_divides_cache_block(draft_tokens, expected):
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}), num_speculative_tokens=draft_tokens
    )
    cache = qsa.upstream_indexer.QSARawKeyCache(
        vllm_config=config,
        cache_config=SimpleNamespace(block_size=128),
        head_size=128,
        dtype=torch.bfloat16,
        compress_ratio=4,
        prefix="raw",
        cache_rope_positions=True,
    )
    spec = cache.get_kv_cache_config(config).spec
    assert spec.block_size == expected
    assert spec.head_size == cache.head_size


def test_pcp_indexer_replaces_registered_cache_owners() -> None:
    static_context: dict[str, object] = {}
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=static_context))
    cache_args = dict(
        vllm_config=config,
        cache_config=SimpleNamespace(block_size=128),
        dtype=torch.bfloat16,
        head_size=128,
        compress_ratio=4,
    )
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.raw_key_cache = qsa.QSARawKeyCache(**cache_args, prefix="raw", cache_rope_positions=True)
    indexer.compressed_key_cache = qsa.qsa_indexer.QSACompressedKeyCache(**cache_args, prefix="compressed")
    raw, compressed = indexer.raw_key_cache, indexer.compressed_key_cache

    indexer.configure_pcp_cache_backends(config)

    assert static_context == {"raw": indexer.raw_key_cache, "compressed": indexer.compressed_key_cache}
    assert indexer.raw_key_cache is not raw
    assert indexer.compressed_key_cache is not compressed
    assert indexer.raw_key_cache.cache_rope_positions
    for original, cache in ((raw, indexer.raw_key_cache), (compressed, indexer.compressed_key_cache)):
        assert cache.head_size == original.head_size
        assert cache.compress_ratio == original.compress_ratio
        assert cache.get_attn_backend().supports_pcp()
        assert cache.get_attn_backend().get_builder_cls() is qsa.AscendPCPQSAIndexerMetadataBuilder


def test_pcp_indexer_global_write_invalidates_the_local_layout(monkeypatch, non_dcp_config) -> None:
    local_starts = torch.tensor([0, 2], dtype=torch.int32)
    global_starts = torch.tensor([0, 5], dtype=torch.int32)
    table = torch.tensor([[0]], dtype=torch.int32)
    context = SimpleNamespace(
        local_token_indices=torch.arange(2),
        global_batch=SimpleNamespace(
            num_reqs=1,
            num_tokens=5,
            query_start_loc=global_starts,
            query_start_loc_np=global_starts.numpy(),
            seq_lens=global_starts[1:],
            positions=torch.arange(5),
            num_scheduled_tokens=global_starts[1:].numpy(),
        ),
        global_block_tables=table.unsqueeze(0),
        global_slot_mappings=torch.arange(5).unsqueeze(0),
    )
    common = AscendCommonAttentionMetadata(
        query_start_loc=local_starts,
        query_start_loc_cpu=local_starts,
        seq_lens=local_starts[1:],
        num_reqs=1,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=5,
        block_table_tensor=table,
        slot_mapping=torch.arange(2),
        pcp_context=context,
        pcp_cache_group_idx=0,
    )
    local_mapping = torch.zeros(2, dtype=torch.int32)
    common._token_to_req_indices_cache = local_mapping
    common._num_computed_tokens_cache = torch.tensor([0])
    monkeypatch.setattr(qsa.QSAIndexerMetadataBuilder, "build", lambda *_: SimpleNamespace())
    builder = qsa.AscendPCPQSAIndexerMetadataBuilder.__new__(qsa.AscendPCPQSAIndexerMetadataBuilder)
    builder.vllm_config = non_dcp_config
    builder.write_builder = Mock()

    builder.build(0, common)

    global_common = builder.write_builder.build.call_args.args[1]
    assert global_common.num_actual_tokens == 5
    assert global_common._token_to_req_indices_cache is None
    assert global_common._num_computed_tokens_cache is None
    assert common._token_to_req_indices_cache is local_mapping


@pytest.fixture
def cpu_token_to_req(monkeypatch):
    def token_to_req(query_starts, out, num_mapped, num_tokens):
        tokens = torch.arange(num_tokens, dtype=query_starts.dtype)
        requests = torch.searchsorted(query_starts[1:], tokens, right=True)
        out[:num_tokens].copy_(torch.where(tokens < num_mapped, requests, 0))
        return out[:num_tokens]

    monkeypatch.setattr(upstream_metadata_ops, "compute_token_to_req_indices", token_to_req)


@pytest.mark.parametrize("prefill", [True, False])
def test_dcp_builders_use_owner_slots_and_global_history(cpu_token_to_req, monkeypatch, prefill):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=128),
        model_config=SimpleNamespace(max_model_len=512),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=5),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=4),
        speculative_config=None,
        compilation_config=SimpleNamespace(static_forward_context={}),
        num_speculative_tokens=0,
    )
    spec = MLAAttentionSpec(block_size=512, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    device = torch.device("cpu")
    main = qsa.AscendQSAMetadataBuilder(spec, ["main"], config, device)
    assert main.get_cudagraph_support(config, spec) == AttentionCGSupport.NEVER
    assert not main.supports_draft_decode_metadata_update
    assert qsa.AscendPCPQSAIndexerBackend.supports_dcp()
    indexer = qsa.AscendPCPQSAIndexerMetadataBuilder(spec, ["indexer"], config, device)
    raw_cache = qsa.AscendPCPQSARawKeyCache(
        head_size=128,
        dtype=torch.bfloat16,
        cache_config=SimpleNamespace(block_size=512),
        prefix="raw",
        vllm_config=config,
        compress_ratio=4,
    )
    raw_spec = raw_cache.get_kv_cache_config(config).spec
    assert not raw_spec.dcp_sharded
    raw_builder = qsa.AscendPCPQSAIndexerMetadataBuilder(raw_spec, ["raw"], config, device)
    # Rank 0 reads the head and tail separately. Compression sees all four rows across the owner boundary.
    indices = torch.tensor([0, 3] if prefill else [0])
    slots = torch.tensor([126, 127, -1, -1] if prefill else [-1])
    batch = AscendInputBatch.make_dummy(1, len(slots), AscendInputBuffers(1, 4, device), is_padding=False)
    batch.is_prefilling_np[:] = prefill
    batch.seq_lens.fill_(130 if prefill else 132)
    batch.seq_lens_cpu_upper_bound = batch.seq_lens
    batch.positions = torch.arange(126, 130) if prefill else torch.tensor([131])
    local = BatchSpec([127, 130], [1, 1]) if prefill else BatchSpec([132], [1])
    common = create_common_attn_metadata(local, spec.block_size, device)
    common.is_prefilling = torch.full((len(local.seq_lens),), prefill)
    common.block_table_tensor.zero_()
    common.slot_mapping = slots[indices]
    common.pcp_cache_group_idx = 0
    common.pcp_context = AscendPCPAttentionContext(
        global_batch=batch,
        global_block_tables=(common.block_table_tensor[:1],),
        global_slot_mappings=slots[None],
        local_token_indices=indices,
        hidden_restore_idx=torch.tensor([0, 2, 3, 1] if prefill else [0]),
        local_to_global_req_indices=(0, 0) if prefill else None,
    )
    slot_kernel = Mock()
    monkeypatch.setattr(qsa, "get_compressed_slot_mapping", slot_kernel)
    main_view = main.build(0, common)
    read = indexer.build(0, common)
    raw = raw_builder.build(0, common)
    assert not hasattr(raw, "qsa_dcp_batches") and slot_kernel.call_count == 1
    write = read.write_metadata if prefill else read
    assert hasattr(read, "write_metadata") == prefill
    args, kwargs = slot_kernel.call_args
    assert args[0] == len(slots) and kwargs["out"] is write.slot_mapping
    assert kwargs["dcp_world_size"] == 2 and kwargs["cp_interleave"] == 128
    torch.testing.assert_close(args[1], slots)
    torch.testing.assert_close(main_view.slot_mapping, slots if prefill else common.slot_mapping)
    _, _, index_view = read.qsa_dcp_batches[0].views[0]
    _, _, attention_view = main_view.qsa_dcp_batches[0].views[0]
    for view in (index_view, attention_view):
        torch.testing.assert_close(view.query_start_loc, common.query_start_loc, check_dtype=False)
    layer = SimpleNamespace(
        layer_name="main",
        rotary_emb=SimpleNamespace(),
        topk_indices_buffer=torch.empty((len(indices), 7), dtype=torch.int32),
        indexer=SimpleNamespace(
            raw_key_cache=raw_cache,
            compressed_key_cache=SimpleNamespace(prefix="indexer"),
            index_n_heads=2,
            index_head_dim=128,
            compress_ratio=4,
            token_topk=16,
        ),
    )
    step_metadata = {"main": main_view, "raw": raw, "indexer": read}
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([layer], max_num_tokens=len(indices))
    adapter.prepare_attention_metadata(step_metadata, full_graph=False)
    assert not hasattr(read, "qsa_lightning_v2_metadata") and not hasattr(main_view, "qsa_gbsa_metadata")
    monkeypatch.delattr("vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton.prepare_qsa_lengths")
    config.compilation_config.static_forward_context["main"] = layer
    main.prepare_step_metadata(step_metadata, ["main"], len(indices), set())
    torch.testing.assert_close(index_view.qsa_cu_seqlens_q, common.query_start_loc)
    torch.testing.assert_close(index_view.qsa_compressed_lengths, read.seq_lens // 4)
    torch.testing.assert_close(index_view.qsa_residual_lengths, read.seq_lens % 4)
    assert index_view.qsa_score_weights.shape == (len(indices), 2)
    if prefill:
        (prepared,) = attention_view.qsa_request_plan.prepared_union_batches
        torch.testing.assert_close(prepared.block_table, attention_view.block_table)
        assert prepared.sparse_counts.tolist() == [[4, 4]]
        torch.testing.assert_close(prepared.seq_lens, read.seq_lens)
    else:
        assert not main_view.qsa_dcp_prefill_views


@pytest.mark.parametrize("speculative_config", [None, SimpleNamespace(method="mtp")])
def test_qwen_model_state_scopes_indexer_metadata_to_runtime_mode(monkeypatch, speculative_config):
    def init_parent(state, *args):
        state.uses_ngram_embedding = False
        state.max_num_tokens = 4

    monkeypatch.setattr(model_state.Qwen4ExpModelState, "__init__", init_parent)
    layer = SimpleNamespace(layer_name="qsa", rotary_emb=None, hisparse_cache=object())
    monkeypatch.setattr("vllm.config.get_layers_from_vllm_config", lambda *_: {"qsa": layer})
    config = SimpleNamespace(
        speculative_config=speculative_config,
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, data_parallel_size=1, tensor_parallel_size=1),
    )
    state = AscendQwen4ExpModelState(config, torch.nn.Identity(), None, torch.device("cpu"))
    state.vllm_config = config
    state.qsa_prepared_input_adapter = Mock()

    def build(*args, **kwargs):
        return {"scope": qsa._qsa_metadata_options.get()}

    monkeypatch.setattr(AscendMambaHybridModelState, "prepare_attn", build)

    def prepare(batch, mode, *args, **kwargs):
        metadata = state.prepare_attn(batch, mode, (), torch.empty(0), [], KVCacheConfig(0, [], []), *args, **kwargs)
        full_graph, use_triton = metadata["scope"]
        assert full_graph == (mode == CUDAGraphMode.FULL)
        state.qsa_prepared_input_adapter.prepare_attention_metadata.assert_called_with(metadata, full_graph=full_graph)
        assert qsa._qsa_metadata_options.get() == (False, False)
        return use_triton

    batch = SimpleNamespace(is_dummy=False, num_tokens=2, num_tokens_after_padding=2)
    padded = SimpleNamespace(is_dummy=False, num_tokens=3, num_tokens_after_padding=4)
    idle = SimpleNamespace(is_dummy=True)
    assert prepare(batch, CUDAGraphMode.NONE)
    assert prepare(batch, CUDAGraphMode.FULL)
    assert not prepare(padded, CUDAGraphMode.FULL)
    assert not prepare(batch, CUDAGraphMode.FULL, for_capture=True)
    assert not prepare(batch, CUDAGraphMode.FULL, True)
    assert not prepare(idle, CUDAGraphMode.FULL)
    config.parallel_config.data_parallel_size = 4
    assert prepare(padded, CUDAGraphMode.FULL)
    assert prepare(idle, CUDAGraphMode.FULL, for_capture=True)


@pytest.mark.parametrize("full_graph", [True, False])
@pytest.mark.parametrize("live_reqs", [13, 14])
def test_qsa_decode_maps_only_live_rows(cpu_token_to_req, full_graph, live_reqs):
    live_tokens = live_reqs * 4
    expected_rows = 56 if full_graph else live_tokens
    spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        compilation_config=SimpleNamespace(static_forward_context={}),
        scheduler_config=SimpleNamespace(max_num_seqs=14, max_num_batched_tokens=56),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, parallel_drafting=False, max_num_new_slots_for_drafting=0
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    device = torch.device("cpu")
    indexer = qsa.QSAIndexerMetadataBuilder(spec, ["indexer"], config, device)
    main = qsa.AscendQSAMetadataBuilder(spec, ["main"], config, device)
    other = Mock()
    other.build.side_effect = lambda common_prefix_len, common_attn_metadata: common_attn_metadata
    groups = [
        AttentionGroup(
            backend=backend, layer_names=[name], kv_cache_spec=spec, kv_cache_group_id=0, metadata_builders=[builder]
        )
        for name, backend, builder in (
            ("indexer", qsa.QSAIndexerBackend, indexer),
            ("main", qsa.AscendQSABackend, main),
            ("other", AttentionBackend, other),
        )
    ]
    starts = torch.arange(0, 57, 4, dtype=torch.int32)
    kv_group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    with qsa.qsa_metadata_build_scope(full_graph=full_graph):
        metadata = build_attn_metadata(
            attn_groups=[groups],
            num_reqs=14,
            num_actual_reqs=live_reqs,
            num_tokens=56,
            num_actual_tokens=live_tokens,
            query_start_loc_gpu=starts,
            query_start_loc_cpu=starts,
            max_query_len=4,
            seq_lens=torch.full((14,), 100, dtype=torch.int32),
            max_seq_len=100,
            is_prefilling=torch.zeros(14, dtype=torch.bool),
            block_tables=(torch.zeros((14, 7), dtype=torch.int32),),
            slot_mappings=(torch.arange(56),),
            kv_cache_config=KVCacheConfig(1, [], [kv_group]),
            full_graph_mode=full_graph,
        )
    assert metadata["indexer"].num_actual_tokens == metadata["main"].num_actual_tokens == expected_rows
    assert metadata["indexer"].logical_positions.tolist() == [96, 97, 98, 99] * live_reqs + [-1] * (
        expected_rows - live_tokens
    )
    assert metadata["other"].num_actual_tokens == live_tokens
    if full_graph:
        assert metadata["main"].qsa_graph_query_offsets is starts
    if live_reqs == 14 and not full_graph:
        torch.testing.assert_close(metadata["main"].qsa_request_cu_q, starts.long())
    else:
        assert getattr(metadata["main"], "qsa_request_cu_q", None) is None


@pytest.mark.parametrize("local_live_tokens", [0, 1, 2])
def test_pcp_qsa_full_graph_keeps_capture_and_replay_extents(monkeypatch, cpu_token_to_req, local_live_tokens) -> None:
    """Keep graph buffers fixed while PCP live rows change between capture and replay."""
    local_table = torch.tensor([[3], [0]], dtype=torch.int32)
    global_table = torch.tensor([[3], [4], [0], [0]], dtype=torch.int32)
    global_slots = torch.full((1, 4), -1, dtype=torch.long)
    restore = torch.arange(4)
    kv_cache_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4
    )
    indexer_builder = qsa.AscendPCPQSAIndexerMetadataBuilder(
        kv_cache_spec,
        ["indexer"],
        SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={}),
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4),
            speculative_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        torch.device("cpu"),
    )
    main_builder = qsa.AscendQSAMetadataBuilder(
        kv_cache_spec, ["main"], indexer_builder.vllm_config, torch.device("cpu")
    )

    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda _, prefix_len, common, fast_build=False: SimpleNamespace(num_actual_tokens=common.num_actual_tokens),
    )
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
    monkeypatch.setattr(qsa, "all_gather_async", lambda rows, *_args, **_kwargs: (torch.cat((rows, rows + 2)), None))
    groups = [
        AttentionGroup(
            backend=backend,
            layer_names=[name],
            kv_cache_spec=kv_cache_spec,
            kv_cache_group_id=0,
            metadata_builders=[builder],
        )
        for name, backend, builder in (
            ("main", qsa.AscendQSABackend, main_builder),
            ("indexer", qsa.AscendPCPQSAIndexerBackend, indexer_builder),
        )
    ]
    kv_group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(kv_cache_spec)})
    cache_config = KVCacheConfig(1, [], [kv_group])

    for capture in (True, False):
        global_live_tokens = 4 if capture else max(local_live_tokens, 1)
        local_live = 2 if capture else local_live_tokens
        global_starts = torch.arange(5, dtype=torch.int32)
        local_starts = torch.arange(3, dtype=torch.int32)
        if not capture:
            global_slots[0, :global_live_tokens] = torch.arange(10, 10 + global_live_tokens)
            restore[:global_live_tokens] = torch.arange(2, 2 + global_live_tokens)
            restore[global_live_tokens:] = 0
        global_batch = SimpleNamespace(
            num_reqs=global_live_tokens,
            num_reqs_after_padding=4,
            num_tokens=global_live_tokens,
            num_tokens_after_padding=4,
            query_start_loc=global_starts,
            query_start_loc_np=global_starts.numpy(),
            seq_lens=(torch.arange(4) < global_live_tokens).to(torch.int32) * 8,
            positions=torch.arange(4),
            num_scheduled_tokens=torch.ones(global_live_tokens, dtype=torch.int32).numpy(),
        )
        context = AscendPCPAttentionContext(
            local_num_tokens=2,
            local_token_indices=None if capture else torch.arange(local_live),
            hidden_restore_idx=restore,
            global_batch=cast(AscendInputBatch, global_batch),
            global_block_tables=(global_table,),
            global_slot_mappings=global_slots,
        )
        metadata = build_attn_metadata(
            attn_groups=[groups],
            query_start_loc_gpu=local_starts,
            query_start_loc_cpu=local_starts,
            seq_lens=(torch.arange(2) < local_live).to(torch.int32) * 8,
            num_reqs=2,
            num_actual_reqs=max(local_live, 1),
            num_tokens=2,
            num_actual_tokens=local_live,
            max_query_len=1,
            max_seq_len=8,
            block_tables=(local_table,),
            slot_mappings=torch.full((1, 4), -1, dtype=torch.long),
            is_prefilling=torch.zeros(2, dtype=torch.bool),
            kv_cache_config=cache_config,
            pcp_context=context,
            full_graph_mode=not capture,
            for_cudagraph_capture=capture,
        )
        main, local = metadata["main"], metadata["indexer"]
        write = local.write_metadata
        assert main.num_actual_tokens == local.num_actual_tokens == 2
        assert main.qsa_request_plan is None
        assert local.pcp_context is context
        assert local.logical_positions.tolist() == [7] * local_live + [-1] * (2 - local_live)
        assert write.num_actual_tokens == 4
        assert write.query_start_loc.shape == (5,)
        assert write.logical_positions.tolist() == [7] * global_live_tokens + [-1] * (4 - global_live_tokens)
        assert main.slot_mapping.data_ptr() == global_slots.data_ptr()
        assert (write.slot_mapping[global_live_tokens:] == -1).all()
        assert (write.slot_mapping[:global_live_tokens] >= 0).tolist() == [not capture] * global_live_tokens
        if capture:
            capture_buffers = (local.logical_positions, write.slot_mapping)
        else:
            assert local.logical_positions.data_ptr() == capture_buffers[0].data_ptr()
            assert write.slot_mapping.data_ptr() == capture_buffers[1].data_ptr()

        gathered = qsa._gather_pcp_cache_rows(torch.arange(2), context, write.num_actual_tokens)
        expected = (
            list(range(4)) if capture else list(range(2, 2 + global_live_tokens)) + [0] * (4 - global_live_tokens)
        )
        assert gathered.tolist() == expected


@pytest.mark.parametrize("num_local_tokens", [0, 2])
def test_pcp_indexer_projects_padding_for_collective_but_selects_only_live_queries(num_local_tokens) -> None:
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.skip_topk = False
    raw = SimpleNamespace(num_actual_tokens=num_local_tokens, pcp_context=object())
    indexer._metadata = lambda: (raw, raw)
    indexer.project_qk = lambda hidden, positions: (hidden, hidden)
    indexer._update_and_compress = Mock()
    indexer._select = lambda query, metadata, out, **kwargs: query
    hidden = torch.arange(3).view(3, 1)
    positions = torch.arange(3)

    selected, _ = indexer(hidden, positions, attn=object())

    key_rows, write_positions = indexer._update_and_compress.call_args.args[:2]
    torch.testing.assert_close(key_rows, hidden)
    torch.testing.assert_close(write_positions, positions)
    torch.testing.assert_close(selected, hidden[:num_local_tokens])


@pytest.mark.parametrize("is_hnd", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_qsa_kv_store_keeps_page_stride_with_multiple_heads(monkeypatch, is_hnd: bool, mapped: bool) -> None:
    if is_hnd:
        backing = torch.zeros(2, 2, 2, 128, 3)
    else:
        backing = torch.zeros(2, 2, 128, 2, 3)
    key_cache, value_cache = backing[:, 0], backing[:, 1]
    slots = torch.tensor([129, -1])
    rows = torch.arange(1, 19, dtype=backing.dtype).view(3, 2, 3)
    source_row_map = torch.tensor([2, 0]) if mapped else None

    def store(cache_view, slot_mapping, store_rows, row_map=None, *, is_hnd: bool = False):
        if row_map is not None:
            store_rows = store_rows.index_select(0, row_map)
        valid = slot_mapping >= 0
        valid_slots = slot_mapping[valid]
        valid_rows = store_rows[: slot_mapping.numel()][valid]
        if is_hnd:
            cache_view[valid_slots // 128, :, valid_slots % 128] = valid_rows
        else:
            cache_view[valid_slots // 128, valid_slots % 128, :] = valid_rows

    monkeypatch.setattr(qsa, "qsa_store_cache_rows_fused", store)
    qsa.AscendQSAImpl.do_kv_cache_update(
        object(), object(), rows, rows + 100, (key_cache, value_cache), slots, source_row_map=source_row_map
    )

    expected = rows[2 if mapped else 0]
    for cache, offset in [(key_cache, 0), (value_cache, 100)]:
        if is_hnd:
            torch.testing.assert_close(cache[1, :, 1], expected + offset)
            cache[1, :, 1] = 0
        else:
            torch.testing.assert_close(cache[1, 1, :], expected + offset)
            cache[1, 1, :] = 0
    assert not backing.any()


@pytest.mark.parametrize(
    "enable_dbo,ubatch_size,pcp_size,dcp_size,expected_sharing",
    [
        pytest.param(False, 0, 1, 1, True, id="ordinary-decode"),
        pytest.param(False, 2, 1, 1, False, id="explicit-ubatching"),
        pytest.param(True, 0, 1, 1, False, id="dbo"),
        pytest.param(False, 0, 2, 1, False, id="pcp"),
        pytest.param(False, 0, 2, 2, False, id="pcp-axis-dcp"),
    ],
)
def test_target_topk_sharing_respects_parallel_modes(
    monkeypatch, enable_dbo, ubatch_size, pcp_size, dcp_size, expected_sharing
):
    # Bypass unrelated distributed config validation while retaining the real
    # upstream use_ubatching property used by the target constructor.
    parallel_config = object.__new__(ParallelConfig)
    parallel_config.enable_dbo = enable_dbo
    parallel_config.ubatch_size = ubatch_size
    parallel_config.prefill_context_parallel_size = pcp_size
    parallel_config.decode_context_parallel_size = dcp_size
    parallel_config.tensor_parallel_size = 1
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        attention_config=SimpleNamespace(hisparse_config=None),
        lora_config=object(),  # Isolate Top-K lifetime from projection fusion.
        parallel_config=parallel_config,
        cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_dtype_skip_layers=[]),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_key_heads=4, linear_num_value_heads=4)),
    )

    def init_attention(self, *, vllm_config, **kwargs):
        torch.nn.Module.__init__(self)
        assert vllm_config.parallel_config.prefill_context_parallel_size == 1
        assert vllm_config.parallel_config.decode_context_parallel_size == 1
        self.attn_output_gate = True
        self.indexer = SimpleNamespace(
            configure_pcp_cache_backends=Mock(), configure_cache_format=Mock(), compress_ratio=4
        )
        self.register_buffer("topk_indices_buffer", torch.empty(8, 4, dtype=torch.int32), persistent=False)

    def init_backbone(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.layers = torch.nn.ModuleList(
            qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=f"model.layers.{i}.self_attn") for i in range(3)
        )
        self.start_layer, self.end_layer = 0, len(self.layers)

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    # model.py replaces the upstream module global with its subclass.
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_backbone)
    first = model.AscendQwen4ExpModel(vllm_config=config)
    buffers = [attention.topk_indices_buffer for attention in first.layers]
    assert config.parallel_config.prefill_context_parallel_size == pcp_size
    assert config.parallel_config.decode_context_parallel_size == dcp_size
    for layer in first.layers:
        assert layer.qsa_kv_format is qsa.QSAKVCacheFormat.BF16
        if pcp_size > 1:
            layer.indexer.configure_pcp_cache_backends.assert_called_once_with(config)
        else:
            layer.indexer.configure_pcp_cache_backends.assert_not_called()

    if not expected_sharing:
        assert len({buffer.data_ptr() for buffer in buffers}) == len(buffers)
        first.to_empty(device="cpu")
        assert len({attention.topk_indices_buffer.data_ptr() for attention in first.layers}) == len(buffers)
        return

    assert all(buffer is buffers[0] for buffer in buffers)
    assert not hasattr(first, "topk_indices_buffer")
    second = model.AscendQwen4ExpModel(vllm_config=config)
    draft = [qsa.AscendQwen4ExpQSAAttention(vllm_config=config, prefix=f"model.layers.{i}.self_attn") for i in range(2)]
    assert all(attention.topk_indices_buffer is not buffers[0] for attention in [*second.layers, *draft])
    assert draft[0].topk_indices_buffer is not draft[1].topk_indices_buffer

    # Parent conversion must preserve Top-K aliasing and still move ordinary buffers.
    first.register_buffer("ordinary_buffer", torch.zeros(1), persistent=False)
    parent = torch.nn.ModuleList([first, second, *draft])
    parent.to(device="meta")
    assert first.ordinary_buffer.device.type == "meta"
    parent.to_empty(device="cpu")
    assert first.ordinary_buffer.device.type == "cpu"
    moved = [attention.topk_indices_buffer for attention in first.layers]
    assert all(buffer.device.type == "cpu" and buffer is moved[0] for buffer in moved)
    assert moved[0] is not buffers[0]
    assert all(
        attention.topk_indices_buffer.data_ptr() != moved[0].data_ptr() for attention in [*second.layers, *draft]
    )
    assert draft[0].topk_indices_buffer is not draft[1].topk_indices_buffer
    assert not parent.state_dict()


def test_main_qkv_projection_falls_back_when_fused_abi_is_ineligible(
    monkeypatch,
) -> None:
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.self_attn.attn"
    monkeypatch.setattr(
        layer,
        "_main_fused_norm_rope_eligible",
        Mock(return_value=False),
    )
    expected = (
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
    )
    fallback = Mock(return_value=expected)
    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAAttention,
        "_project_qkv_gate",
        fallback,
    )
    qkv = torch.empty((2, 8))
    positions = torch.arange(2)

    assert layer._project_qkv_gate(qkv, positions) is expected
    fallback.assert_called_once_with(qkv, positions)


@pytest.mark.parametrize("layout", ["contiguous", "row_stride", "column_stride"])
@pytest.mark.parametrize("bundle_available", [False, True])
def test_main_fused_norm_rope_requires_contiguous_qkv(monkeypatch, layout, bundle_available) -> None:
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: bundle_available)
    layer = SimpleNamespace(
        attn_output_gate=True,
        q_size=512,
        kv_size=256,
        num_heads=2,
        num_kv_heads=1,
        head_dim=256,
        rotary_emb=SimpleNamespace(
            mrope_section=[11, 11, 10],
            rotary_dim=64,
            is_neox_style=True,
            mrope_interleaved=True,
        ),
    )
    layer._fused_prepare_rope_eligible = qsa.AscendQwen4ExpQSAAttention._fused_prepare_rope_eligible.__get__(layer)
    width = 2 * layer.q_size + 2 * layer.kv_size
    if layout == "row_stride":
        qkv = torch.empty((4, width), dtype=torch.bfloat16)[::2]
    elif layout == "column_stride":
        qkv = torch.empty((2, 2 * width), dtype=torch.bfloat16)[:, ::2]
    else:
        qkv = torch.empty((2, width), dtype=torch.bfloat16)

    eligible = qsa.AscendQwen4ExpQSAAttention._main_fused_norm_rope_eligible(layer, qkv, torch.arange(2))
    assert eligible == (layout == "contiguous")


@pytest.mark.parametrize("layout", ["PA_BBND", "PA_BNBD"])
def test_packed_qsa_dispatch_consumes_prepared_request_metadata(monkeypatch, layout, non_dcp_config):
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    starts = torch.tensor([0, 3, 5], dtype=torch.int32)
    seq_lens = torch.tensor([6, 9], dtype=torch.int32)
    pages = torch.tensor([[1], [0]], dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=5,
        max_query_len=3,
        max_seq_len=9,
        block_table_tensor=pages,
        slot_mapping=torch.arange(5),
        is_prefilling=torch.zeros(2, dtype=torch.bool),
    )
    builder = qsa.AscendQSAMetadataBuilder(None, ["main"], non_dcp_config, torch.device("cpu"))
    main = builder.build(0, common)
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 0, 1, 1]),
        logical_positions=torch.tensor([3, 4, 5, 7, 8]),
        seq_lens=seq_lens,
    )
    layer = SimpleNamespace(
        num_heads=2,
        num_kv_heads=1,
        head_dim=128,
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
        topk_indices_buffer=torch.zeros((5, 515), dtype=torch.int32),
    )
    query = torch.zeros(5, 2, 128, dtype=torch.bfloat16)
    shape = (2, 128, 1, 128) if layout == "PA_BBND" else (2, 1, 128, 128)
    cache = torch.zeros(shape, dtype=query.dtype)
    layer.kv_cache = (cache, cache)
    schedule = torch.tensor([17], dtype=torch.int32)
    generate = Mock(return_value=schedule)
    attention = Mock(return_value=(query, None))
    monkeypatch.setattr(input_adapter, "generic_block_sparse_attention_metadata", generate)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", attention)
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([], max_num_tokens=query.shape[0])
    adapter._prepare_gbsa(layer, main, raw, full_graph=False, prepared_this_step={})
    impl = qsa.AscendQSAImpl(2, 128, 128**-0.5, 1, "auto")
    impl._dispatch_qsa(
        layer, query, layer.kv_cache, main, torch.empty_like(query), raw.token_to_req, raw.logical_positions, seq_lens
    )

    generate.assert_called_once()
    attention.assert_called_once()
    prepared = generate.call_args.kwargs
    executed = attention.call_args.kwargs
    torch.testing.assert_close(prepared["cu_seqlens_q"], starts.long())
    assert prepared["max_seqlen_q"] == 3
    assert executed["cu_seqlens_q"] is prepared["cu_seqlens_q"]
    assert executed["seqused_kv"] is prepared["seqused_kv"] is seq_lens
    assert executed["block_table"] is pages
    assert prepared["layout_kv"] == executed["layout_kv"] == layout
    assert executed["metadata"] is schedule


@pytest.mark.parametrize("live,padded", [(3, 4), (31, 32), (125, 128)])
@pytest.mark.parametrize("pcp_active", [False, True])
def test_indexer_preprojected_rows_match_live_selection_capacity(live, padded, pcp_active):
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    raw = SimpleNamespace(num_actual_tokens=live)
    if pcp_active:
        raw.pcp_context = object()
    compressed = SimpleNamespace()
    indexer._metadata = Mock(return_value=(raw, compressed))
    indexer.skip_topk = False
    indexer.project_qk = Mock(side_effect=AssertionError("Must reuse fused projection"))
    indexer._update_and_compress = Mock()
    output = torch.empty(live, 515, dtype=torch.int32)
    indexer._select = Mock(return_value=output)
    query = torch.randn(padded, 4, 128)
    key = torch.randn(padded, 1, 128)
    positions = torch.arange(padded).repeat(3, 1)

    selected, prepared = indexer.forward(
        torch.empty(padded, 2560),
        positions,
        output,
        attn=object(),
        projected_index_query=query,
        projected_index_key=key,
    )

    assert selected is output and prepared is None
    selected_query = indexer._select.call_args.args[0]
    stored_key, stored_positions = indexer._update_and_compress.call_args.args[:2]
    torch.testing.assert_close(selected_query, query[:live])
    torch.testing.assert_close(stored_key, key if pcp_active else key[:live])
    torch.testing.assert_close(stored_positions, positions if pcp_active else positions[:, :live])
    assert selected_query.data_ptr() == query.data_ptr()
    assert stored_key.data_ptr() == key.data_ptr()


@pytest.mark.parametrize("k", [3, 7])
def test_adaptive_indexer_replays_device_boundaries(cpu_token_to_req, k):
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(max_num_seqs=6, max_num_batched_tokens=32),
        speculative_config=SimpleNamespace(
            method="dflash",
            enable_adaptive_verification=True,
            num_speculative_tokens=k,
            parallel_drafting=False,
            max_num_new_slots_for_drafting=0,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    device = torch.device("cpu")
    spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    # Use the real registered cache owners so the unified layout and the
    # adaptive builder are exercised together, including the large-page path.
    config.compilation_config = SimpleNamespace(static_forward_context={})
    config.cache_config = SimpleNamespace(block_size=2048)
    cache_args = dict(vllm_config=config, cache_config=config.cache_config, head_size=128, dtype=torch.bfloat16)
    raw_cache = qsa.AscendQSARawKeyCache(**cache_args, prefix="raw", cache_rope_positions=True)
    compressed = qsa.AscendQSACompressedKeyCache(**cache_args, prefix="compressed", compress_ratio=4)
    raw_backend = raw_cache.get_attn_backend()
    compressed_backend = compressed.get_attn_backend()
    assert issubclass(raw_backend, qsa.AscendQSAIndexerBackend)
    assert issubclass(compressed_backend, qsa.AscendQSACompressedKeyBackend)
    assert raw_backend.get_builder_cls() is compressed_backend.get_builder_cls()
    assert raw_backend.get_builder_cls() is qsa.AscendAVQSAIndexerMetadataBuilder
    key = torch.empty(1, 16, 1, raw_cache.head_size, dtype=torch.bfloat16)
    raw_cache.bind_kv_cache((key,))
    assert raw_cache.kv_cache is key
    builder = raw_backend.get_builder_cls()(spec, ["indexer"], config, device)
    assert qsa.AscendAVQSACompressedKeyBackend.get_builder_cls() is type(builder)
    for cls in (type(builder), qsa.AscendQSAMetadataBuilder):
        assert cls.get_varlen_cudagraph_max_query_len(config, spec) == k + 1
    common = create_common_attn_metadata(BatchSpec([32] * 6, [2] * 6), 16, device)
    common.is_prefilling = torch.zeros(6, dtype=torch.bool)
    common.block_table_tensor = torch.arange(1, 13, dtype=torch.int32).reshape(6, 2)
    common.slot_mapping = torch.arange(16)
    common.num_actual_tokens = 16
    common.query_start_loc_cpu = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)
    common.query_start_loc = torch.tensor([0, 3, 6, 9, 12, 12, 12], dtype=torch.int32)
    raw_spec = SimpleNamespace(block_size=16, num_states=16)
    raw_builder = type(builder)(raw_spec, ["raw"], config, device)
    captured = builder.build_for_cudagraph_capture(common)
    layout = [8, 1, 2, 1] if k == 7 else [4, 3, 4, 1]
    for lengths in (layout, layout[::-1], layout):
        common.query_start_loc.copy_(torch.tensor([0, *lengths, 0, 0]).cumsum(0))
        meta = builder.build(0, common)
        assert not meta.is_uniform_decode and meta.decode_query_len == k + 1
        assert (meta.num_decodes, meta.num_decode_tokens, meta.num_prefills) == (4, 12, 0)
        assert meta.logical_positions.data_ptr() == captured.logical_positions.data_ptr()
        expected = [(i, pos) for i, length in enumerate(lengths) for pos in range(32 - length, 32)]
        raw = raw_builder.build(0, common)
        assert raw.k_work_metadata.numel() == 0
        if builder.k_work_metadata_buffer.numel():
            assert meta.k_work_metadata.data_ptr() == builder.k_work_metadata_buffer.data_ptr()
            assert meta.k_work_metadata[:, 0].unique().tolist() == [-1, 0, 1, 2, 3]
        assert raw.slot_mapping.tolist() == [(2 * i + 1) * 16 + pos % 16 for i, pos in expected] + [-1] * 4
        assert meta.token_to_req[:12].tolist() == [i for i, _ in expected]
        assert meta.logical_positions.tolist() == [pos for _, pos in expected] + [-1] * 4
        assert meta.visible_blocks.tolist() == [(pos + 1) // 4 for _, pos in expected] + [0] * 4
        assert (
            meta.slot_mapping.tolist()
            == [(2 * i + 2) * 4 + (pos // 4) % 4 if pos % 4 == 3 else -1 for i, pos in expected] + [-1] * 4
        )

    for width in (1, k + 1):
        rows = 4 * width
        common.num_actual_tokens = rows
        common.slot_mapping = torch.arange(rows)
        common.query_start_loc_cpu = torch.arange(5, dtype=torch.int32) * width
        common.query_start_loc.copy_(torch.tensor([0, width, 2 * width, 3 * width, rows, rows, rows]))
        meta = builder.build(0, common)
        assert meta.num_decode_tokens == rows
        assert meta.logical_positions.tolist() == list(range(32 - width, 32)) * 4

    common.num_actual_tokens = 12
    common.slot_mapping = torch.arange(12)
    common.query_start_loc_cpu = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)
    common.is_prefilling[3] = True
    common.query_start_loc.copy_(torch.tensor([0, 4, 7, 9, 12, 12, 12]))
    mixed = builder.build(0, common)
    assert (mixed.num_decodes, mixed.num_prefills, mixed.num_decode_tokens, mixed.num_prefill_tokens) == (3, 1, 9, 3)
    common.is_prefilling[1] = True
    with pytest.raises(ValueError, match="contiguous decode prefix"):
        builder.build(0, common)
    config.parallel_config.decode_context_parallel_size = 2
    assert builder.get_varlen_cudagraph_max_query_len(config, spec) is None

