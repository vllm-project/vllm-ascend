# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.ops import metadata as upstream_metadata_ops
from vllm.v1.kv_cache_interface import CircularBufferSpec, FullAttentionSpec, MLAAttentionSpec
from vllm.v1.worker import cp_utils
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.models.qwen4_exp import model, qsa
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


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
    layer._update_and_compress.assert_called_once_with(keys, projected_positions, metadata, metadata)
    layer._select.assert_called_once_with(query, metadata, selected)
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
    upstream_projection = Mock(return_value=("query", "key"))
    monkeypatch.setattr(
        qsa.upstream_indexer.QSAIndexer,
        "project_qk",
        upstream_projection,
    )
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.index_n_heads = 2
    layer.index_head_dim = 4
    layer.index_kv_heads = 1
    layer.index_qk_proj = Mock(return_value=(torch.empty((2, 12)), None))
    layer._fused_norm_rope_eligible = Mock(return_value=False)
    hidden_states = torch.empty((2, 8))
    positions = torch.arange(2)

    assert layer.project_qk(hidden_states, positions) == ("query", "key")
    upstream_projection.assert_called_once_with(hidden_states, positions)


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


@pytest.mark.parametrize("pcp,dcp", [(False, False), (True, False), (True, True)])
def test_fused_prepare_upstream_abi_materializes_qkv_and_gate(monkeypatch, pcp, dcp) -> None:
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
        if dcp:
            side_metadata.pcp_cache_gather = (1, torch.tensor([0, 2, 1]))
            side_metadata.pcp_context.hidden_restore_idx = torch.tensor([0, 3, 1])
            side_metadata.pcp_context.global_batch.num_tokens = 3
            main_metadata.slot_mapping = main_metadata.slot_mapping[:3]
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
    indexer.raw_key_cache = SimpleNamespace(prefix=side_prefix)
    layer.indexer = indexer
    layer.impl = Mock()

    projected_q = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    projected_k = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    projected_v = projected_k + 10
    projected_gate = projected_q + 20
    layer._project_qkv_gate = Mock(return_value=(projected_q, projected_k, projected_v, projected_gate))

    hidden_states = torch.empty((2, 8))
    positions = torch.arange(2)
    qkv = torch.empty((2, 24))
    output = torch.empty((2, 2, 4))
    gate = torch.empty_like(output)

    layer._run_qsa(
        hidden_states,
        positions,
        None,
        None,
        None,
        output,
        qkv=qkv,
        gate=gate,
    )

    layer._project_qkv_gate.assert_called_once_with(qkv, positions)
    torch.testing.assert_close(gate, projected_gate.view_as(gate))
    layer.impl.do_kv_cache_update.assert_called_once()
    update_args = layer.impl.do_kv_cache_update.call_args.args
    expected_key = projected_k.view(2, 1, 4)
    expected_value = projected_v.view(2, 1, 4)
    if dcp:
        expected_key = torch.cat((expected_key, expected_key[1:] + 100))[[0, 2, 1]]
        expected_value = torch.cat((expected_value, expected_value[1:] + 100))[[0, 2, 1]]
        assert gather.call_args.args[0].shape[0] == 1
    elif pcp:
        order = [0, 2, 3, 1]
        expected_key = torch.cat((expected_key, expected_key + 100))[order]
        expected_value = torch.cat((expected_value, expected_value + 100))[order]
    torch.testing.assert_close(update_args[1], expected_key)
    torch.testing.assert_close(update_args[2], expected_value)
    torch.testing.assert_close(update_args[4], main_metadata.slot_mapping)
    assert layer.impl.forward_qsa.call_count + layer.impl.forward.call_count == 1
    forward_call = layer.impl.forward
    forward_args = forward_call.call_args.args
    torch.testing.assert_close(forward_args[1], projected_q.view(2, 2, 4))


def test_fused_prepare_zeros_gate_without_runtime_metadata(monkeypatch) -> None:
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = SimpleNamespace(dcp_size=1)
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


@pytest.mark.parametrize("dcp", [False, True])
def test_pcp_indexer_compresses_complete_groups_across_ranks(monkeypatch, dcp) -> None:
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compress_ratio = 4
    indexer._fused_norm_rope_eligible = Mock(return_value=False)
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
    monkeypatch.setattr(qsa, "qsa_compress_groups_with_ratio", compress)
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", store)
    if dcp:
        raw.pcp_cache_gather = (1, torch.tensor([0, 3, 4, 1]))
        context.hidden_restore_idx = torch.tensor([0, 4, 5, 1, 0])
        all_gather.return_value = (torch.cat((local_keys[1:], global_keys[[1, 2]])), None)

    indexer._update_and_compress(local_keys, torch.tensor([0, 3, 0]), raw, compressed)

    if dcp:
        torch.testing.assert_close(all_gather.call_args.args[0], local_keys[1:])
    else:
        all_gather.assert_called_once_with(local_keys, group, async_op=False)
    compression_args = compress.call_args.args
    torch.testing.assert_close(compression_args[0], global_keys)
    torch.testing.assert_close(compression_args[6], raw_write.logical_positions)
    torch.testing.assert_close(compression_args[7], compressed_write.slot_mapping)
    torch.testing.assert_close(store.call_args_list[1].args[1], raw_write.slot_mapping)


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


@pytest.fixture
def cpu_compressed_slot_kernel(monkeypatch):
    from vllm.v1.attention.backends.mla import compressor_utils

    from tests.ut.models.qwen4_exp.test_gbsa_preparation import _Kernel, _Language, load_triton_functions

    # Execute the shared compressed slot kernel with CPU tensors, including its page-table lookup.
    language = _Language()
    namespace = {"tl": language}
    load_triton_functions(Path(compressor_utils.__file__), {"kernel"}, namespace)
    kernel = _Kernel(namespace["kernel"], language)

    def launch(out, slots, starts, lengths, table, block_size, compress_ratio, dcp_world_size, cp_interleave):
        kernel[(table.shape[0],)](
            out,
            slots,
            starts,
            lengths,
            table,
            table.stride(0),
            block_size,
            dcp_world_size,
            cp_interleave,
            COMPRESS_RATIO=compress_ratio,
            PAD_ID=-1,
            TRITON_BLOCK_SIZE=128,
            num_warps=1,
        )

    monkeypatch.setattr(compressor_utils, "_COMPRESSED_SLOT_MAPPING_KERNEL", launch)


@pytest.mark.parametrize("world,interleave,page", [(2, 4, 128), (4, 16, 128), (2, 128, 768)])
def test_dcp_compressed_builder_uses_local_slots_and_global_positions(
    monkeypatch, cpu_compressed_slot_kernel, world, interleave, page
) -> None:
    from vllm_ascend.attention.context_parallel import common_cp

    # One decode closes a group. The prefill spans two physical pages per rank.
    length = world * page * 2
    tokens = torch.arange(length)
    positions = torch.cat((torch.tensor([3]), tokens, torch.tensor([-1, -1])))
    table = torch.tensor([[6, 4], [3, 1], [5, 2], [0, 0]], dtype=torch.int32)
    # The last two rows have stale slots: one has a negative logical position, the other is graph padding.
    starts = torch.tensor([0, 1, length + 1, length + 2, length + 6], dtype=torch.int32)
    seq_lens = torch.tensor([4, length, 0, 0], dtype=torch.int32)
    group = SimpleNamespace(world_size=world, rank_in_group=0)
    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: group)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=len(positions)),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=world, cp_kv_cache_interleave_size=interleave),
    )

    for rank in range(world):
        group.rank_in_group = rank
        builder = qsa.AscendDCPQSAIndexerMetadataBuilder(
            MLAAttentionSpec(block_size=page, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4),
            ["compressed"],
            config,
            torch.device("cpu"),
        )
        assert builder.compress_ratio == 4
        owned = tokens[tokens // interleave % world == rank]
        slots = torch.full_like(positions, -1)
        if rank == 0:
            slots[0] = 3
        slots[1 + owned] = torch.arange(len(owned))
        slots[1 + owned[3]] = -1  # Cached group end on bounded replay.
        slots[-2:] = 1
        common = AscendCommonAttentionMetadata(
            query_start_loc=starts,
            query_start_loc_cpu=starts[:4],
            seq_lens=seq_lens,
            num_reqs=4,
            num_actual_tokens=len(positions),
            max_query_len=length,
            max_seq_len=length,
            block_table_tensor=table,
            slot_mapping=slots,
        )
        common._token_to_req_indices_cache = torch.tensor([0] + [1] * length + [2, 0], dtype=torch.int32)
        metadata = builder.build(0, common)
        expected = torch.full_like(slots, -1)
        group_ends = 1 + owned[7::4]
        local_groups = torch.arange(1, len(owned) // 4)
        page_states = page // 4
        if rank == 0:
            expected[0] = table[0, 0] * page_states
        expected[group_ends] = table[1, local_groups // page_states].long() * page_states + local_groups % page_states
        torch.testing.assert_close(metadata.slot_mapping, expected)
        torch.testing.assert_close(metadata.visible_blocks, ((positions + 1) // 4).int())
        assert (metadata.compress_ratio, metadata.dcp_size, metadata.dcp_rank) == (4, world, rank)
        assert metadata.dcp_interleave == interleave
        assert metadata.k_work_metadata.numel() == 0
        assert (metadata.num_decodes, metadata.num_prefills, metadata.decode_query_len) == (1, 3, 1)
        torch.testing.assert_close(metadata.logical_positions, positions)
        assert metadata.slot_mapping.data_ptr() == builder.slot_mapping_buffer.data_ptr()
        assert metadata.logical_positions.data_ptr() == builder.logical_positions_buffer.data_ptr()
        assert metadata.visible_blocks.data_ptr() == builder.visible_blocks_buffer.data_ptr()


@pytest.mark.parametrize("dcp_size,expected_slots", [(1, [-1, -1, -1, 13]), (2, [12, 13, 14, 15])])
def test_unsharded_compressed_and_dcp_raw_keep_qsa_slots(monkeypatch, dcp_size, expected_slots) -> None:
    from vllm_ascend.attention.context_parallel import common_cp

    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: SimpleNamespace(world_size=dcp_size, rank_in_group=0))
    monkeypatch.setattr(qsa, "get_compressed_slot_mapping", Mock(side_effect=AssertionError("DCP compressed lookup")))
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=4),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp_size, cp_kv_cache_interleave_size=4),
    )
    if dcp_size == 1:
        builder_cls = qsa.QSAIndexerBackend.get_builder_cls()
        spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    else:
        cache = object.__new__(qsa.AscendDCPQSARawKeyCache)
        builder_cls = cache.get_attn_backend().get_builder_cls()
        assert cache.supports_dcp and cache.get_attn_backend().supports_pcp()
        spec = CircularBufferSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    starts = torch.tensor([0, 4], dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=torch.tensor([8]),
        num_reqs=1,
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=8,
        block_table_tensor=torch.tensor([[3]]),
        slot_mapping=torch.arange(4),
    )
    common._token_to_req_indices_cache = torch.zeros(4, dtype=torch.int32)
    metadata = builder_cls(spec, ["key"], config, torch.device("cpu")).build(0, common)

    torch.testing.assert_close(metadata.slot_mapping, torch.tensor(expected_slots))


@pytest.mark.parametrize("tp_size", [1, 4])
def test_dcp_qsa_keeps_tp_heads_local_and_merges_pcp_partials(monkeypatch, tp_size) -> None:
    from vllm.distributed import parallel_state

    from vllm_ascend.attention.context_parallel import common_cp

    group = SimpleNamespace(world_size=2, rank_in_group=1, device_group=object())
    group.all_gather = Mock(side_effect=lambda tensor, dim: torch.cat((tensor, tensor), dim=dim))
    monkeypatch.setattr(parallel_state, "get_dcp_world_size_and_rank", lambda *_: (2, 1))
    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: group)
    monkeypatch.setattr(common_cp, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size, unique_name="tp"))
    monkeypatch.setattr(common_cp, "get_pcp_group", lambda: SimpleNamespace(world_size=2, unique_name="pcp"))
    impl = qsa.AscendQSAImpl(2, 128, 128**-0.5, 1, "auto")
    impl.dcp_interleave = 4
    monkeypatch.setattr(cp_utils, "get_layers_from_vllm_config", lambda *_: {"qsa": SimpleNamespace(impl=impl)})
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2, decode_context_parallel_size=2, cp_kv_cache_interleave_size=4
        ),
        speculative_config=object(),
    )
    cp_utils.check_attention_cp_compatibility(config)
    query = torch.ones((1, 2, 128), dtype=torch.bfloat16)
    layer = SimpleNamespace(
        topk_indices_buffer=torch.full((1, 7), -1, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=4, compress_ratio=4),
    )
    partial = torch.zeros_like(query)
    lse = torch.full((1, 2, 1), -torch.inf)
    attention = Mock(return_value=(partial, lse))
    monkeypatch.setattr(qsa, "qsa_gbsa_local_attention", attention)
    merge = Mock(return_value=query * 3)
    monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_fused", merge)
    output = torch.empty_like(query)
    # An owner with no selected KV still contributes to the PCP LSE merge.
    impl._dispatch_qsa(
        layer,
        query,
        (torch.zeros(1, 128, 1, 128), torch.zeros(1, 128, 1, 128)),
        SimpleNamespace(num_actual_tokens=1, block_table=torch.tensor([[0]])),
        output,
        torch.tensor([0]),
        torch.tensor([2]),
        torch.tensor([3]),
    )
    group.all_gather.assert_not_called()
    assert attention.call_args.args[0].shape == query.shape
    assert attention.call_args.kwargs["dcp_size"] == 2
    merge.assert_called_once_with(partial, lse, 1, 1, "tp", "pcp", defer_combine=False)
    torch.testing.assert_close(output, query * 3)


def test_pcp_indexer_global_write_invalidates_the_local_layout(monkeypatch) -> None:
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
    builder.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
    builder.write_builder = Mock()

    builder.build(0, common)

    global_common = builder.write_builder.build.call_args.args[1]
    assert global_common.num_actual_tokens == 5
    assert global_common._token_to_req_indices_cache is None
    assert global_common._num_computed_tokens_cache is None
    assert common._token_to_req_indices_cache is local_mapping


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("empty_receiver", [False, True])
def test_pcp_dcp_prefill_reuses_global_compressor_writes(
    monkeypatch, cpu_token_to_req, cpu_compressed_slot_kernel, rank, empty_receiver
):
    import numpy as np

    from vllm_ascend.attention.context_parallel import common_cp

    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=rank))
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=10),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=4),
    )
    table = torch.tensor([[2, 3], [4, 5]], dtype=torch.int32)
    global_starts = torch.tensor([0, 1, 10], dtype=torch.int32)
    global_positions = torch.tensor([7, *range(8, 17)])
    global_slots = torch.where(global_positions // 4 % 2 == rank, 0, -1).unsqueeze(0)
    local_requests = () if empty_receiver else (0, 1, 1)
    local_starts = torch.tensor([0, 0] if empty_receiver else [0, 1, 4, 6], dtype=torch.int32)
    positions = torch.tensor([] if empty_receiver else [7, 8, 9, 10, 15, 16], dtype=torch.long)
    context = AscendPCPAttentionContext(
        global_batch=cast(
            AscendInputBatch,
            SimpleNamespace(
                num_reqs=2,
                num_tokens=10,
                query_start_loc=global_starts,
                query_start_loc_np=global_starts.numpy(),
                seq_lens=torch.tensor([8, 17]),
                seq_lens_np=np.array([8, 17]),
                positions=global_positions,
                num_scheduled_tokens=np.array([1, 9]),
                is_prefilling_np=np.array([False, True]),
            ),
        ),
        global_block_tables=(table,),
        global_slot_mappings=global_slots,
        global_block_table_num_blocks=torch.tensor([[1, 1]]),
        local_to_global_req_indices=local_requests,
        hidden_restore_idx=torch.arange(10),
        local_token_indices=torch.arange(len(positions)),
    )
    common = AscendCommonAttentionMetadata(
        query_start_loc=local_starts,
        query_start_loc_cpu=local_starts,
        seq_lens=torch.tensor([0] if empty_receiver else [8, 11, 17]),
        num_reqs=len(local_starts) - 1,
        num_actual_tokens=len(positions),
        max_query_len=3,
        max_seq_len=17,
        block_table_tensor=table[:1] if empty_receiver else table[list(local_requests)],
        slot_mapping=torch.where(positions // 4 % 2 == rank, 0, -1),
        pcp_context=context,
        pcp_cache_group_idx=0,
    )
    spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    builder = qsa.AscendDCPQSAIndexerMetadataBuilder(spec, ["compressed"], config, torch.device("cpu"))
    metadata = builder.build(0, common)
    write = metadata.write_metadata
    torch.testing.assert_close(write.logical_positions, global_positions)
    torch.testing.assert_close(write.block_table, table)
    expected = torch.full((10,), -1, dtype=torch.long)
    for row, position in enumerate(global_positions.tolist()):
        if position % 4 == 3 and position // 4 % 2 == rank:
            request = int(row > 0)
            local_group = position // 8
            expected[row] = table[request, local_group // 4] * 4 + local_group % 4
    torch.testing.assert_close(write.slot_mapping, expected)
    assert metadata.qsa_dcp_prefill[0].tolist() == [2, 4]
    assert metadata.qsa_dcp_prefill[1].shape[0] == (0 if empty_receiver else 2)
    if not empty_receiver:
        torch.testing.assert_close(metadata.block_table[1], metadata.block_table[2])
    torch.testing.assert_close(metadata.logical_positions, positions)
    main_spec = FullAttentionSpec(block_size=128, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    main = qsa.AscendQSAMetadataBuilder(main_spec, ["main"], config, torch.device("cpu")).build(0, common)
    assert main.qsa_dcp_prefill[0].tolist() == [2, 4]
    assert main.slot_mapping.data_ptr() == global_slots.data_ptr()
    assert main.qsa_request_plan is None


@pytest.mark.parametrize("rows", [0, 2])
def test_pcp_dcp_prefill_supplies_cache_before_empty_query_return(monkeypatch, rows):
    from vllm_ascend.attention.context_parallel import kv_chunk_utils

    workspace = torch.empty(4096, dtype=torch.uint8)
    monkeypatch.setattr(kv_chunk_utils, "kv_chunk_workspace", lambda: workspace)
    cache = torch.arange(128).view(1, 128, 1, 1).float()
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        block_table=torch.tensor([[0]]),
        qsa_dcp_prefill=(torch.tensor([0]), torch.arange(128).view(1, 128)),
    )
    group = SimpleNamespace(world_size=2)
    gather = Mock(side_effect=lambda tensor, group, output, async_op: (output.copy_(torch.cat((tensor, tensor))), None))
    monkeypatch.setattr(kv_chunk_utils, "all_gather_async", gather)
    indexer = object.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=cache)
    indexer.dcp_group, indexer.token_topk, indexer.compress_ratio = group, 4, 4
    select = Mock(return_value=torch.empty(rows, 7, dtype=torch.int32))
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens_lightning_v2", select)
    query = torch.ones(rows, 1, 1)
    indexer._select(query, metadata, None)
    assert select.call_args.kwargs["dcp_group"] is None
    assert gather.call_count == 1

    impl = object.__new__(qsa.AscendQSAImpl)
    impl.dcp_size, impl.dcp_group = 2, group
    impl._merge_dcp_attention_output = Mock(side_effect=AssertionError("prefill must not merge partial attention"))
    attention = Mock(side_effect=lambda *args, **kwargs: args[8])
    monkeypatch.setattr(qsa, "qsa_gbsa_attention", attention)
    layer = SimpleNamespace(topk_indices_buffer=select.return_value, indexer=indexer)
    impl._dispatch_qsa(
        layer,
        query,
        (cache, cache),
        metadata,
        torch.empty_like(query),
        torch.zeros(rows),
        torch.zeros(rows),
        torch.tensor([128]),
    )
    assert gather.call_count == 2
    assert attention.call_count == int(rows > 0)


@pytest.fixture
def cpu_token_to_req(monkeypatch):
    def token_to_req(query_starts, out, num_mapped, num_tokens):
        tokens = torch.arange(num_tokens, dtype=query_starts.dtype)
        requests = torch.searchsorted(query_starts[1:], tokens, right=True)
        out[:num_tokens].copy_(torch.where(tokens < num_mapped, requests, 0))
        return out[:num_tokens]

    monkeypatch.setattr(upstream_metadata_ops, "compute_token_to_req_indices", token_to_req)


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("decode_tokens", [1, 4])
def test_pcp_dcp_cache_gather_skips_decode_and_restores_compressor_order(
    monkeypatch, cpu_token_to_req, world, decode_tokens
):
    import numpy as np

    from vllm_ascend.attention.context_parallel import common_cp

    # A short replicated prefill and a ragged, dual-chunk prefill follow decode.
    # The short prefill must not be excluded merely because its query length is 1.
    chunk = 4
    prefix = decode_tokens + 1
    prefill_tokens = 2 * world * chunk - 1
    total = prefix + prefill_tokens
    local_rows = prefix + 2 * chunk
    starts = torch.tensor([0, decode_tokens, prefix, total], dtype=torch.int32)
    positions = torch.cat(
        (torch.arange(20, 20 + decode_tokens), torch.tensor([7]), torch.arange(17, 17 + prefill_tokens))
    )
    table = torch.tensor([[3], [7], [11]], dtype=torch.int32)
    layouts = []
    for rank in range(world):
        chunks = [
            torch.arange(c * chunk, min((c + 1) * chunk, prefill_tokens)) + prefix for c in (rank, 2 * world - 1 - rank)
        ]
        layout = torch.cat((torch.arange(prefix), *chunks))
        layouts.append(torch.nn.functional.pad(layout, (0, local_rows - layout.numel()), value=-1))
    gathered_layout = torch.cat(layouts)
    restore = torch.tensor([(gathered_layout == row).nonzero()[0, 0] for row in range(total)])
    write_mask = gathered_layout >= 0
    for rank in range(1, world):
        write_mask[rank * local_rows : rank * local_rows + prefix] = False
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=total + local_rows),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3, parallel_drafting=False, max_num_new_slots_for_drafting=0
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=world,
            prefill_context_parallel_size=world,
            cp_kv_cache_interleave_size=4,
            pcp_shard_decode_requests=False,
        ),
    )
    spec = CircularBufferSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    for rank, layout in enumerate(layouts):
        live = layout[layout >= 0]
        local_starts = torch.tensor([0, decode_tokens, prefix, prefix + chunk, len(live)], dtype=torch.int32)
        context = AscendPCPAttentionContext(
            global_batch=cast(
                AscendInputBatch,
                SimpleNamespace(
                    num_reqs=3,
                    num_tokens=total,
                    query_start_loc=starts,
                    query_start_loc_np=starts.numpy(),
                    seq_lens=torch.tensor([20 + decode_tokens, 8, 17 + prefill_tokens]),
                    positions=positions,
                    num_scheduled_tokens=np.array([decode_tokens, 1, prefill_tokens]),
                    is_prefilling_np=np.array([False, True, True]),
                ),
            ),
            global_block_tables=(table,),
            global_slot_mappings=torch.arange(total).unsqueeze(0),
            hidden_restore_idx=restore,
            padded_gather_idx=gathered_layout.clamp_min(0),
            gathered_kv_write_mask=write_mask,
            local_num_tokens=local_rows,
            local_token_indices=live,
        )
        common = AscendCommonAttentionMetadata(
            query_start_loc=local_starts,
            query_start_loc_cpu=local_starts,
            seq_lens=torch.tensor(
                [20 + decode_tokens, 8, 17 + (rank + 1) * chunk, 17 + min((2 * world - rank) * chunk, prefill_tokens)]
            ),
            num_reqs=4,
            num_actual_tokens=len(live),
            max_query_len=chunk,
            max_seq_len=17 + prefill_tokens,
            block_table_tensor=table[[0, 1, 2, 2]],
            slot_mapping=torch.zeros(len(live), dtype=torch.long),
            is_prefilling=torch.tensor([False, True, True, True]),
            pcp_context=context,
            pcp_cache_group_idx=0,
        )
        group = SimpleNamespace(world_size=world, rank_in_group=rank)
        monkeypatch.setattr(common_cp, "get_dcp_group", Mock(return_value=group))
        monkeypatch.setattr(qsa, "get_pcp_group", Mock(return_value=group))
        metadata = qsa.AscendDCPQSAIndexerMetadataBuilder(spec, ["raw"], config, torch.device("cpu")).build(0, common)
        for shape in [(1, 4), (2, 2, 4), (3,)]:
            values = torch.arange(total * int(np.prod(shape))).view(total, *shape)
            rank_rows = [
                values[x.clamp_min(0)].masked_fill((x < 0).view(-1, *([1] * len(shape))), -999) for x in layouts
            ]

            def gather(rows, dim=0, rank_rows=rank_rows, rank=rank):
                torch.testing.assert_close(rows, rank_rows[rank][decode_tokens:])
                return torch.cat([x[decode_tokens:] for x in rank_rows], dim=dim)

            group.all_gather = Mock(side_effect=gather)
            monkeypatch.setattr(
                qsa, "all_gather_async", lambda rows, *_args, group=group, **_kwargs: (group.all_gather(rows), None)
            )
            actual = qsa._gather_pcp_cache_rows(
                rank_rows[rank], context, total, getattr(metadata, "pcp_cache_gather", None)
            )
            torch.testing.assert_close(actual, values)
            group.all_gather.assert_called_once()
        torch.testing.assert_close(context.hidden_restore_idx, restore)


@pytest.mark.parametrize("full_graph, expected_rows", [(True, 56), (False, 52)])
def test_qsa_padded_decode_maps_only_live_rows(cpu_token_to_req, full_graph, expected_rows):
    spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    config = SimpleNamespace(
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
    metadata = build_attn_metadata(
        attn_groups=[groups],
        num_reqs=14,
        num_actual_reqs=13,
        num_tokens=56,
        num_actual_tokens=52,
        query_start_loc_gpu=starts,
        query_start_loc_cpu=starts,
        max_query_len=4,
        seq_lens=torch.full((14,), 100, dtype=torch.int32),
        max_seq_len=100,
        is_prefilling=torch.zeros(14, dtype=torch.bool),
        block_tables=(torch.zeros((14, 7), dtype=torch.int32),),
        slot_mappings=(torch.arange(56),),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)]),
        full_graph_mode=full_graph,
        skip_ring_state_update=False,
    )
    assert metadata["indexer"].num_actual_tokens == metadata["main"].num_actual_tokens == expected_rows
    assert metadata["indexer"].logical_positions.tolist() == [96, 97, 98, 99] * 13 + [-1] * (expected_rows - 52)
    assert metadata["other"].num_actual_tokens == 52


def test_dcp_qsa_full_graph_refreshes_captured_indexer_inputs(
    cpu_token_to_req, cpu_compressed_slot_kernel, monkeypatch
) -> None:
    from vllm.config.compilation import CUDAGraphMode

    from tests.ut.models.qwen4_exp.test_input_adapter import AscendQwen4ExpQSAAttention, _load_adapter, _Model
    from vllm_ascend.attention.context_parallel import common_cp
    from vllm_ascend.models.qwen4_exp.model_state import AscendMambaHybridModelState, AscendQwen4ExpModelState

    monkeypatch.setattr(
        qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder,
        "build",
        lambda _, prefix_len, common, fast_build=False: SimpleNamespace(num_actual_tokens=common.num_actual_tokens),
    )
    monkeypatch.setattr(common_cp, "get_dcp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0))
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=2, cp_kv_cache_interleave_size=4),
    )
    layer = AscendQwen4ExpQSAAttention()
    adapter_cls, _ = _load_adapter(monkeypatch)
    state = object.__new__(AscendQwen4ExpModelState)
    state.qsa_prepared_input_adapter = adapter_cls(_Model(layer))
    parent_prepare = Mock()
    monkeypatch.setattr(AscendMambaHybridModelState, "prepare_attn", parent_prepare)
    main = object.__new__(qsa.AscendQSAMetadataBuilder)
    main.vllm_config = config
    groups = [
        AttentionGroup(
            backend=qsa.AscendQSABackend,
            layer_names=[layer.layer_name],
            kv_cache_spec=FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16),
            kv_cache_group_id=0,
            metadata_builders=[main],
        )
    ]
    for name, cache_cls, spec in (
        (
            "raw",
            qsa.AscendDCPQSARawKeyCache,
            CircularBufferSpec(block_size=4, num_kv_heads=1, head_size=128, dtype=torch.bfloat16),
        ),
        (
            "compressed",
            qsa.AscendDCPQSACompressedKeyCache,
            MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4),
        ),
    ):
        backend = object.__new__(cache_cls).get_attn_backend()
        builder = backend.get_builder_cls()(spec, [name], config, torch.device("cpu"))
        groups.append(AttentionGroup(backend, [name], spec, kv_cache_group_id=0, metadata_builders=[builder]))
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=None)])
    starts = torch.arange(5, dtype=torch.int32)
    table = torch.empty((4, 1), dtype=torch.int32)
    slots = torch.empty((1, 4), dtype=torch.long)
    captured = None
    for step, live in enumerate((4, 3, 4)):
        length = 4 + 8 * step  # The closing token of each group belongs to rank 0.
        table[:, 0] = torch.arange(1, 5) + step * 4
        table[live:] = 0
        slots.fill_(0)
        slots[:, live:] = -1
        parent_prepare.return_value = build_attn_metadata(
            attn_groups=[groups],
            num_reqs=4,
            num_actual_reqs=live,
            num_tokens=4,
            num_actual_tokens=live,
            query_start_loc_gpu=starts,
            query_start_loc_cpu=starts,
            seq_lens=(torch.arange(4) < live).int() * length,
            max_query_len=1,
            max_seq_len=32,
            block_tables=(table,),
            slot_mappings=slots,
            kv_cache_config=cache_config,
            for_cudagraph_capture=step == 0,
            full_graph_mode=step > 0,
            pcp_context=AscendPCPAttentionContext(
                global_batch=cast(AscendInputBatch, SimpleNamespace(is_prefilling_np=torch.zeros(4).bool().numpy())),
                global_block_tables=(table,),
                global_slot_mappings=slots,
                hidden_restore_idx=torch.arange(4),
                local_token_indices=torch.arange(live),
                local_num_tokens=4,
            ),
        )
        mode = CUDAGraphMode.NONE if step == 0 else CUDAGraphMode.FULL
        metadata = state.prepare_attn(None, mode, (table,), slots, [groups], cache_config, for_capture=step == 0)
        compressed = metadata["compressed"]
        current = (*compressed.qsa_dcp_indexer_inputs, compressed.qsa_lightning_v2_metadata)
        if captured is None:
            captured = current
        assert [t.data_ptr() for t in current] == [t.data_ptr() for t in captured]
        lengths, row_table, schedule = captured
        assert lengths.tolist() == [step + 1] * live + [0] * (4 - live)
        torch.testing.assert_close(row_table[:live], table[:live])
        assert schedule.tolist() == [4, live * (step + 1), 4]
        assert metadata[layer.layer_name].num_actual_tokens == metadata["raw"].num_actual_tokens == 4
        for side in (metadata["raw"], compressed):
            assert getattr(side, "pcp_context", None) is None
            assert getattr(side, "qsa_dcp_prefill", None) is None
            assert side.logical_positions.tolist() == [length - 1] * live + [-1] * (4 - live)
            assert (side.slot_mapping[:live] >= 0).all() and (side.slot_mapping[live:] == -1).all()


@pytest.mark.parametrize("local_live_tokens", [0, 1, 2])
def test_pcp_qsa_full_graph_keeps_capture_and_replay_extents(monkeypatch, cpu_token_to_req, local_live_tokens) -> None:
    local_table = torch.tensor([[3], [0]], dtype=torch.int32)
    global_table = torch.tensor([[3], [4], [0], [0]], dtype=torch.int32)
    global_slots = torch.full((1, 4), -1, dtype=torch.long)
    restore = torch.arange(4)
    main_builder = object.__new__(qsa.AscendQSAMetadataBuilder)
    main_builder.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=1))
    kv_cache_spec = MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4
    )
    indexer_builder = qsa.AscendPCPQSAIndexerMetadataBuilder(
        kv_cache_spec,
        ["indexer"],
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4),
            speculative_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        torch.device("cpu"),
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
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=None)])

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
            skip_ring_state_update=False,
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
    indexer._select = lambda query, metadata, out: query
    hidden = torch.arange(3).view(3, 1)
    positions = torch.arange(3)

    selected, _ = indexer(hidden, positions, attn=object())

    key_rows, write_positions = indexer._update_and_compress.call_args.args[:2]
    torch.testing.assert_close(key_rows, hidden)
    torch.testing.assert_close(write_positions, positions)
    torch.testing.assert_close(selected, hidden[:num_local_tokens])


def test_qsa_kv_store_keeps_page_stride_with_multiple_heads(monkeypatch) -> None:
    backing = torch.zeros(2, 2, 4, 2, 3)
    cache = backing[:, 0]
    slots = torch.tensor([5])
    rows = torch.arange(1, 7, dtype=cache.dtype).view(1, 2, 3)

    def store(cache_view, slot_mapping, flat_rows):
        cache_view[slot_mapping // 4, slot_mapping % 4, 0] = flat_rows

    monkeypatch.setattr(qsa, "qsa_store_cache_rows", store)
    qsa._store_qsa_cache_rows(cache, slots, rows)

    torch.testing.assert_close(cache[1, 1], rows[0])
    assert not backing[:, 1].any()


@pytest.mark.parametrize(
    "enable_dbo,ubatch_size,pcp_size,dcp_size,expected_sharing",
    [
        pytest.param(False, 0, 1, 1, True, id="ordinary-decode"),
        pytest.param(False, 0, 2, 2, False, id="pcp-dcp"),
        pytest.param(False, 2, 1, 1, False, id="explicit-ubatching"),
        pytest.param(True, 0, 1, 1, False, id="dbo"),
        pytest.param(False, 0, 2, 1, False, id="pcp"),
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
    parallel_config.tensor_parallel_size = dcp_size
    parallel_config.cp_kv_cache_interleave_size = 4
    config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(linear_num_key_heads=4, linear_num_value_heads=4)),
    )

    def init_attention(self, *, vllm_config, **kwargs):
        torch.nn.Module.__init__(self)
        assert vllm_config.parallel_config.prefill_context_parallel_size == 1
        self.indexer = SimpleNamespace(
            configure_pcp_cache_backends=Mock(),
            _configure_cache_backends=Mock(),
            compress_ratio=4,
            compressed_key_cache=SimpleNamespace(dtype=torch.bfloat16),
        )
        self.total_num_kv_heads = 1
        self.kv_cache_torch_dtype = torch.bfloat16
        self.impl = SimpleNamespace(dcp_group=object())
        self.register_buffer("topk_indices_buffer", torch.empty(8, 4, dtype=torch.int32), persistent=False)

    def init_backbone(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.layers = torch.nn.ModuleList(qsa.AscendQwen4ExpQSAAttention(vllm_config=config) for _ in range(3))
        self.start_layer, self.end_layer = 0, len(self.layers)

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", init_attention)
    # model.py replaces the upstream module global with its subclass.
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_backbone)
    first = model.AscendQwen4ExpModel(vllm_config=config)
    buffers = [attention.topk_indices_buffer for attention in first.layers]
    assert config.parallel_config.prefill_context_parallel_size == pcp_size
    for layer in first.layers:
        if pcp_size > 1 and dcp_size == 1:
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
    draft = [qsa.AscendQwen4ExpQSAAttention(vllm_config=config) for _ in range(2)]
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
def test_main_fused_norm_rope_requires_contiguous_qkv(layout) -> None:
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
    width = 2 * layer.q_size + 2 * layer.kv_size
    if layout == "row_stride":
        qkv = torch.empty((4, width), dtype=torch.bfloat16)[::2]
    elif layout == "column_stride":
        qkv = torch.empty((2, 2 * width), dtype=torch.bfloat16)[:, ::2]
    else:
        qkv = torch.empty((2, width), dtype=torch.bfloat16)

    eligible = qsa.AscendQwen4ExpQSAAttention._main_fused_norm_rope_eligible(layer, qkv, torch.arange(2))
    assert eligible == (layout == "contiguous")
