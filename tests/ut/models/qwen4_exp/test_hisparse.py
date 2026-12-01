# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation


@pytest.fixture
def ops():
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/hisparse.py"
    module = ast.parse(source.read_text())
    module.body = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) or (isinstance(node, ast.ImportFrom) and node.module == "__future__")
    ]
    scope = {"torch": torch, "GBSA_COMPRESS_RATIO": 4, "GBSA_PAGE_SIZE": 128, "GBSA_RESIDUAL_TOKENS": 3}
    exec(compile(module, str(source), "exec"), scope)
    return scope


def test_expand_indices_keeps_all_groups_and_li_tail(ops):
    compact = torch.cat((torch.arange(512, dtype=torch.int32), torch.tensor([2048, 2049, 2050], dtype=torch.int32)))
    expanded = ops["_expand_decode_indices"](compact[None, :])

    torch.testing.assert_close(expanded, torch.arange(2051, dtype=torch.int32)[None, :])


def test_bind_uses_layer_views_and_skips_connector_only_allocations(ops):
    class Layer:
        def __init__(self, shape):
            self.kv_cache = torch.empty(shape)
            self.bind_kv_cache = Mock()

    class IndexerCache(Layer):
        pass

    class RecurrentCache(Layer):
        pass

    ops["MambaBase"] = RecurrentCache
    ops["qsa_indexer"] = SimpleNamespace(QSARawKeyCache=IndexerCache, QSACompressedKeyCache=IndexerCache)
    indexer, recurrent = IndexerCache((2, 1, 32, 8)), RecurrentCache((2, 1, 1, 16))
    unbound = IndexerCache((2, 1, 32, 8))
    unbound.kv_cache = None
    context = {"indexer": indexer, "recurrent": recurrent, "unbound": unbound}
    ops["bind_qsa_hisparse_kv_caches"](context, [*context, "attention.hisparse_resident"])

    indexer.bind_kv_cache.assert_called_once_with(indexer.kv_cache)
    recurrent.bind_kv_cache.assert_called_once_with(recurrent.kv_cache)
    unbound.bind_kv_cache.assert_not_called()


def test_decode_reads_gapped_cache_and_preserves_implicit_tail(ops):
    storage = torch.arange(2 * 5 * 16, dtype=torch.bfloat16).view(2, 5, 16)
    packed = storage[:, :4]
    physical = torch.tensor([[5, 7, 6, 3, 9, -1, -1, -1, 8, -1, -1]], dtype=torch.int32)
    query = torch.empty(1, 2, 8, dtype=packed.dtype)

    def check_gbsa(query, key, value, compact, table, requests, positions, lengths, output):
        indices, counts, visible, *_ = load_cpu_preparation()(compact, positions, lengths, requests, table, 1)
        assert counts.item() == 1 and indices[0, 0, 0] == 0 and visible.item() == 5
        actual = torch.cat((key, value), dim=-1)[0, :5, 0]
        torch.testing.assert_close(actual, packed[[1, 1, 1, 0, 1], [0, 2, 1, 3, 3]])

    ops["qsa_gbsa_attention"] = check_gbsa
    ops["_attend_resolved_rows"](query, packed, physical, 1, torch.empty_like(query))


@pytest.mark.parametrize("num_written", [0, 3])
def test_mixed_batch_swaps_decode_and_stages_long_prefill(ops, num_written):
    start = 24 * 1024
    query = torch.zeros(3, 1, 8)
    resident = torch.zeros(1, 128, 16)
    table = torch.arange(start // 128 + 1, dtype=torch.int32)[None, :]
    prefill_requests = torch.zeros(2, dtype=torch.int32)
    host = torch.empty(128, 32)[:, ::2]
    cache = Mock(runtime=SimpleNamespace(host_cache=host, row_width=16))
    slots = torch.arange(3)
    cache.write_target.return_value = resident, slots[:num_written], num_written
    cache.swap_in.return_value = torch.arange(7, dtype=torch.int32)[None, :]
    group = Mock(logical_topk_indices=torch.empty(1, 7, dtype=torch.int32))
    group.stage_prefill_rows.return_value = resident.expand(table.numel(), -1, -1), table, prefill_requests
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, head_dim=8, indexer=SimpleNamespace(token_topk=4)
    )
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        num_decode_tokens=1,
        num_decodes=1,
        num_reqs=2,
        slot_mapping=slots,
        block_size=128,
        req_id_per_token=torch.tensor([0, 1, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
    )
    side = SimpleNamespace(
        logical_positions=torch.tensor([6, start, start + 1]),
        seq_lens=torch.tensor([7, start + 2]),
    )
    selection = torch.tensor([[0, 4, 5, 6], [3, start, -1, -1], [5, start, start + 1, -1]], dtype=torch.int32)
    ops["_store_qsa_cache_rows"] = Mock()
    ops["_attend_resolved_rows"] = Mock()
    ops["qsa_gbsa_attention"] = Mock()
    ops["run_qsa_hisparse"](layer, metadata, side, selection, query, query, query, torch.empty_like(query))

    assert ops["_store_qsa_cache_rows"].called == (num_written > 0)
    cache.finish_kv_update.assert_called_once_with()
    cache.swap_in.assert_called_once()
    torch.testing.assert_close(cache.swap_in.call_args.kwargs["logical_topk_indices"], cache.swap_in.return_value)
    group.stage_prefill_rows.assert_called_once()
    source = group.stage_prefill_rows.call_args.args[1]
    assert source.data_ptr() == host.data_ptr()
    assert source.shape == (1, 128, 16)
    _, _, _, compact, staged_table, requests, positions, lengths, _ = ops["qsa_gbsa_attention"].call_args.args
    assert staged_table is table
    torch.testing.assert_close(requests, prefill_requests)
    torch.testing.assert_close(compact, selection[1:])
    torch.testing.assert_close(positions, side.logical_positions[1:])
    torch.testing.assert_close(lengths, side.seq_lens[1:])
