# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ascend overrides delegate vocabulary TP to capable vLLM releases."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import DeviceConfig, ParallelConfig, SchedulerConfig, VllmConfig, set_current_vllm_config

from vllm_ascend.ascend_config import (
    AscendConfig,
    FinegrainedTPConfig,
    SparseKVOffloadConfig,
    _move_vocab_tp_to_upstream,
)
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    AscendParallelLMHead,
    AscendVocabParallelEmbedding,
)


def test_old_vllm_keeps_ascend_vocabulary_config():
    ascend = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(),
        finegrained_tp_config=FinegrainedTPConfig(embedding_tensor_parallel_size=2),
    )
    _move_vocab_tp_to_upstream(ascend, SimpleNamespace(parallel_config=SimpleNamespace()))
    assert ascend.finegrained_tp_config.embedding_tensor_parallel_size == 2


@pytest.mark.skipif(
    not hasattr(ParallelConfig, "validate_vocab_parallel_sizes"),
    reason="Requires the upstream vocabulary TP implementation",
)
@pytest.mark.parametrize("legacy,native", [(2, 1), (1, 2), (2, 2), (0, 1)])
def test_vocab_config_has_one_collective_owner(legacy, native):
    parallel = ParallelConfig(
        data_parallel_size=2,
        embedding_tensor_parallel_size=native,
        lmhead_tensor_parallel_size=native,
    )
    ascend = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(),
        finegrained_tp_config=FinegrainedTPConfig(
            embedding_tensor_parallel_size=legacy,
            lmhead_tensor_parallel_size=legacy,
        ),
    )
    _move_vocab_tp_to_upstream(ascend, SimpleNamespace(parallel_config=parallel))
    assert parallel.embedding_tensor_parallel_size == max(1, legacy, native)
    assert parallel.lmhead_tensor_parallel_size == max(1, legacy, native)
    assert ascend.finegrained_tp_config.embedding_tensor_parallel_size == 1
    assert ascend.finegrained_tp_config.lmhead_tensor_parallel_size == 1
    _move_vocab_tp_to_upstream(ascend, SimpleNamespace(parallel_config=parallel))
    assert parallel.embedding_tensor_parallel_size == max(1, legacy, native)


@pytest.mark.skipif(
    not hasattr(ParallelConfig, "validate_vocab_parallel_sizes"),
    reason="Requires the upstream vocabulary TP implementation",
)
@pytest.mark.parametrize("failure", ["conflict", "divisibility", "pcp"])
def test_invalid_vocab_migration_preserves_both_configs(failure):
    parallel = ParallelConfig(
        data_parallel_size=4,
        lmhead_tensor_parallel_size=4 if failure == "conflict" else 1,
        prefill_context_parallel_size=2 if failure == "pcp" else 1,
    )
    ascend = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(),
        finegrained_tp_config=FinegrainedTPConfig(
            embedding_tensor_parallel_size=2,
            lmhead_tensor_parallel_size=3 if failure == "divisibility" else 2,
        ),
    )
    original_head_size = parallel.lmhead_tensor_parallel_size
    with pytest.raises(ValueError):
        _move_vocab_tp_to_upstream(ascend, SimpleNamespace(parallel_config=parallel))
    assert parallel.embedding_tensor_parallel_size == 1
    assert parallel.lmhead_tensor_parallel_size == original_head_size
    assert ascend.finegrained_tp_config.embedding_tensor_parallel_size == 2
    assert ascend.finegrained_tp_config.lmhead_tensor_parallel_size == (3 if failure == "divisibility" else 2)


@pytest.mark.skipif(
    not hasattr(ParallelConfig, "validate_vocab_parallel_sizes"),
    reason="Requires the upstream vocabulary TP implementation",
)
@pytest.mark.parametrize("layer_type", [AscendVocabParallelEmbedding, AscendParallelLMHead])
@pytest.mark.parametrize("disable_tp", [False, True])
def test_ascend_vocab_constructor_uses_real_upstream_loader(monkeypatch, layer_type, disable_tp):
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            embedding_tensor_parallel_size=2,
            lmhead_tensor_parallel_size=2,
        ),
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=SchedulerConfig(
            max_model_len=8,
            max_num_batched_tokens=8,
            max_num_seqs=4,
            is_encoder_decoder=False,
        ),
    )
    group = SimpleNamespace(rank_in_group=0, world_size=2, unique_name="vocab_test")
    for module in ("vllm_ascend.ops.vocab_parallel_embedding", "vllm.model_executor.layers.vocab_parallel_embedding"):
        monkeypatch.setattr(f"{module}.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm.model_executor.layers.vocab_parallel_embedding.get_vocab_exchange_group", lambda _: group)
    monkeypatch.setattr("vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_world_size", lambda: 1
    )
    tp_group = SimpleNamespace(all_reduce=Mock(side_effect=lambda values: values))
    monkeypatch.setattr("vllm.distributed.communication_op.get_tp_group", lambda: tp_group)
    with set_current_vllm_config(config):
        layer = layer_type(8, 2, padding_size=2, prefix="model.embed_tokens", disable_tp=disable_tp)
    weight = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    layer.weight_loader(layer.weight, weight)
    assert layer.tp_size == (1 if disable_tp else 2)
    assert layer.vocab_exchange_group is (None if disable_tp else group)
    torch.testing.assert_close(layer.weight, weight if disable_tp else weight[:4])
    if layer_type is AscendVocabParallelEmbedding:
        # A real parent forward performs lookup through the shared implementation.
        # The collective boundary substitutes zero contributions from the peer.
        group.all_gather = Mock(side_effect=lambda ids, dim: torch.cat((ids, ids)))
        group.reduce_scatter = Mock(side_effect=lambda values, dim: values[:8])
        ids = torch.tensor([0, 1, 2])
        torch.testing.assert_close(layer(ids), weight[ids])
        assert group.all_gather.call_count == (0 if disable_tp else 1)
        assert group.reduce_scatter.call_count == (0 if disable_tp else 1)
    else:
        group.all_gather = Mock(side_effect=lambda states, dim: torch.cat((states, states)))
        exchange = Mock(side_effect=lambda columns, group_name: columns)
        monkeypatch.setattr(torch.ops.vllm, "vocab_all_to_all", exchange)
        tp_group.all_gather = Mock(side_effect=lambda columns, dim: columns)
        with set_current_vllm_config(config):
            processor = AscendLogitsProcessor(8)
        states = torch.tensor([[1.0, 2.0]])
        expected = states @ layer.weight.T
        if not disable_tp:
            expected = torch.cat((expected, expected), dim=-1)
        torch.testing.assert_close(processor(layer, states), expected)
        assert group.all_gather.call_count == (0 if disable_tp else 1)
        assert exchange.call_count == (0 if disable_tp else 1)
