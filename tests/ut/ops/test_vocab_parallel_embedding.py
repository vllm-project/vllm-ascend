#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
# Adapted from vllm/tests/lora/test_layers.py

import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._dynamo.backends.common import aot_autograd
from vllm.config.vllm import set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.distributed import parallel_state
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    AscendParallelLMHead,
    AscendVocabParallelEmbedding,
    VocabParallelMode,
    _resolve_vocab_parallel_plan,
)


@pytest.mark.parametrize(
    ("has_hook", "tp_size", "has_bias", "accepted"),
    [
        (True, 1, False, True),
        (True, 1, False, False),
        (False, 1, False, False),
        (True, 2, False, False),
        (True, 1, True, False),
    ],
)
def test_optional_head_projection(monkeypatch, has_hook, tp_size, has_bias, accepted):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    hidden = torch.empty((4, 8), device="meta")
    bias = torch.empty(16, device="meta") if has_bias else None
    head = SimpleNamespace(tp_size=tp_size)
    logits = torch.empty((4, 16), device="meta")
    hook = MagicMock(return_value=logits if accepted else None)
    if has_hook:
        head.projection_hook = hook
    fallback = MagicMock()
    monkeypatch.setattr(LogitsProcessor, "_apply_head", fallback)
    config = MagicMock()
    config.model_config.head_dtype = None
    with set_current_vllm_config(config):
        processor = AscendLogitsProcessor(16)
        result = processor._apply_head(head, hidden, bias)

    if has_hook and tp_size == 1 and not has_bias:
        hook.assert_called_once_with(head, hidden, processor.head_dtype)
    else:
        hook.assert_not_called()
    if accepted:
        assert result is logits
        fallback.assert_not_called()
    else:
        assert result is fallback.return_value
        fallback.assert_called_once_with(head, hidden, bias)


def test_draft_projection_uses_local_shard_without_changing_target():
    config = MagicMock()
    config.model_config.head_dtype = torch.float32
    with set_current_vllm_config(config):
        processor = AscendLogitsProcessor(16)
    head = SimpleNamespace(tp_size=4, projection_hook=MagicMock())
    hidden = torch.empty((4, 8), device="meta")
    project = MagicMock()
    processor.projection_hook = project
    assert processor._apply_head(head, hidden, None) is project.return_value
    project.assert_called_once_with(head, hidden, processor.head_dtype)
    head.projection_hook.assert_not_called()


VOCAB_PARALLEL_EMBEDDING_TEST_NUM_RANDOM_SEEDS = 128


class TestCustomVocabParallelEmbedding(unittest.TestCase):
    def setUp(self):
        self.num_embeddings = 50
        self.embedding_dim = 10
        self.org_num_embeddings = 40
        self.padding_size = 8

        self.mock_group = mock.MagicMock()
        self.mock_group.world_size = 2
        self.mock_group.rank_in_group = 0
        self.mock_group.unique_name = "test_tp_group"

        self.mock_pcp_group = mock.MagicMock()
        self.mock_pcp_group.world_size = 1
        self.mock_pcp_group.rank_in_group = 0

        mock_vllm_config = MagicMock()
        mock_vllm_config.additional_config = {}
        self.mock_ascend_config = MagicMock()
        self.mock_ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size = 2
        self.mock_ascend_config.finegrained_tp_config.embedding_tensor_parallel_size = 2

        self.patches = [
            patch.object(parallel_state, "_MLP_TP", self.mock_group),
            patch.object(parallel_state, "_OTP", self.mock_group),
            patch("vllm_ascend.utils.get_ascend_config", return_value=self.mock_ascend_config),
            patch("vllm_ascend.distributed.parallel_state.get_lmhead_tp_group", return_value=self.mock_group),
            patch(
                "vllm.distributed.parallel_state.get_tp_group",
                return_value=self.mock_group,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.get_tp_group",
                return_value=self.mock_group,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group",
                return_value=self.mock_pcp_group,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.enable_pcp_embedding_lmhead_weight_sharding",
                return_value=False,
            ),
        ]

        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def _create_layer(self):
        # Patch methods and dependencies for VocabParallelEmbedding
        mock_group = MagicMock()
        mock_group.world_size = 2
        mock_group.rank_in_group = 0
        with (
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_tp_group", return_value=mock_group),
            patch("vllm.model_executor.layers.vocab_parallel_embedding.pad_vocab_size", side_effect=lambda x, y: x + y),
            patch("vllm.model_executor.layers.vocab_parallel_embedding.divide", side_effect=lambda x, y: x // y),
        ):
            # Create an instance of VocabParallelEmbedding
            layer = AscendVocabParallelEmbedding(
                num_embeddings=self.num_embeddings,
                embedding_dim=self.embedding_dim,
                org_num_embeddings=self.org_num_embeddings,
                padding_size=self.padding_size,
                quant_config=None,  # Mock quantization config
                prefix="",
            )

            layer.shard_indices = MagicMock()
            layer.shard_indices.org_vocab_start_index = 10
            layer.shard_indices.org_vocab_end_index = 20
            layer.shard_indices.num_org_vocab_padding = 5
            layer.shard_indices.added_vocab_start_index = 30
            layer.shard_indices.added_vocab_end_index = 40

            # Mock the quantization method
            layer.quant_method.embedding = MagicMock(
                side_effect=lambda _, x: torch.randn(x.shape[0], self.embedding_dim)
            )
            return layer

    def test_mask_input_for_vocab_range(self):
        """Test the mask and offset calculation helper function."""
        layer = self._create_layer()

        input_ = torch.tensor([5, 15, 25, 35, 45])

        masked_input, mask = layer._mask_input_for_vocab_range(
            input_,
            org_vocab_start_index=10,
            org_vocab_end_index=20,
            num_org_vocab_padding=5,
            added_vocab_start_index=30,
            added_vocab_end_index=40,
        )

        expected_mask = torch.tensor([True, False, True, False, True])
        self.assertTrue(torch.equal(mask, expected_mask), f"Mask mismatch. Expected {expected_mask}, got {mask}")

        expected_masked = torch.tensor([0, 5, 0, 20, 0])
        self.assertTrue(
            torch.equal(masked_input, expected_masked),
            f"Masked input mismatch. Expected {expected_masked}, got {masked_input}",
        )

    def test_forward_with_tp_size_1(self):
        """Test forward pass without tensor parallelism."""
        # Create a fresh mock embedding with tp_size=1
        layer = self._create_layer()
        layer.tp_size = 1
        self.mock_group.world_size = 1
        layer.quant_method.embedding = MagicMock(return_value=torch.randn(3, layer.embedding_dim))

        input_ = torch.tensor([1, 2, 3])

        with patch("torch.ops.vllm.all_reduce", side_effect=lambda x, _: x) as mock_reduce_tp1:
            output = layer.forward(input_)

        # Should just pass through without masking
        layer.quant_method.embedding.assert_called_once_with(layer, input_.long())
        self.assertEqual(output.shape, (3, layer.embedding_dim))

        # A tp_size==1 layer already holds the full output locally (e.g. the
        # replicated DSpark Markov head), so the reduce must be skipped.
        mock_reduce_tp1.assert_not_called()

    def test_forward_with_tp(self):
        layer = self._create_layer()
        layer.tp_size = 2

        input_ = torch.tensor([15, 35])  # one org vocab, one added vocab

        with patch("torch.ops.vllm.all_reduce", side_effect=lambda x, _: x) as mock_reduce_tp:
            # Call the forward method
            output = layer.forward(input_)

        # Check that masking was applied correctly
        layer.quant_method.embedding.assert_called_once()
        called_input = layer.quant_method.embedding.call_args[0][1]
        expected_input = torch.tensor([5, 20])  # after offset calculation
        self.assertTrue(torch.all(called_input == expected_input))

        # Check that all reduce was called
        mock_reduce_tp.assert_called_once()
        self.assertEqual(output.shape, (2, self.embedding_dim))

    def test_sequence_parallel_moe_keeps_complete_embedding(self):
        layer = self._create_layer()
        input_ = torch.tensor([15, 35, 16, 36])
        mock_vllm_config = MagicMock()
        mock_vllm_config.parallel_config.use_sequence_parallel_moe = True

        with (
            set_current_vllm_config(mock_vllm_config),
            patch("torch.ops.vllm.all_reduce", side_effect=lambda x, _: x) as mock_all_reduce,
            patch("torch.ops.vllm.reduce_scatter") as mock_reduce_scatter,
        ):
            output = layer.forward(input_)

        self.assertEqual(output.shape, (input_.shape[0], self.embedding_dim))
        mock_all_reduce.assert_called_once()
        mock_reduce_scatter.assert_not_called()

    def test_forward_with_invalid_vocab(self):
        """Test that invalid vocab indices are properly masked out."""
        # Create a fresh embedding layer
        layer = self._create_layer()
        input_ = torch.tensor([5, 15, 25, 35, 45])  # includes invalid cases
        # Create predictable mock output
        mock_output = torch.randn(5, self.embedding_dim)
        layer.quant_method.embedding = MagicMock(return_value=mock_output.clone())

        # Patch tensor_model_parallel_all_reduce to mock its behavior
        with patch("torch.ops.vllm.all_reduce", side_effect=lambda x, _: x):
            # Call the forward method
            output = layer.forward(input_)
        # Check that invalid positions (0, 2, 4) were zeroed out
        self.assertTrue(torch.all(output[0] == 0))
        self.assertTrue(torch.all(output[2] == 0))
        self.assertTrue(torch.all(output[4] == 0))
        self.assertTrue(torch.all(output[1] == mock_output[1]))
        self.assertTrue(torch.all(output[3] == mock_output[3]))
        self.assertEqual(output.shape, (5, self.embedding_dim))

    def test_output_shape(self):
        """Test that output shape is correct."""
        # Create a fresh embedding layer
        layer = self._create_layer()

        test_cases = [
            (torch.tensor([15]), (1, self.embedding_dim)),
            (torch.tensor([15, 35]), (2, self.embedding_dim)),
            (torch.tensor([15, 35, 16, 36]), (4, self.embedding_dim)),
        ]

        for input_, expected_shape in test_cases:
            with self.subTest(input=input_):
                with patch("torch.ops.vllm.all_reduce", side_effect=lambda x, _: x):
                    # Call the forward method
                    output = layer.forward(input_)
                self.assertEqual(output.shape, expected_shape)

    def test_disable_tp(self):
        layer = AscendVocabParallelEmbedding(
            num_embeddings=self.num_embeddings,
            embedding_dim=self.embedding_dim,
            org_num_embeddings=self.org_num_embeddings,
            padding_size=self.padding_size,
            quant_config=None,
            prefix="",
            disable_tp=True,
        )

        self.assertTrue(layer.disable_tp)
        self.assertIs(layer.parallel_mode, VocabParallelMode.REPLICATED)
        self.assertIsNone(layer.token_exchange_group)
        self.assertIsNone(layer.output_reduce_group)
        self.assertEqual(layer.tp_size, 1)
        self.assertEqual(layer.tp_rank, 0)

    def test_dspark_markov_lm_head_replicated(self):
        """The DSpark markov lm_head is replicated on every rank (vllm#49731).

        vllm's DSparkMarkovHead constructs markov_w2 as a ParallelLMHead with
        disable_tp=True; its prefix ("layers.N.markov_head.markov_w2")
        contains "head", so disable_tp must win over the lmhead prefix match
        even when lmhead_tp is enabled — setUp makes lmhead_tp_enable()
        return True — and pin the layer to the world_size=1 ReplicatedGroup
        so every rank holds the full table and forward skips all
        communication.
        """
        with (
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_tp_group", return_value=MagicMock()),
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_world_size",
                return_value=2,
            ),
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.pad_vocab_size",
                side_effect=lambda x, y: x + y,
            ),
            patch("vllm.model_executor.layers.vocab_parallel_embedding.divide", side_effect=lambda x, y: x // y),
        ):
            layer = AscendVocabParallelEmbedding(
                num_embeddings=self.num_embeddings,
                embedding_dim=self.embedding_dim,
                org_num_embeddings=self.org_num_embeddings,
                padding_size=self.padding_size,
                quant_config=None,
                prefix="layers.0.markov_head.markov_w2",
                disable_tp=True,
            )

        self.assertIs(layer.parallel_mode, VocabParallelMode.REPLICATED)
        self.assertIsNone(layer.token_exchange_group)
        self.assertIsNone(layer.output_reduce_group)
        self.assertEqual(layer.tp_size, 1)
        self.assertEqual(layer.tp_rank, 0)

        # tp_size==1: shard indices cover the full padded vocab, so each rank
        # holds the entire markov table (no padding rows reserved for peers).
        self.assertEqual(layer.num_embeddings_per_partition, layer.num_embeddings_padded)
        self.assertEqual(layer.num_org_embeddings_per_partition, layer.org_vocab_size_padded)
        self.assertEqual(layer.num_added_embeddings_per_partition, layer.num_added_embeddings)


def _exchange_embedding(monkeypatch, mode, tp_rank=0, tp_size=1, exchange_rank=0, model_config=None):
    """Keep real planning, weight loading and lookup; replace only runtime topology."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    tp_group = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_size, unique_name="tp")
    exchange_group = SimpleNamespace(rank_in_group=exchange_rank, world_size=2)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2 if mode is VocabParallelMode.PCP_X_TP else 1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        model_config=model_config,
    )
    for name, value in (
        ("get_tp_group", tp_group),
        ("get_pcp_group", exchange_group),
        ("get_embed_tp_group", exchange_group),
        ("get_current_vllm_config", config),
        ("get_current_vllm_config_or_none", config),
        ("get_potential_max_tokens", 8),
        ("enable_pcp_embedding_lmhead_weight_sharding", mode is VocabParallelMode.PCP_X_TP),
        ("embedding_tp_enable", mode is VocabParallelMode.FINE_GRAINED),
        ("lmhead_tp_enable", False),
    ):
        monkeypatch.setattr(f"{module}.{name}", lambda value=value: value)
    layer = AscendVocabParallelEmbedding(8, 2, padding_size=4, prefix="model.embed_tokens")
    weight = torch.arange(16, dtype=torch.float32).reshape(8, 2) + 1
    layer.weight_loader(layer.weight, weight)
    assert layer.parallel_mode is mode
    return layer, weight


@pytest.mark.parametrize(
    "mode,tp_size",
    [
        (VocabParallelMode.PCP_X_TP, 1),
        (VocabParallelMode.PCP_X_TP, 2),
        (VocabParallelMode.FINE_GRAINED, 1),
        # Fine-grained embedding TP composed with standard TP.
        (VocabParallelMode.FINE_GRAINED, 2),
    ],
)
def test_embedding_exchange_batch_lifecycle(monkeypatch, mode, tp_size):
    def run_batch(layer, weight, ids, span, tp_rank, rank):
        padded_ids = torch.zeros(2, span, dtype=torch.long)
        for peer in range(2):
            padded_ids[peer, : ids[peer].numel()] = ids[peer]
        gathered = padded_ids.flatten()
        expected = weight[gathered]
        local_contribution = expected * (gathered // layer.num_embeddings_per_partition == layer.tp_rank).unsqueeze(-1)
        tp_contribution = expected * (gathered // (8 // tp_size) == tp_rank).unsqueeze(-1)
        events = []
        embedding = layer.quant_method.embedding
        lookup_output = None

        def capture_embedding(*args):
            nonlocal lookup_output
            lookup_output = embedding(*args)
            return lookup_output

        def all_gather(input_, dim):
            events.append("gather")
            assert dim == 0
            torch.testing.assert_close(input_, padded_ids[rank])
            return gathered.clone()

        def reduce_scatter(input_, dim):
            events.append("scatter")
            assert dim == 0
            assert lookup_output is not None and input_.data_ptr() == lookup_output.data_ptr()
            torch.testing.assert_close(input_, local_contribution)
            return tp_contribution.reshape(2, span, 2)[rank].clone()

        def all_reduce(output, group_name):
            events.append("reduce")
            assert group_name == "tp"
            torch.testing.assert_close(output, tp_contribution.reshape(2, span, 2)[rank, : ids[rank].numel()])
            return weight[ids[rank]]

        monkeypatch.setattr(layer.token_exchange_group, "all_gather", all_gather, raising=False)
        monkeypatch.setattr(layer.token_exchange_group, "reduce_scatter", reduce_scatter, raising=False)
        monkeypatch.setattr(torch.ops.vllm, "all_reduce", all_reduce)
        with patch.object(layer.quant_method, "embedding", capture_embedding):
            output = layer(ids[rank])
        torch.testing.assert_close(output, weight[ids[rank]])
        assert events == ["gather", "scatter"] + (["reduce"] if tp_size > 1 else [])

    # One lifecycle covers fallback, unequal MM rows, graph-padded model input,
    # shrinking batches and idle ranks. Fine-grained DP must keep fixed capacity.
    batches = [
        ([1, 5], [2, 6, 7], None, False, 8),
        ([1, 5], [2, 6, 7], 3, False, 3),
        ([1, 5, 0, 0], [2, 6, 7, 0], None, True, 4),
        ([7], [1, 6], 2, False, 2),
        ([], [2, 5], 2, False, 2),
        ([], [], 0, False, 1),
    ]
    for tp_rank in range(tp_size):
        for rank in range(2):
            layer, weight = _exchange_embedding(monkeypatch, mode, tp_rank, tp_size, rank)
            for first_ids, second_ids, published_span, in_forward, pcp_span in batches:
                ids = [torch.tensor(first_ids, dtype=torch.long), torch.tensor(second_ids, dtype=torch.long)]
                span = pcp_span if mode is VocabParallelMode.PCP_X_TP else 8
                if published_span is not None:
                    layer.set_embedding_num_tokens_padded(published_span)
                with override_forward_context(ForwardContext({}, {}, {}) if in_forward else None):
                    run_batch(layer, weight, ids, span, tp_rank, rank)


@pytest.mark.parametrize("num_tokens,padded_tokens", [(3, 2), (1, 9)])
def test_embedding_exchange_rejects_invalid_batch_before_communication(monkeypatch, num_tokens, padded_tokens):
    layer, _ = _exchange_embedding(monkeypatch, VocabParallelMode.PCP_X_TP)
    layer.set_embedding_num_tokens_padded(padded_tokens)
    with (
        override_forward_context(None),
        patch.object(layer.token_exchange_group, "all_gather", create=True) as gather,
        pytest.raises(ValueError, match="must cover .* tokens and fit the static capacity"),
    ):
        layer(torch.ones(num_tokens, dtype=torch.long))
    gather.assert_not_called()


@pytest.mark.parametrize("mode", [VocabParallelMode.PCP_X_TP, VocabParallelMode.FINE_GRAINED])
def test_embedding_exchange_compilation(monkeypatch, mode):
    """AOT must keep scratch batch-sized and preserve outputs across calls."""
    # CPU UTs mock NPU APIs; Dynamo must not query a real accelerator stream.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    layer, weight = _exchange_embedding(monkeypatch, mode)
    monkeypatch.setattr(layer.token_exchange_group, "all_gather", lambda x, dim: x.repeat(2), raising=False)
    monkeypatch.setattr(
        layer.token_exchange_group, "reduce_scatter", lambda x, dim: x[: x.shape[0] // 2].clone(), raising=False
    )
    graphs = []

    def compiler(graph, inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    compiled = torch.compile(layer.forward, backend=aot_autograd(fw_compiler=compiler), fullgraph=True, dynamic=True)
    # The mock returns only rank 0's contribution, including zeros for non-local IDs.
    weight[layer.num_embeddings_per_partition :] = 0
    outputs = []
    with override_forward_context(ForwardContext({}, {}, {})):
        for ids in [[0, 4], [3], [2, 1, 3, 2], [], [1, 3]]:
            ids = torch.tensor(ids, dtype=torch.long)
            output = compiled(ids)
            outputs.append((output, weight[ids]))
        for output, expected in outputs:
            torch.testing.assert_close(output, expected)
    assert graphs
    for graph in graphs:
        targets = [node.target for node in graph.graph.nodes]
        # The mock ReduceScatter slices the masked rows and clones its result.
        lookup = targets.index(torch.ops.aten.embedding.default)
        scatter = targets.index(torch.ops.aten.slice.Tensor, lookup)
        masking = set(targets[lookup + 1 : scatter])
        assert torch.ops.aten.where.self in masking
        assert masking.isdisjoint(
            {torch.ops.aten.masked_fill.Scalar, torch.ops.aten.clone.default, torch.ops.aten.copy_.default}
        )
    assert all("slice_scatter" not in str(node.target) for graph in graphs for node in graph.graph.nodes)
    assert not any(name.startswith("_embed_") for name in vars(layer))


def _composed_lmhead(monkeypatch, lmtp_rank, lmtp_world, tp_rank, tp_world):
    """Build an LM head under a composed finegrained x standard-TP topology."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    lmtp_group = SimpleNamespace(rank_in_group=lmtp_rank, world_size=lmtp_world)
    tp_group = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_world)
    for name, value in (
        ("get_tp_group", tp_group),
        ("get_lmhead_tp_group", lmtp_group),
        ("enable_pcp_embedding_lmhead_weight_sharding", False),
        ("embedding_tp_enable", False),
        ("lmhead_tp_enable", True),
    ):
        monkeypatch.setattr(f"{module}.{name}", lambda value=value: value)
    return AscendParallelLMHead(
        num_embeddings=50,
        embedding_dim=8,
        org_num_embeddings=40,
        padding_size=8,
        prefix="lm_head",
    )


def test_composed_lmhead_shards_tile_padded_vocabulary(monkeypatch):
    """The composed (finegrained x TP) encoding shards the vocabulary over the
    TP-outer / fine-grained-inner grid: every tp_rank x lmtp_rank combination
    gets a unique shard that tiles the padded vocabulary evenly."""
    heads = [_composed_lmhead(monkeypatch, lmtp_rank, 2, tp_rank, 2) for tp_rank in range(2) for lmtp_rank in range(2)]

    # shard ranks are unique, consecutive, and drive an even vocab split.
    assert sorted(h.tp_rank for h in heads) == list(range(4))
    for head in heads:
        assert head.tp_size == 4
        assert head.output_gather_group is not None
        assert head.num_embeddings_per_partition == head.num_embeddings_padded // 4
        assert head.shard_indices.org_vocab_start_index == head.org_vocab_size_padded * head.tp_rank // head.tp_size
    # Org spans, concatenated in shard order, tile [0, org_vocab_size_padded).
    org_spans = sorted((h.shard_indices.org_vocab_start_index, h.shard_indices.org_vocab_end_index) for h in heads)
    assert org_spans[0][0] == 0
    assert all(org_spans[i][1] == org_spans[i + 1][0] for i in range(len(org_spans) - 1))
    assert org_spans[-1][1] == heads[0].org_vocab_size_padded


@pytest.mark.parametrize(
    "lmtp_world,tp_world,expected_padding",
    [(2, 2, 8), (4, 4, 16), (8, 3, 24)],
)
def test_composed_lmhead_padding_covers_shard_count(monkeypatch, lmtp_world, tp_world, expected_padding):
    """The padding granularity grows to the lcm with the shard count so the
    padded vocabulary always divides evenly across the composed grid."""
    head = _composed_lmhead(monkeypatch, 0, lmtp_world, 0, tp_world)

    assert head.tp_size == lmtp_world * tp_world
    assert head.padding_size == expected_padding
    assert head.num_embeddings_padded % head.tp_size == 0
    assert head.output_gather_group is not None
    # tp_world == 1 keeps the legacy padding untouched (backwards compatible).
    pure_dp = _composed_lmhead(monkeypatch, 1, lmtp_world, 0, 1)
    assert pure_dp.padding_size == 8
    assert pure_dp.output_gather_group is None


class TestVocabParallelPlan(unittest.TestCase):
    def test_resolve_vocab_parallel_plan(self):
        """Cover layout selection, communication groups, and conflicts."""

        def group(rank, world_size):
            return MagicMock(rank_in_group=rank, world_size=world_size)

        pcp_group = group(1, 2)
        embed_group = group(2, 4)
        lmhead_group = group(3, 4)
        pcp_config = MagicMock()
        pcp_config.parallel_config.prefill_context_parallel_size = 2
        cases: tuple[
            tuple[str, str, bool, bool, bool, bool, int, int, VocabParallelMode, int, int],
            ...,
        ] = (
            ("replicated", "layers.0.markov_head", True, False, False, False, 0, 1, VocabParallelMode.REPLICATED, 0, 1),
            ("standard", "model.norm", False, False, False, False, 1, 2, VocabParallelMode.STANDARD, 1, 2),
            (
                "fine-grained embedding (pure dp)",
                "model.embed_tokens",
                False,
                False,
                True,
                False,
                0,
                1,
                VocabParallelMode.FINE_GRAINED,
                2,
                4,
            ),
            (
                "composed embedding (finegrained x tp)",
                "model.embed_tokens",
                False,
                False,
                True,
                False,
                1,
                2,
                VocabParallelMode.FINE_GRAINED,
                1 * 4 + 2,
                4 * 2,
            ),
            (
                "fine-grained lm head (pure dp)",
                "lm_head",
                False,
                False,
                False,
                True,
                0,
                1,
                VocabParallelMode.FINE_GRAINED,
                3,
                4,
            ),
            (
                "composed lm head (finegrained x tp)",
                "lm_head",
                False,
                False,
                False,
                True,
                1,
                2,
                VocabParallelMode.FINE_GRAINED,
                1 * 4 + 3,
                4 * 2,
            ),
            (
                "pcp embedding",
                "model.embed_tokens",
                False,
                True,
                False,
                False,
                1,
                2,
                VocabParallelMode.PCP_X_TP,
                3,
                4,
            ),
            (
                "pcp lm head",
                "lm_head",
                False,
                True,
                False,
                False,
                1,
                2,
                VocabParallelMode.PCP_X_TP,
                3,
                4,
            ),
        )

        for name, prefix, disable_tp, pcp, embed_tp, lmhead_tp, tp_rank, tp_world, mode, rank, world_size in cases:
            tp_group = group(tp_rank, tp_world)
            with (
                self.subTest(name=name),
                patch(
                    "vllm_ascend.ops.vocab_parallel_embedding.enable_pcp_embedding_lmhead_weight_sharding",
                    return_value=pcp,
                ),
                patch("vllm_ascend.ops.vocab_parallel_embedding.embedding_tp_enable", return_value=embed_tp),
                patch("vllm_ascend.ops.vocab_parallel_embedding.lmhead_tp_enable", return_value=lmhead_tp),
                patch(
                    "vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config_or_none",
                    return_value=pcp_config,
                ),
                patch("vllm_ascend.ops.vocab_parallel_embedding.get_tp_group", return_value=tp_group),
                patch("vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group", return_value=pcp_group),
                patch("vllm_ascend.ops.vocab_parallel_embedding.get_embed_tp_group", return_value=embed_group),
                patch("vllm_ascend.ops.vocab_parallel_embedding.get_lmhead_tp_group", return_value=lmhead_group),
            ):
                plan = _resolve_vocab_parallel_plan(prefix=prefix, disable_tp=disable_tp)

            self.assertIs(plan.mode, mode)
            self.assertEqual((plan.shard_rank, plan.shard_world_size), (rank, world_size))
            expected_tp_gather = tp_group if name == "composed lm head (finegrained x tp)" else None
            self.assertIs(plan.output_gather_group, expected_tp_gather)
            if name == "pcp embedding":
                self.assertIs(plan.token_exchange_group, pcp_group)
                self.assertIs(plan.output_reduce_group, tp_group)
            elif name == "fine-grained embedding (pure dp)":
                self.assertIs(plan.token_exchange_group, embed_group)
                self.assertIsNone(plan.output_reduce_group)
            elif name == "composed embedding (finegrained x tp)":
                self.assertIs(plan.token_exchange_group, embed_group)
                self.assertIs(plan.output_reduce_group, tp_group)
            elif mode is VocabParallelMode.STANDARD:
                self.assertIsNone(plan.token_exchange_group)
                self.assertIs(plan.output_reduce_group, tp_group)
            else:
                self.assertIsNone(plan.token_exchange_group)
                self.assertIsNone(plan.output_reduce_group)

        non_pcp_config = MagicMock()
        non_pcp_config.parallel_config.prefill_context_parallel_size = 1
        tp_group = group(1, 2)
        with (
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.enable_pcp_embedding_lmhead_weight_sharding",
                return_value=True,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config_or_none",
                return_value=non_pcp_config,
            ),
            patch("vllm_ascend.ops.vocab_parallel_embedding.embedding_tp_enable", return_value=False),
            patch("vllm_ascend.ops.vocab_parallel_embedding.lmhead_tp_enable", return_value=False),
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_tp_group", return_value=tp_group),
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group") as get_pcp_group,
        ):
            plan = _resolve_vocab_parallel_plan(prefix="model.embed_tokens", disable_tp=False)

        self.assertIs(plan.mode, VocabParallelMode.STANDARD)
        get_pcp_group.assert_not_called()

        for prefix, embed_tp, lmhead_tp, error in (
            ("model.embed_tokens", True, False, "embedding_tensor_parallel_size"),
            ("lm_head", False, True, "lmhead_tensor_parallel_size"),
        ):
            with (
                self.subTest(prefix=prefix, error=error),
                patch(
                    "vllm_ascend.ops.vocab_parallel_embedding.enable_pcp_embedding_lmhead_weight_sharding",
                    return_value=True,
                ),
                patch("vllm_ascend.ops.vocab_parallel_embedding.embedding_tp_enable", return_value=embed_tp),
                patch("vllm_ascend.ops.vocab_parallel_embedding.lmhead_tp_enable", return_value=lmhead_tp),
                patch(
                    "vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config_or_none",
                    return_value=pcp_config,
                ),
                patch("vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group", return_value=pcp_group),
                self.assertRaisesRegex(ValueError, error),
            ):
                _resolve_vocab_parallel_plan(prefix=prefix, disable_tp=False)


class TestAscendLogitsProcessor(unittest.TestCase):
    def setUp(self):
        self.mock_vllm_config = MagicMock()
        self.mock_vllm_config.compilation_config.custom_ops = ["all"]
        self.mock_vllm_config.model_config = None

        from vllm.config.vllm import set_current_vllm_config

        self.config_context = set_current_vllm_config(self.mock_vllm_config)
        self.config_context.__enter__()
        self.addCleanup(self.config_context.__exit__, None, None, None)
        self.vocab_size = 50
        self.num_embeddings = 50
        self.embedding_dim = 10
        self.org_num_embeddings = 40
        self.padding_size = 8

        self.mock_group = MagicMock()
        self.mock_group.world_size = 2
        self.mock_group.rank_in_group = 0
        self.mock_pcp_group = MagicMock(world_size=1, rank_in_group=0)
        # Trivial TP group keeps the pure-DP (pre-composition) semantics.
        self.mock_tp_group = MagicMock(world_size=1, rank_in_group=0)
        self.mock_ascend_config = MagicMock()

        self.mock_quant_method = MagicMock()
        # 2 rows so lmhead_all_to_all's equal split (world_size=2) holds.
        self.mock_quant_method.apply = MagicMock(return_value=torch.randn(2, self.vocab_size))
        self.mock_all_to_all_single = MagicMock(side_effect=lambda out, inp, **kwargs: out.copy_(inp))
        self.patches = [
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_lmhead_tp_group", return_value=self.mock_group),
            patch("vllm_ascend.ops.vocab_parallel_embedding.lmhead_tp_enable", return_value=True),
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_tp_group", return_value=self.mock_tp_group),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group",
                return_value=self.mock_pcp_group,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.enable_pcp_embedding_lmhead_weight_sharding",
                return_value=False,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.dist.all_to_all_single",
                self.mock_all_to_all_single,
            ),
            patch(
                "vllm_ascend.ops.vocab_parallel_embedding.get_lmhead_tp_group.all_gather",
                return_value=torch.randn(2, self.vocab_size),
            ),
        ]

        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_create_processor(self):
        processor = AscendLogitsProcessor(vocab_size=self.vocab_size)
        self.assertEqual(processor.vocab_size, self.vocab_size)

    def test_get_logits(self):
        processor = AscendLogitsProcessor(vocab_size=self.vocab_size)
        lmhead = AscendParallelLMHead(
            num_embeddings=self.num_embeddings, embedding_dim=self.embedding_dim, prefix="lm_head"
        )
        lmhead.quant_method = self.mock_quant_method
        lmhead.quant_method.apply = self.mock_quant_method.apply
        hidden_state = torch.randn(1, self.org_num_embeddings)
        logits = processor._get_logits(hidden_state, lmhead)
        self.mock_quant_method.apply.assert_called_once()
        # The lmhead-TP path must actually reach the collective; a missing
        # assertion here would silently regress to not exercising it.
        self.mock_all_to_all_single.assert_called_once()
        # [N/P, V] after redistribution, then truncated to org_vocab_size.
        self.assertEqual(logits.shape, (1, self.vocab_size))
        # Pure fine-grained TP (tp == 1) must not touch TP state at all.
        self.mock_tp_group.all_gather.assert_not_called()

    def test_get_logits_replicated_head_takes_normal_path(self):
        """A replicated head (tp_size==1, e.g. the DSpark Markov w2) must not
        join the lmhead_tp logits exchange even when lmhead_tp is enabled:
        it holds the full table locally, so gathering/scattering across the
        finegrained group would be wrong."""
        hidden_states = torch.randn(1, 4)
        replicated_head = MagicMock()
        replicated_head.tp_size = 1
        replicated_head.parallel_mode = VocabParallelMode.REPLICATED
        processor = AscendLogitsProcessor(vocab_size=self.vocab_size)
        with (
            patch.object(processor, "_get_logits_normal", return_value="normal") as mock_normal,
            patch.object(processor, "_get_logits_lmheadtp") as mock_lmheadtp,
        ):
            result = processor._get_logits(hidden_states, replicated_head, None)

        self.assertEqual(result, "normal")
        mock_normal.assert_called_once_with(hidden_states, replicated_head, None)
        mock_lmheadtp.assert_not_called()

    def test_get_logits_sharded_head_takes_lmheadtp_path(self):
        """A tp_size>1 lm_head keeps the lmhead_tp path (guard precision)."""
        hidden_states = torch.randn(1, 4)
        sharded_head = MagicMock()
        sharded_head.tp_size = 2
        sharded_head.parallel_mode = VocabParallelMode.FINE_GRAINED
        processor = AscendLogitsProcessor(vocab_size=self.vocab_size)
        with (
            patch.object(processor, "_get_logits_normal") as mock_normal,
            patch.object(processor, "_get_logits_lmheadtp", return_value="lmheadtp") as mock_lmheadtp,
        ):
            result = processor._get_logits(hidden_states, sharded_head, None)

        self.assertEqual(result, "lmheadtp")
        mock_lmheadtp.assert_called_once_with(hidden_states, sharded_head, None)
        mock_normal.assert_not_called()

    def test_get_logits_lmheadtp_composes_tp_gather(self):
        """With standard TP composed in, the LM-head path reconstructs the
        fine-grained spans first (all-to-all) and only then gathers the
        remaining vocabulary spans over the TP group, so the TP collective
        carries the local token rows rather than the whole group's."""
        processor = AscendLogitsProcessor(vocab_size=self.vocab_size)
        # Composed layout: fine-grained group of 2 x standard TP of 2. The
        # setUp patches keep the fine-grained exchange; retarget the TP group.
        self.mock_tp_group.configure_mock(world_size=2, rank_in_group=1)
        events = []

        def tp_all_gather(logits, *, dim):
            events.append(("tp", dim, tuple(logits.shape)))
            return torch.cat((logits, logits + 20), dim=dim)

        self.mock_tp_group.all_gather.side_effect = tp_all_gather
        lmhead = AscendParallelLMHead(
            num_embeddings=self.num_embeddings, embedding_dim=self.embedding_dim, prefix="lm_head"
        )
        # The head itself must have resolved the composed layout.
        self.assertEqual((lmhead.tp_rank, lmhead.tp_size), (1 * 2 + 0, 4))
        # Emit the real per-partition width so the gathered shape is meaningful:
        # P fine-grained shards of one TP column add up to V / T.
        shard_width = lmhead.num_embeddings_per_partition
        self.mock_quant_method.apply.return_value = torch.randn(2, shard_width)
        lmhead.quant_method = self.mock_quant_method
        lmhead.quant_method.apply = self.mock_quant_method.apply

        logits = processor._get_logits(torch.randn(1, self.org_num_embeddings), lmhead, None)

        # The TP gather runs after the all-to-all and carries the redistributed
        # [N/P, P * V/(P*T)] shape; the truncated result is the org vocabulary.
        self.assertEqual(events, [("tp", -1, (1, 2 * shard_width))])
        self.assertEqual(logits.shape, (1, self.vocab_size))
        self.mock_all_to_all_single.assert_called_once()

    def test_get_logits_pcp_reconstructs_vocab_in_group_order(self):
        processor = AscendLogitsProcessor(vocab_size=7)
        lm_head = MagicMock(parallel_mode=VocabParallelMode.PCP_X_TP)
        events = []

        pcp_group = MagicMock(world_size=2)
        tp_group = MagicMock(world_size=2)

        def pcp_all_gather(logits, *, dim):
            events.append(("pcp", dim))
            return torch.cat((logits, logits + 10), dim=dim)

        def tp_all_gather(logits, *, dim):
            events.append(("tp", dim))
            return torch.cat((logits, logits + 20), dim=dim)

        pcp_group.all_gather.side_effect = pcp_all_gather
        tp_group.all_gather.side_effect = tp_all_gather
        with (
            patch.object(processor, "_apply_head", return_value=torch.tensor([[0.0, 1.0]])),
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group", return_value=pcp_group),
            patch("vllm_ascend.ops.vocab_parallel_embedding.get_tp_group", return_value=tp_group),
        ):
            logits = processor._get_logits(torch.randn(1, 4), lm_head)

        self.assertEqual(events, [("pcp", -1), ("tp", -1)])
        self.assertTrue(torch.equal(logits, torch.tensor([[0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 30.0]])))


def test_tied_embedding_uses_lmhead_exchange(monkeypatch):
    layer, _ = _exchange_embedding(monkeypatch, VocabParallelMode.FINE_GRAINED)
    group = SimpleNamespace(world_size=2, device_group=None, all_gather=lambda hidden, dim: torch.cat((hidden, hidden)))
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    monkeypatch.setattr(f"{module}.get_lmhead_tp_group", lambda: group)
    monkeypatch.setattr(f"{module}.dist.all_to_all_single", lambda output, source, **kwargs: output.copy_(source))
    config = MagicMock()
    config.model_config.head_dtype = None
    with set_current_vllm_config(config):
        processor = AscendLogitsProcessor(vocab_size=8)
        logits = processor._get_logits(torch.ones(1, 2), layer)
    assert logits.shape == (1, 8)


@pytest.mark.parametrize(
    "prefix,tp,enabled",
    [("", 1, True), ("model", 1, True), ("", 2, True), ("model", 1, False)],
)
def test_issue26735_qwen4exp_input_shards(monkeypatch, prefix, tp, enabled):
    from vllm_ascend.models.qwen4_exp import model
    from vllm_ascend.ops import head_parallel, vocab_parallel_embedding

    monkeypatch.setattr(model, "get_ascend_device_type", lambda: None)
    upstream = model.upstream_model
    vocab = 128 * tp
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=2,
            eplb_config=SimpleNamespace(num_redundant_experts=0),
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                vocab_size=vocab,
                hidden_size=16,
                layer_types=[],
                linear_num_key_heads=16,
                linear_num_value_heads=24,
            )
        ),
    )
    monkeypatch.setattr(head_parallel, "get_head_parallel_size", lambda _: tp * 2)
    monkeypatch.setattr(upstream, "is_hc_sequence_parallel_enabled", lambda _: False)
    monkeypatch.setattr(upstream, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    reference = torch.arange(vocab * 16, dtype=torch.float32).reshape(vocab, 16)
    shards = []

    class EmbeddingBuilt(Exception):
        pass

    config.model_config.get_vocab_size = lambda: vocab
    config.model_config.get_inputs_embeds_size = lambda: 16

    def build_embedding(*args, **kwargs):
        layer = AscendVocabParallelEmbedding(*args, **kwargs)
        layer.weight_loader(layer.weight, reference)
        shards.append(layer)
        # Stop before decoder construction.
        raise EmbeddingBuilt

    monkeypatch.setattr(upstream, "VocabParallelEmbedding", build_embedding)
    for rank in range(tp * 2):
        _exchange_embedding(
            monkeypatch,
            VocabParallelMode.PCP_X_TP,
            tp_rank=rank // 2,
            tp_size=tp,
            exchange_rank=rank % 2,
            model_config=config.model_config,
        )
        monkeypatch.setattr(vocab_parallel_embedding, "enable_pcp_embedding_lmhead_weight_sharding", lambda: enabled)
        with pytest.raises(EmbeddingBuilt):
            model.AscendQwen4ExpModel(vllm_config=config, prefix=prefix)
        layer = shards[-1]
        assert layer.parallel_mode is (VocabParallelMode.PCP_X_TP if enabled else VocabParallelMode.STANDARD)
        expected = reference.chunk(tp * 2)[rank] if enabled else reference
        torch.testing.assert_close(layer.weight, expected.to(layer.weight))


def test_issue26735_unnamed_embedding_roles(monkeypatch):
    from vllm_ascend.ops import vocab_parallel_embedding as ops

    _exchange_embedding(monkeypatch, VocabParallelMode.PCP_X_TP)
    config = ops.get_current_vllm_config_or_none()
    text = SimpleNamespace(max_position_embeddings=64, type_vocab_size=2)
    config.model_config = SimpleNamespace(
        get_vocab_size=lambda: 128, get_inputs_embeds_size=lambda: 16, hf_text_config=text
    )
    assert AscendVocabParallelEmbedding(128, 16).parallel_mode is VocabParallelMode.PCP_X_TP
    assert AscendVocabParallelEmbedding(128, 16, disable_tp=True).parallel_mode is VocabParallelMode.REPLICATED
    for layer in (
        AscendVocabParallelEmbedding(64, 16),
        AscendVocabParallelEmbedding(2, 16),
        AscendVocabParallelEmbedding(128, 8),
        AscendVocabParallelEmbedding(128, 16, prefix="position_embeddings"),
        AscendParallelLMHead(128, 8),
    ):
        assert layer.parallel_mode is VocabParallelMode.STANDARD

    text.max_position_embeddings = 128
    assert AscendVocabParallelEmbedding(128, 16).parallel_mode is VocabParallelMode.STANDARD
    assert AscendVocabParallelEmbedding(128, 16, prefix="embed_tokens").parallel_mode is VocabParallelMode.PCP_X_TP
    text.max_position_embeddings = 64
    text.type_vocab_size = 128
    assert AscendVocabParallelEmbedding(128, 16).parallel_mode is VocabParallelMode.STANDARD
    config.model_config = None
    assert AscendVocabParallelEmbedding(128, 16).parallel_mode is VocabParallelMode.STANDARD
    monkeypatch.setattr(ops, "get_current_vllm_config_or_none", lambda: None)
    assert AscendVocabParallelEmbedding(128, 16).parallel_mode is VocabParallelMode.STANDARD


@pytest.mark.parametrize("prefix", ["", "output"])
def test_issue26735_tied_head_gathers_full_vocab(monkeypatch, prefix):
    model = SimpleNamespace(
        get_vocab_size=lambda: 128, get_inputs_embeds_size=lambda: 16, hf_text_config=SimpleNamespace()
    )
    weight = torch.arange(128, dtype=torch.float32).view(-1, 1).repeat(1, 16)
    hidden = torch.ones(1, 16)
    heads = []
    for rank in range(2):
        _exchange_embedding(monkeypatch, VocabParallelMode.PCP_X_TP, exchange_rank=rank, model_config=model)
        layer = AscendVocabParallelEmbedding(128, 16)
        layer.weight_loader(layer.weight, weight)
        head = AscendParallelLMHead(128, 16, prefix=prefix)
        assert head.parallel_mode is VocabParallelMode.PCP_X_TP
        assert head.shard_indices == layer.shard_indices
        assert head.token_exchange_group is None
        heads.append(head.tie_weights(layer))

    config = MagicMock()
    config.model_config.head_dtype = None
    with set_current_vllm_config(config):
        processor = AscendLogitsProcessor(vocab_size=128)
        partials = [processor._get_logits(hidden, head, skip_gather=True) for head in heads]
        for rank, head in enumerate(heads):

            def gather(local, dim, rank=rank):
                torch.testing.assert_close(local, partials[rank])
                return torch.cat(partials, dim=dim)

            group = SimpleNamespace(world_size=2, rank_in_group=rank, all_gather=gather)
            monkeypatch.setattr("vllm_ascend.ops.vocab_parallel_embedding.get_pcp_group", lambda group=group: group)
            torch.testing.assert_close(processor._get_logits(hidden, head), hidden @ weight.T)
            assert head.shard_indices.org_vocab_start_index == rank * 64
            assert head.shard_indices.org_vocab_end_index == (rank + 1) * 64


def test_issue26735_tied_head_respects_ambiguous_input_layout(monkeypatch):
    model = SimpleNamespace(
        get_vocab_size=lambda: 128,
        get_inputs_embeds_size=lambda: 16,
        hf_text_config=SimpleNamespace(max_position_embeddings=128),
    )
    _exchange_embedding(monkeypatch, VocabParallelMode.PCP_X_TP, model_config=model)
    layer = AscendVocabParallelEmbedding(128, 16)
    assert layer.parallel_mode is VocabParallelMode.STANDARD
    for bias in (False, True):
        with pytest.raises(ValueError, match="Incompatible tied vocabulary layouts"):
            AscendParallelLMHead(128, 16, prefix="lm_head", bias=bias).tie_weights(layer)


@pytest.mark.parametrize(
    "embed_tp,head_tp,head_rank", [(1, 1, 0), (2, 2, 0), (2, 1, 0), (1, 2, 0), (2, 4, 0), (2, 2, 1)]
)
def test_issue26735_fine_grained_tied_vocab_layout(monkeypatch, embed_tp, head_tp, head_rank):
    from vllm_ascend.ops import vocab_parallel_embedding as ops

    model = SimpleNamespace(
        get_vocab_size=lambda: 128, get_inputs_embeds_size=lambda: 16, hf_text_config=SimpleNamespace()
    )
    _exchange_embedding(monkeypatch, VocabParallelMode.FINE_GRAINED, model_config=model)
    head_group = SimpleNamespace(world_size=head_tp, rank_in_group=head_rank)
    monkeypatch.setattr(ops, "embedding_tp_enable", lambda: embed_tp > 1)
    monkeypatch.setattr(ops, "lmhead_tp_enable", lambda: head_tp > 1)
    monkeypatch.setattr(ops, "get_lmhead_tp_group", lambda: head_group)
    layer = AscendVocabParallelEmbedding(128, 16)
    head = AscendParallelLMHead(128, 16)
    fine, standard = VocabParallelMode.FINE_GRAINED, VocabParallelMode.STANDARD
    assert layer.parallel_mode is (fine if embed_tp > 1 else standard)
    assert head.parallel_mode is (fine if head_tp > 1 else standard)
    assert layer.tp_size == embed_tp
    assert head.tp_size == head_tp
    assert head.token_exchange_group is None
    if embed_tp > 1:
        assert layer.token_exchange_group is ops.get_embed_tp_group()
    if embed_tp != head_tp or head_rank != 0:
        original = head.weight
        with pytest.raises(ValueError, match="Incompatible tied vocabulary layouts"):
            head.tie_weights(layer)
        assert head.weight is original
    else:
        assert head.shard_indices == layer.shard_indices
        head.tie_weights(layer)
        assert head.weight is layer.weight
