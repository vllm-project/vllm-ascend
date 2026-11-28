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


def _exchange_embedding(monkeypatch, mode, tp_rank=0, tp_size=1, exchange_rank=0):
    """Keep real planning, weight loading and lookup; replace only runtime topology."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    tp_group = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_size, unique_name="tp")
    exchange_group = SimpleNamespace(rank_in_group=exchange_rank, world_size=2)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2 if mode is VocabParallelMode.PCP_X_TP else 1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    for name, value in (
        ("get_tp_group", tp_group),
        ("get_pcp_group", exchange_group),
        ("get_embed_tp_group", exchange_group),
        ("get_current_vllm_config", config),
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
                    "vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config",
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
                "vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config",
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
                    "vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config",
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


def _build_sharded_heads(monkeypatch, mode, pcp_size, tp_size, target_vocab, hidden_size, weight, *, fg_world=1):
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size),
        model_config=SimpleNamespace(head_dtype=None),
    )
    inner = fg_world if mode is VocabParallelMode.FINE_GRAINED else pcp_size
    heads = []
    for tp_rank in range(tp_size):
        for inner_rank in range(inner):
            tp_group = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_size)
            inner_group = SimpleNamespace(rank_in_group=inner_rank, world_size=inner, device_group=object())
            for name, value in (
                ("get_tp_group", tp_group),
                ("get_pcp_group", inner_group),
                ("get_lmhead_tp_group", inner_group),
                ("get_current_vllm_config", config),
                ("enable_pcp_embedding_lmhead_weight_sharding", mode is VocabParallelMode.PCP_X_TP),
                ("embedding_tp_enable", False),
                ("lmhead_tp_enable", mode is VocabParallelMode.FINE_GRAINED),
            ):
                monkeypatch.setattr(f"{module}.{name}", lambda value=value: value)
            head = AscendParallelLMHead(
                num_embeddings=target_vocab,
                embedding_dim=hidden_size,
                padding_size=8,
                prefix="lm_head",
                disable_tp=mode is VocabParallelMode.REPLICATED,
            )
            head.weight_loader(head.weight, weight)
            if head.shard_indices.num_org_vocab_padding > 0:
                head.weight.data[-head.shard_indices.num_org_vocab_padding :].fill_(100.0)
            assert head.parallel_mode is mode
            heads.append(head)
    return heads, config


def _shard_topk_summaries(processor, heads, hidden, k, *, return_log_probs):
    lse_list, vals_list, ids_list = [], [], []
    for head in heads:
        logits = head.quant_method.apply(head, hidden, bias=None)
        if return_log_probs:
            if processor.soft_cap is not None:
                logits = torch.tanh(logits / processor.soft_cap) * processor.soft_cap
            if processor.scale != 1.0:
                logits = logits * processor.scale
        shard_indices = head.shard_indices
        valid = min(
            logits.shape[-1] - shard_indices.num_org_vocab_padding,
            processor.org_vocab_size - shard_indices.org_vocab_start_index,
        )
        org_end = getattr(shard_indices, "org_vocab_end_index", None)
        if isinstance(org_end, int) and not isinstance(org_end, bool):
            valid = min(valid, org_end - shard_indices.org_vocab_start_index)
        valid = max(valid, 0)
        valid_logits = logits[..., :valid]
        if valid > 0:
            lse_list.append(torch.logsumexp(valid_logits.float(), dim=-1, keepdim=True))
        else:
            lse_list.append(torch.full((*logits.shape[:-1], 1), -float("inf"), dtype=torch.float32))
        local_k = min(k, logits.shape[-1])
        take_k = min(local_k, valid)
        if take_k > 0:
            vals, ids = torch.topk(valid_logits, take_k, dim=-1)
            ids = ids.to(torch.int64) + shard_indices.org_vocab_start_index
            if take_k < local_k:
                pad_shape = (*logits.shape[:-1], local_k - take_k)
                vals = torch.cat((vals, torch.full(pad_shape, -float("inf"), dtype=vals.dtype)), dim=-1)
                ids = torch.cat((ids, torch.full(pad_shape, -1, dtype=torch.int64)), dim=-1)
        else:
            pad_shape = (*logits.shape[:-1], local_k)
            vals = torch.full(pad_shape, -float("inf"), dtype=logits.dtype)
            ids = torch.full(pad_shape, -1, dtype=torch.int64)
        vals_list.append(vals)
        ids_list.append(ids)
    return lse_list, vals_list, ids_list


@pytest.mark.parametrize(
    "mode,pcp_size,tp_size,scale,soft_cap",
    [
        (VocabParallelMode.REPLICATED, 1, 1, 1.0, None),
        (VocabParallelMode.STANDARD, 1, 1, 1.0, None),
        (VocabParallelMode.STANDARD, 1, 1, 1.25, 2.0),
        (VocabParallelMode.STANDARD, 1, 2, 1.0, None),
        (VocabParallelMode.PCP_X_TP, 2, 1, 1.0, None),
        (VocabParallelMode.PCP_X_TP, 2, 2, 1.0, None),
        (VocabParallelMode.PCP_X_TP, 2, 2, 1.25, 2.0),
    ],
)
@pytest.mark.parametrize("return_log_probs", [False, True])
def test_ascend_logits_processor_get_top_k_tokens_layouts(
    monkeypatch, mode, pcp_size, tp_size, scale, soft_cap, return_log_probs
):
    """Compare get_top_k_tokens with full-vocab TopK/log-softmax across TP, PCP, and PCP x TP."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    target_vocab, selector_vocab, hidden_size, k = 22, 15, 4, 3
    gen = torch.Generator().manual_seed(17)
    hidden = torch.randn(2, hidden_size, generator=gen)
    weight = torch.randn(target_vocab, hidden_size, generator=gen)
    weight[selector_vocab:] = hidden[0] * 50.0
    heads, cfg = _build_sharded_heads(monkeypatch, mode, pcp_size, tp_size, target_vocab, hidden_size, weight)

    with set_current_vllm_config(cfg):
        processor = AscendLogitsProcessor(vocab_size=selector_vocab, scale=scale, soft_cap=soft_cap)
    shard_lse, shard_vals, shard_ids = _shard_topk_summaries(
        processor, heads, hidden, k, return_log_probs=return_log_probs
    )

    full_logits = hidden @ weight[:selector_vocab].T
    if return_log_probs:
        ref = torch.tanh(full_logits / soft_cap) * soft_cap if soft_cap is not None else full_logits
        expected_vals, expected_ids = (ref * scale).float().log_softmax(dim=-1).topk(k, dim=-1)
    else:
        expected_vals, expected_ids = full_logits.topk(k, dim=-1)
        expected_vals = expected_vals.float() * scale
        if soft_cap is not None:
            expected_vals = torch.tanh(expected_vals / soft_cap) * soft_cap

    for tp_rank in range(tp_size):
        for pcp_rank in range(pcp_size):
            shard_idx = tp_rank * pcp_size + pcp_rank
            events: list[str] = []
            width = heads[shard_idx].num_embeddings_per_partition

            def gather_group(tensor, dim, *, kind, tp_r=tp_rank, pcp_r=pcp_rank, s_idx=shard_idx, ev=events, w=width):
                ev.append(kind)
                assert tensor.is_contiguous()
                is_lse = tensor.ndim == 2 and tensor.shape[-1] == (pcp_size if kind == "tp" else 1)
                expected_in = (1 if is_lse else k) * (pcp_size if kind == "tp" else 1)
                assert tensor.shape[dim] == expected_in < w * (pcp_size if kind == "tp" else 1)
                if tensor.ndim == 3:
                    items = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(shard_vals, shard_ids)]
                else:
                    items = shard_lse if is_lse else (shard_ids if tensor.dtype == torch.int64 else shard_vals)
                if kind == "pcp":
                    expected_input = items[s_idx]
                    assert tensor.dtype == expected_input.dtype
                    torch.testing.assert_close(tensor, expected_input, rtol=0, atol=0)
                    slots = list(items[tp_r * pcp_size : (tp_r + 1) * pcp_size])
                    slots[pcp_r] = tensor
                    return torch.cat(slots, dim=dim)
                tp_cols = [torch.cat(items[c * pcp_size : (c + 1) * pcp_size], dim=dim) for c in range(tp_size)]
                expected_input = tp_cols[tp_r]
                assert tensor.dtype == expected_input.dtype
                torch.testing.assert_close(tensor, expected_input, rtol=0, atol=0)
                tp_cols[tp_r] = tensor
                return torch.cat(tp_cols, dim=dim)

            monkeypatch.setattr(
                f"{module}.get_pcp_group",
                lambda g=gather_group: SimpleNamespace(
                    world_size=pcp_size, all_gather=lambda x, dim=-1: g(x, dim, kind="pcp")
                ),
            )
            monkeypatch.setattr(
                f"{module}.get_tp_group",
                lambda g=gather_group: SimpleNamespace(
                    world_size=tp_size, all_gather=lambda x, dim=-1: g(x, dim, kind="tp")
                ),
            )
            ids, vals = processor.get_top_k_tokens(heads[shard_idx], hidden, k, return_log_probs=return_log_probs)
            assert torch.equal(ids, expected_ids) and int(ids.max()) < selector_vocab
            torch.testing.assert_close(vals, expected_vals)
            seq = (["pcp"] if pcp_size > 1 else []) + (["tp"] if tp_size > 1 else [])
            assert events == seq * (2 if return_log_probs else 1)


@pytest.mark.parametrize(
    "dtype,id_offset,return_log_probs,expected_collectives",
    [
        (torch.bfloat16, 0, False, 1),
        (torch.bfloat16, 0, True, 2),
        (torch.float16, 0, False, 1),
        (torch.float64, 0, False, 2),
        (torch.bfloat16, (1 << 24) + 1, False, 2),
    ],
)
def test_ascend_logits_processor_standard_tp_packed_and_fallback(
    monkeypatch, dtype, id_offset, return_log_probs, expected_collectives
):
    """Standard TP>1 uses one packed collective when FP32 preserves scores and IDs, and falls back otherwise."""
    import vllm.model_executor.layers.logits_processor as upstream_lp

    module = "vllm_ascend.ops.vocab_parallel_embedding"
    tp_size, target_vocab, selector_vocab, hidden_size, k = 2, 22, 15, 4, 3
    gen = torch.Generator().manual_seed(37)
    hidden = torch.randn(2, hidden_size, generator=gen).to(dtype)
    weight = torch.randn(target_vocab, hidden_size, generator=gen).to(dtype)
    weight[selector_vocab:] = hidden[0] * 50.0
    heads, cfg = _build_sharded_heads(
        monkeypatch, VocabParallelMode.STANDARD, 1, tp_size, target_vocab, hidden_size, weight
    )
    for head in heads:
        head.weight.data = head.weight.data.to(dtype)
        if id_offset:
            head.num_embeddings_padded += id_offset
            head.shard_indices = SimpleNamespace(
                num_org_vocab_padding=head.shard_indices.num_org_vocab_padding,
                org_vocab_start_index=head.shard_indices.org_vocab_start_index + id_offset,
            )

    with set_current_vllm_config(cfg):
        processor = AscendLogitsProcessor(vocab_size=id_offset + selector_vocab, scale=1.25, soft_cap=2.0)
    shard_lse, shard_vals, shard_ids = _shard_topk_summaries(
        processor, heads, hidden, k, return_log_probs=return_log_probs
    )
    packed = dtype != torch.float64 and id_offset == 0

    full_logits = hidden @ weight[:selector_vocab].T
    if return_log_probs:
        ref = torch.tanh(full_logits / 2.0) * 2.0 * 1.25
        expected_vals, expected_ids = ref.float().log_softmax(dim=-1).topk(k, dim=-1)
    else:
        expected_vals, expected_ids = full_logits.topk(k, dim=-1)
        expected_vals = torch.tanh(expected_vals.float() * 1.25 / 2.0) * 2.0
    expected_ids = expected_ids + id_offset

    for tp_rank in range(tp_size):
        calls: list[tuple[int, int, torch.dtype]] = []

        def tp_all_gather(tensor, dim=-1, tp_r=tp_rank, log=calls):
            log.append((dim, tensor.ndim, tensor.dtype))
            if tensor.ndim == 3:
                items = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(shard_vals, shard_ids)]
            elif tensor.shape[-1] == 1:
                items = shard_lse
            else:
                items = shard_ids if tensor.dtype == torch.int64 else shard_vals
            assert tensor.dtype == items[tp_r].dtype
            torch.testing.assert_close(tensor, items[tp_r], rtol=0, atol=0)
            slots = list(items)
            slots[tp_r] = tensor
            return torch.cat(slots, dim=dim)

        def tp_group_all_gather(x, dim=-1, fn=tp_all_gather):
            assert x.is_contiguous()
            return fn(x, dim)

        monkeypatch.setattr(
            f"{module}.get_tp_group",
            lambda fn=tp_group_all_gather: SimpleNamespace(world_size=tp_size, all_gather=fn),
        )
        monkeypatch.setattr(upstream_lp, "tensor_model_parallel_all_gather", tp_all_gather)
        ids, vals = processor.get_top_k_tokens(heads[tp_rank], hidden, k, return_log_probs=return_log_probs)
        assert torch.equal(ids, expected_ids) and int(ids.max()) < id_offset + selector_vocab
        torch.testing.assert_close(vals, expected_vals)
        assert len(calls) == expected_collectives
        if packed:
            assert (-2, 3, torch.float32) in calls


@pytest.mark.parametrize("tp_world", [1, 2])
def test_ascend_logits_processor_get_top_k_tokens_fine_grained_log_probs(monkeypatch, tp_world):
    """Fine-grained LM-head TP (pure DP and composed TP) matches full-vocab log-softmax."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    fg_world, rows_per_rank, target_vocab, selector_vocab, hidden_size, k = 2, 2, 20, 13, 4, 3
    gen = torch.Generator().manual_seed(29)
    hidden = torch.randn(fg_world, rows_per_rank, hidden_size, generator=gen)
    all_hidden = hidden.flatten(0, 1)
    weight = torch.randn(target_vocab, hidden_size, generator=gen)
    weight[selector_vocab:] = all_hidden[0] * 50.0
    heads, cfg = _build_sharded_heads(
        monkeypatch, VocabParallelMode.FINE_GRAINED, 1, tp_world, target_vocab, hidden_size, weight, fg_world=fg_world
    )
    with set_current_vllm_config(cfg):
        processor = AscendLogitsProcessor(vocab_size=selector_vocab, scale=1.25, soft_cap=2.0)
        bad_processor = AscendLogitsProcessor(vocab_size=selector_vocab, scale=0.0)
    shard_lse, shard_vals, shard_ids = _shard_topk_summaries(processor, heads, all_hidden, k, return_log_probs=True)

    full_ref = (torch.tanh((all_hidden @ weight[:selector_vocab].T) / 2.0) * 2.0 * 1.25).float().log_softmax(-1)
    all_pairs_3d = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(shard_vals, shard_ids)]
    all_pairs_flat = [pairs.flatten(1) for pairs in all_pairs_3d]
    for tp_rank in range(tp_world):
        for fg_rank in range(fg_world):
            head = heads[tp_rank * fg_world + fg_rank]
            rows = slice(fg_rank * rows_per_rank, (fg_rank + 1) * rows_per_rank)

            def gather_hidden(x, dim=0, fg_r=fg_rank):
                assert dim == 0
                torch.testing.assert_close(x, hidden[fg_r], rtol=0, atol=0)
                parts = [hidden[r] for r in range(fg_world)]
                parts[fg_r] = x
                return torch.cat(parts, dim=0)

            group = SimpleNamespace(world_size=fg_world, device_group=object(), all_gather=gather_hidden)

            def all_to_all(output, input_, *, group, tp_r=tp_rank, fg_r=fg_rank, row_slice=rows):
                col = slice(tp_r * fg_world, (tp_r + 1) * fg_world)
                col_items = shard_lse[col] if input_.shape[-1] == 1 else all_pairs_flat[col]
                expected_in = col_items[fg_r].view(fg_world, rows_per_rank, -1)
                assert input_.dtype == expected_in.dtype
                torch.testing.assert_close(input_, expected_in, rtol=0, atol=0)
                for src in range(fg_world):
                    output[src].copy_(input_[fg_r] if src == fg_r else col_items[src][row_slice])

            if tp_world > 1:

                def tp_gather(t, dim=-1, tp_r=tp_rank, row_slice=rows):
                    assert t.is_contiguous()
                    if t.ndim == 3:
                        cols = [
                            torch.cat(all_pairs_3d[c * fg_world : (c + 1) * fg_world], dim=-2)[row_slice]
                            for c in range(tp_world)
                        ]
                    else:
                        cols = [
                            torch.cat(shard_lse[c * fg_world : (c + 1) * fg_world], dim=-1)[row_slice]
                            for c in range(tp_world)
                        ]
                    assert t.dtype == cols[tp_r].dtype
                    torch.testing.assert_close(t, cols[tp_r], rtol=0, atol=0)
                    cols[tp_r] = t
                    return torch.cat(cols, dim=dim)

                head.output_gather_group = SimpleNamespace(world_size=tp_world, all_gather=tp_gather)
            monkeypatch.setattr(f"{module}.get_lmhead_tp_group", lambda grp=group: grp)
            monkeypatch.setattr(f"{module}.dist.all_to_all_single", all_to_all)
            ids, vals = processor.get_top_k_tokens(head, hidden[fg_rank], k, return_log_probs=True)
            expected_vals, expected_ids = full_ref[rows].topk(k, dim=-1)
            assert torch.equal(ids, expected_ids) and int(ids.max()) < selector_vocab
            torch.testing.assert_close(vals, expected_vals)

    with pytest.raises(ValueError, match="non-positive logit scaling factors"):
        bad_processor.get_top_k_tokens(heads[0], hidden[0], k)


@pytest.mark.parametrize("leading_shape", [(), (2, 3)])
@pytest.mark.parametrize("parallel_mode_override", [VocabParallelMode.STANDARD, None])
def test_ascend_logits_processor_get_top_k_tokens_non_2d_and_mode_validation(
    monkeypatch, leading_shape, parallel_mode_override
):
    """Non-2D hidden_states (1D and 3D) gather along the shard axis, parallel_mode=None maps to STANDARD."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    tp_size, target_vocab, selector_vocab, hidden_size, k = 2, 22, 15, 4, 3
    gen = torch.Generator().manual_seed(53)
    hidden = torch.randn(*leading_shape, hidden_size, generator=gen)
    flat_hidden = hidden.reshape(-1, hidden_size)
    weight = torch.randn(target_vocab, hidden_size, generator=gen)
    weight[selector_vocab:] = flat_hidden[0] * 50.0
    heads, cfg = _build_sharded_heads(
        monkeypatch, VocabParallelMode.STANDARD, 1, tp_size, target_vocab, hidden_size, weight
    )
    shard1_start = heads[1].shard_indices.org_vocab_start_index
    # Bias shard 1 moderately so at least one shard-1 token wins without saturating tanh(x / 2.0).
    weight[shard1_start:selector_vocab] += flat_hidden[0] * 1.5
    for head in heads:
        head.weight_loader(head.weight, weight)
        if head.shard_indices.num_org_vocab_padding > 0:
            head.weight.data[-head.shard_indices.num_org_vocab_padding :].fill_(100.0)
        head.parallel_mode = parallel_mode_override

    with set_current_vllm_config(cfg):
        processor = AscendLogitsProcessor(vocab_size=selector_vocab, scale=1.25, soft_cap=2.0)
    shard_lse, shard_vals, shard_ids = _shard_topk_summaries(processor, heads, flat_hidden, k, return_log_probs=True)

    full_logits = flat_hidden @ weight[:selector_vocab].T
    ref_vals, ref_ids = (torch.tanh(full_logits / 2.0) * 2.0 * 1.25).float().log_softmax(dim=-1).topk(k, dim=-1)
    assert bool(((ref_ids >= shard1_start) & (ref_ids < selector_vocab)).any())
    expected_ids = ref_ids.reshape(*leading_shape, k)
    expected_vals = ref_vals.reshape(*leading_shape, k)

    for tp_rank in range(tp_size):

        def tp_all_gather(tensor, dim=-1, tp_r=tp_rank):
            assert tensor.is_contiguous()
            if tensor.ndim == 3:
                assert dim == -2
                items = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(shard_vals, shard_ids)]
            else:
                assert tensor.ndim == 2 and dim == -1
                items = shard_lse
            slots = list(items)
            slots[tp_r] = tensor
            return torch.cat(slots, dim=dim)

        monkeypatch.setattr(
            f"{module}.get_tp_group",
            lambda fn=tp_all_gather: SimpleNamespace(world_size=tp_size, all_gather=fn),
        )
        ids, vals = processor.get_top_k_tokens(heads[tp_rank], hidden, k, return_log_probs=True)
        assert ids.shape == (*leading_shape, k) and vals.shape == (*leading_shape, k)
        assert torch.equal(ids, expected_ids) and int(ids.max()) < selector_vocab
        torch.testing.assert_close(vals, expected_vals)

    bad_head = SimpleNamespace(parallel_mode="invalid_mode", tp_size=2)
    with pytest.raises(ValueError, match="Unsupported vocabulary parallel mode"):
        processor.get_top_k_tokens(bad_head, hidden, k)


def test_ascend_logits_processor_get_top_k_tokens_k_bounds_all_neg_inf_and_added_vocab(monkeypatch):
    """Validate k range, k > local_vocab merging, all--inf tie safety, and added-vocab exclusion."""
    module = "vllm_ascend.ops.vocab_parallel_embedding"
    hidden_size = 4
    gen = torch.Generator().manual_seed(71)
    hidden = torch.randn(2, hidden_size, generator=gen)

    # 1. Single-shard (TP=1): invalid k (<=0, bool, >effective_vocab even when <=padded) fails fast,
    #    and all--inf valid logits never select masked/padded IDs.
    weight_tp1 = torch.randn(5, hidden_size, generator=gen)
    heads_tp1, cfg_tp1 = _build_sharded_heads(
        monkeypatch, VocabParallelMode.STANDARD, 1, 1, target_vocab=5, hidden_size=hidden_size, weight=weight_tp1
    )
    assert heads_tp1[0].num_embeddings_padded == 8
    with set_current_vllm_config(cfg_tp1):
        proc_tp1 = AscendLogitsProcessor(vocab_size=3, scale=1.25, soft_cap=2.0)
    for bad_k in (0, -1, True, 4):
        with pytest.raises(ValueError, match="k must be an integer in"):
            proc_tp1.get_top_k_tokens(heads_tp1[0], hidden, bad_k)

    neg_inf_logits = torch.full((2, heads_tp1[0].num_embeddings_padded), -float("inf"))
    monkeypatch.setattr(proc_tp1, "_apply_head", lambda *args, **kwargs: neg_inf_logits.clone())
    ids_tp1, vals_tp1 = proc_tp1.get_top_k_tokens(heads_tp1[0], hidden, 3)
    assert int(ids_tp1.min()) >= 0 and int(ids_tp1.max()) < 3 and ids_tp1.shape == (2, 3)
    assert torch.isfinite(vals_tp1).all()

    # 2. Multi-shard (TP=2): k > local_vocab (10 > 8 and full-vocab k=16 == gathered width)
    #    merges across shards via local_k = min(k, shard_width), and all--inf stays in-vocab.
    weight_tp2 = torch.randn(16, hidden_size, generator=gen)
    heads_tp2, cfg_tp2 = _build_sharded_heads(
        monkeypatch, VocabParallelMode.STANDARD, 1, 2, target_vocab=16, hidden_size=hidden_size, weight=weight_tp2
    )
    assert heads_tp2[0].num_embeddings_per_partition == 8
    with set_current_vllm_config(cfg_tp2):
        proc_tp2 = AscendLogitsProcessor(vocab_size=14, scale=1.0, soft_cap=None)
        proc_full = AscendLogitsProcessor(vocab_size=16, scale=1.0, soft_cap=None)
    for bad_k in (0, -2, False, 15):
        with pytest.raises(ValueError, match="k must be an integer in"):
            proc_tp2.get_top_k_tokens(heads_tp2[0], hidden, bad_k)

    for proc, eff_vocab, k in ((proc_tp2, 14, 10), (proc_full, 16, 16)):
        _, shard_vals, shard_ids = _shard_topk_summaries(proc, heads_tp2, hidden, k, return_log_probs=False)
        ref_vals, ref_ids = (hidden @ weight_tp2[:eff_vocab].T).topk(k, dim=-1)
        for tp_rank in range(2):

            def tp_gather(tensor, dim=-1, tp_r=tp_rank, sv=shard_vals, si=shard_ids):
                items = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(sv, si)]
                slots = list(items)
                slots[tp_r] = tensor
                return torch.cat(slots, dim=dim)

            monkeypatch.setattr(
                f"{module}.get_tp_group",
                lambda fn=tp_gather: SimpleNamespace(world_size=2, all_gather=fn),
            )
            ids, vals = proc.get_top_k_tokens(heads_tp2[tp_rank], hidden, k)
            assert torch.equal(ids, ref_ids) and int(ids.max()) < eff_vocab
            torch.testing.assert_close(vals, ref_vals.float())

    # All--inf across shards when shard 1 is completely outside org_vocab_size (selector_vocab=6 < 8).
    with set_current_vllm_config(cfg_tp2):
        proc_narrow = AscendLogitsProcessor(vocab_size=6)
    monkeypatch.setattr(proc_narrow, "_apply_head", lambda *args, **kwargs: torch.full((2, 8), -float("inf")))
    all_inf_vals = [torch.full((2, 4), -float("inf")), torch.full((2, 4), -float("inf"))]
    all_inf_ids = [torch.arange(4, dtype=torch.int64).expand(2, 4), torch.full((2, 4), -1, dtype=torch.int64)]
    for tp_rank in range(2):

        def tp_gather_inf(tensor, dim=-1, tp_r=tp_rank):
            items = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(all_inf_vals, all_inf_ids)]
            slots = list(items)
            slots[tp_r] = tensor
            return torch.cat(slots, dim=dim)

        monkeypatch.setattr(
            f"{module}.get_tp_group",
            lambda fn=tp_gather_inf: SimpleNamespace(world_size=2, all_gather=fn),
        )
        ids_inf, vals_inf = proc_narrow.get_top_k_tokens(heads_tp2[tp_rank], hidden, 4)
        assert int(ids_inf.min()) >= 0 and int(ids_inf.max()) < 6
        assert torch.isneginf(vals_inf).all()

    # 3. Added vocabulary columns on intermediate/trailing shards are excluded from original-vocab TopK.
    org_vocab, total_vocab, tp_size = 40, 50, 4
    weight_added = torch.randn(org_vocab, hidden_size, generator=gen)
    added_heads = []
    cfg_added = SimpleNamespace(
        model_config=SimpleNamespace(head_dtype=None),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size, data_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    for tp_rank in range(tp_size):
        tp_group = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_size)
        pcp_group = SimpleNamespace(rank_in_group=0, world_size=1, device_group=object())
        for name, value in (
            ("get_tp_group", tp_group),
            ("get_pcp_group", pcp_group),
            ("get_lmhead_tp_group", pcp_group),
            ("get_current_vllm_config", cfg_added),
            ("enable_pcp_embedding_lmhead_weight_sharding", False),
            ("embedding_tp_enable", False),
            ("lmhead_tp_enable", False),
        ):
            monkeypatch.setattr(f"{module}.{name}", lambda value=value: value)
        head = AscendParallelLMHead(
            num_embeddings=total_vocab,
            embedding_dim=hidden_size,
            org_num_embeddings=org_vocab,
            padding_size=8,
            prefix="lm_head",
        )
        head.weight_loader(head.weight, weight_added)
        if head.num_org_embeddings_per_partition < head.num_embeddings_per_partition:
            head.weight.data[head.num_org_embeddings_per_partition :] = hidden[0] * 50.0
        added_heads.append(head)
    with set_current_vllm_config(cfg_added):
        proc_added = AscendLogitsProcessor(vocab_size=total_vocab)
    _, added_vals, added_ids = _shard_topk_summaries(proc_added, added_heads, hidden, 5, return_log_probs=False)
    ref_added_vals, ref_added_ids = (hidden @ weight_added.T).topk(5, dim=-1)
    for tp_rank in range(tp_size):

        def tp_gather_added(tensor, dim=-1, tp_r=tp_rank):
            items = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(added_vals, added_ids)]
            slots = list(items)
            slots[tp_r] = tensor
            return torch.cat(slots, dim=dim)

        monkeypatch.setattr(
            f"{module}.get_tp_group",
            lambda fn=tp_gather_added: SimpleNamespace(world_size=tp_size, all_gather=fn),
        )
        ids_a, vals_a = proc_added.get_top_k_tokens(added_heads[tp_rank], hidden, 5)
        assert torch.equal(ids_a, ref_added_ids) and int(ids_a.max()) < org_vocab
        torch.testing.assert_close(vals_a, ref_added_vals.float())
