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
import torch.nn.functional as F
from torch._dynamo.backends.common import aot_autograd
from vllm.config.vllm import set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.distributed import parallel_state
from vllm_ascend.ops.triton.vocab_parallel_embedding import (
    _ascend_fused_vocab_parallel_embedding,
    _ascend_fused_vocab_parallel_embedding_fake,
    _get_triton_device_properties,
    _is_npu_tensor_pair,
    _query_triton_device_properties,
    _select_block_h,
)
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    AscendParallelLMHead,
    AscendUnquantizedEmbeddingMethod,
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


def test_fused_vpe_fake_and_empty_inputs():
    weight = torch.empty((16, 32), dtype=torch.bfloat16)
    empty_in = torch.empty((0,), dtype=torch.int64)
    out = _ascend_fused_vocab_parallel_embedding(empty_in, weight, 0, 16, 0, 16, 16)
    assert out.shape == (0, 32)
    assert out.dtype == torch.bfloat16

    empty_h_weight = torch.empty((16, 0), dtype=torch.bfloat16)
    out_h0 = _ascend_fused_vocab_parallel_embedding(torch.tensor([0, 1]), empty_h_weight, 0, 16, 0, 16, 16)
    assert out_h0.shape == (2, 0)

    empty_shard_weight = torch.empty((0, 32), dtype=torch.bfloat16)
    out_v0 = _ascend_fused_vocab_parallel_embedding(torch.tensor([0, 1]), empty_shard_weight, 0, 0, 0, 0, 0)
    assert out_v0.shape == (2, 32)
    assert torch.equal(out_v0, torch.zeros((2, 32), dtype=torch.bfloat16))

    fake_out = _ascend_fused_vocab_parallel_embedding_fake(
        torch.empty((2, 3), dtype=torch.int32), weight, 0, 16, 0, 16, 16
    )
    assert fake_out.shape == (2, 3, 32)
    assert fake_out.dtype == torch.bfloat16


def test_fused_vpe_falls_back_to_pytorch_before_allocating_output(monkeypatch):
    module = "vllm_ascend.ops.triton.vocab_parallel_embedding"
    monkeypatch.setattr(f"{module}.HAS_TRITON", True)
    monkeypatch.setattr(f"{module}._is_npu_tensor_pair", lambda _i, _w: True)
    monkeypatch.setattr(f"{module}._get_triton_device_properties", lambda _dev: (40, 192 * 1024))
    format_calls = 0

    def spy_internal_format(_w):
        nonlocal format_calls
        format_calls += 1
        return True

    monkeypatch.setattr(f"{module}.is_internal_npu_format", spy_internal_format)

    orig_new_empty = torch.Tensor.new_empty
    new_empty_calls = 0

    def spy_new_empty(self, *args, **kwargs):
        nonlocal new_empty_calls
        new_empty_calls += 1
        return orig_new_empty(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_empty", spy_new_empty)

    weight = torch.arange(12, dtype=torch.float32).view(4, 3)
    input_ids = torch.tensor([-1, 10, 11, 20, 21, 99], dtype=torch.int64)
    out = _ascend_fused_vocab_parallel_embedding(
        input_ids,
        weight,
        org_vocab_start_index=10,
        org_vocab_end_index=12,
        num_org_vocab_padding=0,
        added_vocab_start_index=20,
        added_vocab_end_index=22,
    )
    assert format_calls == 1
    assert new_empty_calls == 0
    expected = torch.stack(
        [
            torch.zeros(3),
            weight[0],
            weight[1],
            weight[2],
            weight[3],
            torch.zeros(3),
        ]
    )
    assert torch.equal(out, expected)


def test_vpe_device_properties_init_and_failure_fallback(monkeypatch):
    module = "vllm_ascend.ops.triton.vocab_parallel_embedding"
    _query_triton_device_properties.cache_clear()
    queried_indices: list[int] = []

    props_by_device = {
        0: {"num_vectorcore": 40, "max_shared_mem": 1},  # sentinel UB -> DEFAULT_UB_SIZE_BYTES (192 KB)
        1: {"num_vectorcore": 48, "ub_size": 256 * 1024},
    }

    def fake_get_props(device_index: int):
        queried_indices.append(device_index)
        return props_by_device[device_index]

    monkeypatch.setattr(f"{module}._get_triton_device_properties_dict", fake_get_props)
    dev0 = SimpleNamespace(type="npu", index=0)
    dev1 = SimpleNamespace(type="npu", index=1)
    dev_unindexed = SimpleNamespace(type="npu", index=None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 1), raising=False)
    try:
        assert _get_triton_device_properties(dev0) == (40, 192 * 1024)
        assert _get_triton_device_properties(dev1) == (48, 256 * 1024)
        # Subsequent queries hit the per-device cache without re-querying or mixing devices.
        assert _get_triton_device_properties(dev0) == (40, 192 * 1024)
        assert _get_triton_device_properties(dev_unindexed) == (48, 256 * 1024)
        assert queried_indices == [0, 1]
    finally:
        _query_triton_device_properties.cache_clear()

    # Failed device query must return None (not cached) and fall back cleanly before output allocation.
    fail_calls = 0

    def fail_get_props(_device_index: int):
        nonlocal fail_calls
        fail_calls += 1
        raise RuntimeError("device query failed")

    orig_new_empty = torch.Tensor.new_empty
    new_empty_calls = 0

    def spy_new_empty(self, *args, **kwargs):
        nonlocal new_empty_calls
        new_empty_calls += 1
        return orig_new_empty(self, *args, **kwargs)

    monkeypatch.setattr(f"{module}._get_triton_device_properties_dict", fail_get_props)
    monkeypatch.setattr(f"{module}.HAS_TRITON", True)
    monkeypatch.setattr(f"{module}._is_npu_tensor_pair", lambda _i, _w: True)
    monkeypatch.setattr(f"{module}.is_internal_npu_format", lambda _w: False)
    monkeypatch.setattr(torch.Tensor, "new_empty", spy_new_empty)
    try:
        assert _get_triton_device_properties(dev0) is None
        weight = torch.arange(6, dtype=torch.float32).view(2, 3)
        out = _ascend_fused_vocab_parallel_embedding(
            torch.tensor([0, 1, 5], dtype=torch.int64),
            weight,
            org_vocab_start_index=0,
            org_vocab_end_index=2,
            num_org_vocab_padding=0,
            added_vocab_start_index=2,
            added_vocab_end_index=2,
        )
        assert fail_calls == 2
        assert new_empty_calls == 0
        assert torch.equal(out, torch.stack([weight[0], weight[1], torch.zeros(3)]))
    finally:
        _query_triton_device_properties.cache_clear()


def test_fused_vpe_non_npu_and_device_mismatch_fallback(monkeypatch):
    """Non-NPU and cross-device tensors fall back before NPU format/device queries and allocation."""
    cpu_t = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    npu0_a = SimpleNamespace(device=SimpleNamespace(type="npu", index=0))
    npu0_b = SimpleNamespace(device=SimpleNamespace(type="npu", index=0))
    npu1 = SimpleNamespace(device=SimpleNamespace(type="npu", index=1))
    assert not _is_npu_tensor_pair(cpu_t, cpu_t)
    assert not _is_npu_tensor_pair(cpu_t, npu0_a)
    assert not _is_npu_tensor_pair(npu0_a, npu1)
    assert _is_npu_tensor_pair(npu0_a, npu0_b)

    module = "vllm_ascend.ops.triton.vocab_parallel_embedding"
    monkeypatch.setattr(f"{module}.HAS_TRITON", True)
    format_calls = 0
    prop_calls = 0

    def spy_format(_w):
        nonlocal format_calls
        format_calls += 1
        return False

    def spy_props(_dev):
        nonlocal prop_calls
        prop_calls += 1
        return (40, 192 * 1024)

    orig_new_empty = torch.Tensor.new_empty
    new_empty_calls = 0

    def spy_new_empty(self, *args, **kwargs):
        nonlocal new_empty_calls
        new_empty_calls += 1
        return orig_new_empty(self, *args, **kwargs)

    monkeypatch.setattr(f"{module}.is_internal_npu_format", spy_format)
    monkeypatch.setattr(f"{module}._get_triton_device_properties", spy_props)
    monkeypatch.setattr(torch.Tensor, "new_empty", spy_new_empty)

    weight = torch.arange(6, dtype=torch.float32).view(2, 3)
    input_ids = torch.tensor([-1, 0, 1, 4], dtype=torch.int64)
    out = _ascend_fused_vocab_parallel_embedding(
        input_ids,
        weight,
        org_vocab_start_index=0,
        org_vocab_end_index=2,
        num_org_vocab_padding=0,
        added_vocab_start_index=2,
        added_vocab_end_index=2,
    )
    assert format_calls == 0
    assert prop_calls == 0
    assert new_empty_calls == 0
    assert torch.equal(out, torch.stack([torch.zeros(3), weight[0], weight[1], torch.zeros(3)]))


@pytest.mark.parametrize(
    ("hidden_size", "ub_size_bytes", "expected_block_h"),
    [
        (64, 192 * 1024, 128),
        (128, 192 * 1024, 128),
        (256, 192 * 1024, 256),
        (300, 192 * 1024, 512),
        (512, 192 * 1024, 512),
        (768, 192 * 1024, 1024),
        (1024, 192 * 1024, 1024),
        (1536, 192 * 1024, 2048),
        (2560, 192 * 1024, 4096),
        (4096, 192 * 1024, 4096),
        (7168, 192 * 1024, 8192),
        (12288, 192 * 1024, 8192),
        (7168, 128 * 1024, 4096),
    ],
)
def test_select_block_h_policy(hidden_size, ub_size_bytes, expected_block_h):
    assert _select_block_h(hidden_size, ub_size_bytes) == expected_block_h


def test_standard_forward_compile_fullgraph_with_tp_reduction(monkeypatch):
    """Verify AscendVocabParallelEmbedding.forward compiles fullgraph with TP all_reduce."""
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    vpe_mod = "vllm_ascend.ops.vocab_parallel_embedding"
    group_name = "ut_standard_vpe_tp2"

    tp0 = SimpleNamespace(rank_in_group=0, world_size=2, unique_name=group_name)
    tp1 = SimpleNamespace(rank_in_group=1, world_size=2, unique_name=group_name)
    monkeypatch.setattr(f"{vpe_mod}.enable_pcp_embedding_lmhead_weight_sharding", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.embedding_tp_enable", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.lmhead_tp_enable", lambda: False)

    full_weight = torch.arange(32, dtype=torch.float32).reshape(16, 2) + 1.0
    monkeypatch.setattr(f"{vpe_mod}.get_tp_group", lambda: tp0)
    layer0 = AscendVocabParallelEmbedding(16, 2, params_dtype=torch.float32, padding_size=4, prefix="model.embed")
    layer0.weight_loader(layer0.weight, full_weight)

    monkeypatch.setattr(f"{vpe_mod}.get_tp_group", lambda: tp1)
    layer1 = AscendVocabParallelEmbedding(16, 2, params_dtype=torch.float32, padding_size=4, prefix="model.embed")
    layer1.weight_loader(layer1.weight, full_weight)
    layer1.output_reduce_group = SimpleNamespace(rank_in_group=1, world_size=1, unique_name="noop")

    peer_output: torch.Tensor | None = None
    all_reduce_calls = 0

    def fake_all_reduce(tensor: torch.Tensor, name: str) -> torch.Tensor:
        nonlocal all_reduce_calls
        assert name == group_name
        all_reduce_calls += 1
        assert peer_output is not None
        return tensor + peer_output

    monkeypatch.setattr(torch.ops.vllm, "all_reduce", fake_all_reduce)

    graphs = []

    def _compiler(gm, _inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(layer0.forward, backend=aot_autograd(fw_compiler=_compiler), fullgraph=True, dynamic=True)
    try:
        for raw_ids in ([0, 15], [3, 7, 8, 12], [1, 9, 14]):
            ids = torch.tensor(raw_ids, dtype=torch.int64)
            peer_output = layer1.forward(ids)
            out = compiled(ids)
            assert torch.equal(out, F.embedding(ids, full_weight))
        assert all_reduce_calls == 3
        assert graphs
        for gm in graphs:
            targets = [str(node.target) for node in gm.graph.nodes]
            assert any("aten.embedding" in t for t in targets), targets
            assert any("aten.add" in t for t in targets), targets
            assert not any("ascend_fused_vocab_parallel_embedding" in t for t in targets), targets
    finally:
        torch._dynamo.reset()


def test_tp2_asymmetric_base_added_vocab_boundary_single_rank_added(monkeypatch):
    """Verify base/added boundary when only rank 0 owns added tokens and rank 1 has none."""
    vpe_mod = "vllm_ascend.ops.vocab_parallel_embedding"
    org_vocab_size = 1010
    num_embeddings = 1026
    padding_size = 64
    embedding_dim = 16
    poison_value = 77.0

    tp0 = SimpleNamespace(rank_in_group=0, world_size=2, unique_name="ut_asym_tp2")
    tp1 = SimpleNamespace(rank_in_group=1, world_size=2, unique_name="ut_asym_tp2")
    monkeypatch.setattr(f"{vpe_mod}.enable_pcp_embedding_lmhead_weight_sharding", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.embedding_tp_enable", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.lmhead_tp_enable", lambda: False)

    gen = torch.Generator().manual_seed(2026)
    full_weight = torch.randn((num_embeddings, embedding_dim), generator=gen, dtype=torch.float32)

    def _make_rank(tp_group: SimpleNamespace) -> AscendVocabParallelEmbedding:
        monkeypatch.setattr(f"{vpe_mod}.get_tp_group", lambda tp_group=tp_group: tp_group)
        layer = AscendVocabParallelEmbedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            params_dtype=torch.float32,
            org_num_embeddings=org_vocab_size,
            padding_size=padding_size,
            prefix="model.embed_tokens",
        )
        layer.weight_loader(layer.weight, full_weight[:org_vocab_size])
        si = layer.shard_indices
        org_count = si.org_vocab_end_index - si.org_vocab_start_index
        added_count = si.added_vocab_end_index - si.added_vocab_start_index
        layer.weight.data[org_count:].fill_(poison_value)
        local_added_offset = org_count + si.num_org_vocab_padding
        if added_count > 0:
            layer.weight.data[local_added_offset : local_added_offset + added_count].copy_(
                full_weight[si.added_vocab_start_index : si.added_vocab_end_index]
            )
        if si.num_org_vocab_padding > 0:
            org_pad = layer.weight.data[org_count:local_added_offset]
            assert torch.equal(org_pad, torch.full_like(org_pad, poison_value))
        added_pad_start = local_added_offset + added_count
        if added_pad_start < layer.weight.shape[0]:
            added_pad = layer.weight.data[added_pad_start:]
            assert torch.equal(added_pad, torch.full_like(added_pad, poison_value))
        return layer

    layer0 = _make_rank(tp0)
    layer1 = _make_rank(tp1)

    # Rank 0 owns all added tokens [1010, 1026); rank 1 has no added vocabulary [1026, 1026).
    assert (layer0.shard_indices.added_vocab_start_index, layer0.shard_indices.added_vocab_end_index) == (1010, 1026)
    assert (layer1.shard_indices.added_vocab_start_index, layer1.shard_indices.added_vocab_end_index) == (1026, 1026)
    assert layer1.shard_indices.num_org_vocab_padding == 14

    boundary_ids = torch.tensor(
        [-1, 0, 511, 512, 1008, 1009, 1010, 1011, 1024, 1025, 1026, 1088],
        dtype=torch.int64,
    )
    local0 = _ascend_fused_vocab_parallel_embedding(
        boundary_ids,
        layer0.weight,
        layer0.shard_indices.org_vocab_start_index,
        layer0.shard_indices.org_vocab_end_index,
        layer0.shard_indices.num_org_vocab_padding,
        layer0.shard_indices.added_vocab_start_index,
        layer0.shard_indices.added_vocab_end_index,
    )
    local1 = _ascend_fused_vocab_parallel_embedding(
        boundary_ids,
        layer1.weight,
        layer1.shard_indices.org_vocab_start_index,
        layer1.shard_indices.org_vocab_end_index,
        layer1.shard_indices.num_org_vocab_padding,
        layer1.shard_indices.added_vocab_start_index,
        layer1.shard_indices.added_vocab_end_index,
    )

    # Rank 1 (no added vocab) must emit exact zeros for all added-vocab tokens and OOB IDs.
    added_mask = (boundary_ids >= org_vocab_size) & (boundary_ids < num_embeddings)
    assert torch.equal(local1[added_mask], torch.zeros_like(local1[added_mask]))
    oob_mask = (boundary_ids < 0) | (boundary_ids >= num_embeddings)
    assert torch.equal(local0[oob_mask], torch.zeros_like(local0[oob_mask]))
    assert torch.equal(local1[oob_mask], torch.zeros_like(local1[oob_mask]))

    # Simulated all-reduce sum across ranks must match full-table lookup on both sides of 1009/1010.
    in_bounds = (boundary_ids >= 0) & (boundary_ids < num_embeddings)
    safe_ids = torch.where(in_bounds, boundary_ids, torch.zeros_like(boundary_ids))
    expected = F.embedding(safe_ids, full_weight).masked_fill((~in_bounds).unsqueeze(-1), 0)
    assert torch.equal(local0 + local1, expected)


def test_quant_method_capability_dispatch_and_overrides(monkeypatch):
    """Verify explicit capability dispatch on AscendUnquantizedEmbeddingMethod."""
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    vpe_mod = "vllm_ascend.ops.vocab_parallel_embedding"
    tp_group = SimpleNamespace(rank_in_group=0, world_size=2, unique_name="ut_cap_tp2")
    monkeypatch.setattr(f"{vpe_mod}.get_tp_group", lambda: tp_group)
    monkeypatch.setattr(f"{vpe_mod}.enable_pcp_embedding_lmhead_weight_sharding", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.embedding_tp_enable", lambda: False)
    monkeypatch.setattr(f"{vpe_mod}.lmhead_tp_enable", lambda: False)

    # 1. Default unquantized layer and quant_config returning plain UnquantizedEmbeddingMethod
    #    both adopt AscendUnquantizedEmbeddingMethod.
    default_layer = AscendVocabParallelEmbedding(16, 4, padding_size=4, prefix="model.embed")
    assert isinstance(default_layer.quant_method, AscendUnquantizedEmbeddingMethod)

    unquant_cfg = SimpleNamespace(get_quant_method=lambda _layer, prefix="": UnquantizedEmbeddingMethod())
    cfg_layer = AscendVocabParallelEmbedding(16, 4, padding_size=4, quant_config=unquant_cfg, prefix="model.embed")
    assert isinstance(cfg_layer.quant_method, AscendUnquantizedEmbeddingMethod)

    # 2. Custom UnquantizedEmbeddingMethod subclass and explicit quant_method kwargs are preserved.
    class CustomEmbeddingMethod(UnquantizedEmbeddingMethod):
        pass

    custom_cfg = SimpleNamespace(get_quant_method=lambda _layer, prefix="": CustomEmbeddingMethod())
    custom_cfg_layer = AscendVocabParallelEmbedding(
        16, 4, padding_size=4, quant_config=custom_cfg, prefix="model.embed"
    )
    assert type(custom_cfg_layer.quant_method) is CustomEmbeddingMethod

    explicit_qm = UnquantizedEmbeddingMethod()
    explicit_layer = AscendVocabParallelEmbedding(16, 4, padding_size=4, quant_method=explicit_qm, prefix="model.embed")
    assert explicit_layer.quant_method is explicit_qm

    # 3. Verify capability checks on AscendUnquantizedEmbeddingMethod.
    method = AscendUnquantizedEmbeddingMethod()
    monkeypatch.setattr(f"{vpe_mod}.HAS_TRITON", True)
    monkeypatch.setattr(f"{vpe_mod}.get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _cap: False))

    npu_dev = SimpleNamespace(type="npu", index=0)
    other_npu_dev = SimpleNamespace(type="npu", index=1)
    cpu_dev = SimpleNamespace(type="cpu", index=None)
    fake_weight = SimpleNamespace(device=npu_dev, ndim=2, is_contiguous=lambda: True, dtype=torch.bfloat16)
    fake_layer = SimpleNamespace(tp_size=2, weight=fake_weight)
    fake_input = SimpleNamespace(device=npu_dev, dtype=torch.int64)

    assert method.supports_fused_vocab_parallel_embedding(fake_layer, fake_input)
    assert not method.supports_fused_vocab_parallel_embedding(
        SimpleNamespace(tp_size=1, weight=fake_weight), fake_input
    )
    assert not method.supports_fused_vocab_parallel_embedding(
        fake_layer, SimpleNamespace(device=cpu_dev, dtype=torch.int64)
    )
    assert not method.supports_fused_vocab_parallel_embedding(
        fake_layer, SimpleNamespace(device=other_npu_dev, dtype=torch.int64)
    )
    assert not method.supports_fused_vocab_parallel_embedding(
        fake_layer, SimpleNamespace(device=npu_dev, dtype=torch.int16)
    )
    assert not method.supports_fused_vocab_parallel_embedding(
        SimpleNamespace(
            tp_size=2,
            weight=SimpleNamespace(device=npu_dev, ndim=2, is_contiguous=lambda: False, dtype=torch.bfloat16),
        ),
        fake_input,
    )
    monkeypatch.setattr(f"{vpe_mod}.get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _cap: True))
    assert not method.supports_fused_vocab_parallel_embedding(fake_layer, fake_input)

    # 4. Verify _forward_standard dispatches via supports_fused_vocab_parallel_embedding / fused_embedding.
    ids = torch.tensor([0, 3], dtype=torch.int64)
    fused_sentinel = torch.full((2, 4), 42.0)
    fused_calls = 0

    def _fake_fused(layer_arg, input_arg):
        nonlocal fused_calls
        assert layer_arg is default_layer
        assert input_arg is ids
        fused_calls += 1
        return fused_sentinel

    monkeypatch.setattr(default_layer.quant_method, "supports_fused_vocab_parallel_embedding", lambda _l, _x: True)
    monkeypatch.setattr(default_layer.quant_method, "fused_embedding", _fake_fused)
    monkeypatch.setattr(torch.ops.vllm, "all_reduce", lambda x, _name: x)
    assert torch.equal(default_layer.forward(ids), fused_sentinel)
    assert fused_calls == 1

    # Opting out via capability falls back cleanly to quant_method.embedding.
    embed_calls = 0
    orig_embedding = default_layer.quant_method.embedding

    def _spy_embedding(layer_arg, masked_arg):
        nonlocal embed_calls
        embed_calls += 1
        return orig_embedding(layer_arg, masked_arg)

    monkeypatch.setattr(default_layer.quant_method, "supports_fused_vocab_parallel_embedding", lambda _l, _x: False)
    monkeypatch.setattr(default_layer.quant_method, "embedding", _spy_embedding)
    _ = default_layer.forward(ids)
    assert fused_calls == 1
    assert embed_calls == 1
