#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#


from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from math import lcm

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parameter import Parameter
from vllm.config import get_current_vllm_config
from vllm.distributed import divide
from vllm.distributed.parallel_state import get_pcp_group, get_tp_group
from vllm.forward_context import is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
    method_has_implemented_embedding,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
    pad_vocab_size,
)
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.parallel_state import (
    GroupCoordinator,
    get_embed_tp_group,
    get_lmhead_tp_group,
)
from vllm_ascend.utils import (
    embedding_tp_enable,
    enable_pcp_embedding_lmhead_weight_sharding,
    get_potential_max_tokens,
    is_decoder_append_prefill_scheduler,
    lmhead_tp_enable,
    lmhead_tp_pad_rows,
)

logger = init_logger(__name__)


class VocabParallelMode(Enum):
    """Vocabulary-weight layout and its corresponding execution strategy.

    REPLICATED keeps the complete weight on every rank and performs no
    vocabulary-parallel communication. It is used when ``disable_tp=True``.

    STANDARD shards the vocabulary over the standard TP group. Embedding ranks
    process the same token rows and all-reduce their local vocabulary
    contributions over TP.

    FINE_GRAINED shards the selected component over its independently
    configured DP-axis group. Embedding exchanges token rows over Embed-TP;
    LM head uses its LMHead-TP gather/all-to-all path.

    PCP_X_TP shards the vocabulary over the logical TP x PCP grid. Embedding
    exchanges token rows and reduce-scatters over PCP, then all-reduces the
    remaining vocabulary contributions over TP. LM head reconstructs logits by
    gathering vocabulary shards over PCP first and TP second.
    """

    REPLICATED = auto()
    STANDARD = auto()
    FINE_GRAINED = auto()
    PCP_X_TP = auto()


@dataclass(frozen=True)
class VocabParallelPlan:
    """Where this module's vocabulary shards live, and the groups that complete them.

    ``token_exchange_group`` routes token rows; ``output_reduce_group`` sums the other
    TP columns' embedding contributions; ``output_gather_group`` gathers their logits.
    """

    mode: VocabParallelMode
    shard_rank: int
    shard_world_size: int
    token_exchange_group: GroupCoordinator | None = None
    output_reduce_group: GroupCoordinator | None = None
    output_gather_group: GroupCoordinator | None = None


# PR#27561 boot-window fix: startup dummies (determine_available_memory
# profile_run at max_num_batched_tokens, torchair compile-range tracing, graph
# capture) are group-uniform and may exceed the warmup-shaped boot ceiling;
# serving-time oversize is per-shard and must keep refusing loudly. The va
# worker flips this latch once compile_or_warm_up_model finishes.
_EMBEDDING_TP_SERVING_STARTED = False


def mark_embedding_tp_serving_started() -> None:
    global _EMBEDDING_TP_SERVING_STARTED
    _EMBEDDING_TP_SERVING_STARTED = True


def reset_embedding_tp_serving_started() -> None:
    global _EMBEDDING_TP_SERVING_STARTED
    _EMBEDDING_TP_SERVING_STARTED = False


def _embedding_tp_serving_started() -> bool:
    return _EMBEDDING_TP_SERVING_STARTED


def _embedding_tp_decode_only() -> bool:
    """True when this engine never runs serving prefill: a pure kv_consumer
    without the decoder append-prefill policy, which intentionally admits
    local suffix prefills of unbounded length (those engines keep the full
    span). Recompute-only consumers stay eligible: their local step
    recomputes one prompt token, within the decode ceiling. Must resolve
    identically on every rank of the exchange group and stay static across
    steps (graph-safe).
    """
    cfg = get_current_vllm_config()
    kv_cfg = cfg.kv_transfer_config
    if kv_cfg is None or kv_cfg.kv_role != "kv_consumer":
        return False
    if getattr(get_ascend_config().scheduler_config, "decoder_append_prefill_enable", False):
        return False
    return not is_decoder_append_prefill_scheduler(
        getattr(cfg.scheduler_config, "scheduler_cls", None)
    )


def _resolve_vocab_parallel_plan(
    *,
    prefix: str,
    disable_tp: bool,
) -> VocabParallelPlan:
    # vLLM's DSpark Markov head constructs markov_w2 as a ParallelLMHead with
    # disable_tp=True. Resolve it first so its "markov_head" prefix cannot route
    # the replicated weight into LM-head or PCP sharding.
    if disable_tp:
        return VocabParallelPlan(VocabParallelMode.REPLICATED, 0, 1)

    is_token_embedding = "embed_tokens" in prefix
    is_lm_head = "head" in prefix
    use_pcp_sharding = (
        (is_token_embedding or is_lm_head)
        and enable_pcp_embedding_lmhead_weight_sharding()
        and get_current_vllm_config().parallel_config.prefill_context_parallel_size > 1
    )

    if use_pcp_sharding:
        pcp_group = get_pcp_group()
        if is_token_embedding and embedding_tp_enable():
            raise ValueError(
                "PCP embedding weight sharding cannot be combined with "
                "finegrained_tp_config.embedding_tensor_parallel_size."
            )
        if is_lm_head and lmhead_tp_enable():
            raise ValueError(
                "PCP LM head weight sharding cannot be combined with finegrained_tp_config.lmhead_tensor_parallel_size."
            )

        tp_group = get_tp_group()
        # Linearize the TP x PCP grid with PCP as the inner dimension. This
        # matches the reconstruction order: gather PCP vocabulary shards first,
        # then gather/reduce the remaining TP shards.
        return VocabParallelPlan(
            VocabParallelMode.PCP_X_TP,
            tp_group.rank_in_group * pcp_group.world_size + pcp_group.rank_in_group,
            tp_group.world_size * pcp_group.world_size,
            token_exchange_group=None if is_lm_head else pcp_group,
            output_reduce_group=None if is_lm_head else tp_group,
        )

    if is_token_embedding and embedding_tp_enable():
        group = get_embed_tp_group()
        shard_rank = group.rank_in_group
        shard_world_size = group.world_size
        # TP outer, fine-grained inner (rank = tp_rank * P + fg_rank).
        # output_reduce_group all-reduces the other TP columns' contributions.
        tp_group = get_tp_group()
        output_reduce_group = None
        if tp_group.world_size > 1:
            shard_rank = tp_group.rank_in_group * shard_world_size + shard_rank
            shard_world_size *= tp_group.world_size
            output_reduce_group = tp_group
        return VocabParallelPlan(
            VocabParallelMode.FINE_GRAINED,
            shard_rank,
            shard_world_size,
            token_exchange_group=group,
            output_reduce_group=output_reduce_group,
        )

    if is_lm_head and lmhead_tp_enable():
        group = get_lmhead_tp_group()
        shard_rank = group.rank_in_group
        shard_world_size = group.world_size
        # TP outer, fine-grained inner (rank = tp_rank * P + fg_rank).
        # output_gather_group all-gathers the other TP columns' shards.
        tp_group = get_tp_group()
        output_gather_group = None
        if tp_group.world_size > 1:
            shard_rank = tp_group.rank_in_group * shard_world_size + shard_rank
            shard_world_size *= tp_group.world_size
            output_gather_group = tp_group
        return VocabParallelPlan(
            VocabParallelMode.FINE_GRAINED,
            shard_rank,
            shard_world_size,
            output_gather_group=output_gather_group,
        )

    tp_group = get_tp_group()
    return VocabParallelPlan(
        VocabParallelMode.STANDARD,
        tp_group.rank_in_group,
        tp_group.world_size,
        output_reduce_group=tp_group,
    )


class AscendVocabParallelEmbedding(VocabParallelEmbedding):
    """
    Register VocabParallelEmbedding as a custom op for Ascend.
    AscendVocabParallelEmbedding support different communication parallel groups
    Added the feature of lmheadTP in pure dp scenario
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        disable_tp: bool = False,
        quant_method: QuantizeMethodBase | None = None,
    ):
        nn.Module.__init__(self)
        self.disable_tp = disable_tp
        self.embedding_tp_capacity: int | None = None
        self._embedding_num_tokens_padded: int | None = None

        plan = _resolve_vocab_parallel_plan(
            prefix=prefix,
            disable_tp=disable_tp,
        )
        self.parallel_mode = plan.mode
        self.token_exchange_group = plan.token_exchange_group
        self.output_reduce_group = plan.output_reduce_group
        self.output_gather_group = plan.output_gather_group
        # tp_rank/tp_size index the vocabulary shard grid: one process group normally, or
        # the product of TP with an inner axis (fine-grained or PCP) when both are sharded.
        self.tp_rank = plan.shard_rank
        self.tp_size = plan.shard_world_size

        if self.token_exchange_group is not None:
            self.embedding_tp_max_capacity = max(
                get_potential_max_tokens(),
                get_current_vllm_config().scheduler_config.max_num_batched_tokens,
            )
            self.embedding_tp_capacity = self.embedding_tp_max_capacity
            # Narrow only the fine-grained cross-DP exchange; PCP_X_TP ranks
            # share one batch's published padded length and must keep the
            # capacity-based fallback semantics unchanged.
            self.embedding_tp_decode_only = (
                self.parallel_mode == VocabParallelMode.FINE_GRAINED
                and _embedding_tp_decode_only()
            )
            if self.embedding_tp_decode_only:
                # Static span = decode ceiling: the one shape every rank -
                # including idle DP shards joining via capacity-sized dummy
                # calls - can predict without communicating. Graph replay
                # bakes it; boot-only oversize stretches (see the guard).
                cfg = get_current_vllm_config()
                spec_cfg = cfg.speculative_config
                spec = getattr(spec_cfg, "num_speculative_tokens", 0) if spec_cfg is not None else 0
                # seqs x (spec + 2) = the kernel-warmup prefill shape
                # (vllm/v1/worker/gpu/warmup.py); capture workspace dummies
                # run at the same-or-smaller shape.
                self.embedding_tp_boot_ceiling = max(
                    cfg.scheduler_config.max_num_seqs * (spec + 2),
                    get_potential_max_tokens(),
                )
                self.embedding_tp_capacity = get_potential_max_tokens()
                # Startup umbrella: framework-issued dummies are sized by
                # max_num_batched_tokens, which the warmup-shaped boot ceiling
                # does not cover. Group-uniform, so stretching is safe there.
                self.embedding_tp_startup_ceiling = max(
                    self.embedding_tp_boot_ceiling,
                    cfg.scheduler_config.max_num_batched_tokens,
                )
                logger.info(
                    "Embedding TP exchange span set to the decode ceiling %d "
                    "(boot ceiling %d, startup ceiling %d).",
                    self.embedding_tp_capacity,
                    self.embedding_tp_boot_ceiling,
                    self.embedding_tp_startup_ceiling,
                )

        self.num_embeddings = num_embeddings
        # Pad to a multiple of the shard count (P*T when composed).
        self.padding_size = lcm(padding_size, self.tp_size)
        self.org_vocab_size = org_num_embeddings or num_embeddings
        num_added_embeddings = num_embeddings - self.org_vocab_size
        self.org_vocab_size_padded = pad_vocab_size(self.org_vocab_size, self.padding_size)
        self.num_embeddings_padded = pad_vocab_size(
            self.org_vocab_size_padded + num_added_embeddings, self.padding_size
        )
        assert self.org_vocab_size_padded <= self.num_embeddings_padded

        self.shard_indices = self._get_indices(
            self.num_embeddings_padded,
            self.org_vocab_size_padded,
            self.num_embeddings,
            self.org_vocab_size,
            self.tp_rank,
            self.tp_size,
        )
        self.embedding_dim = embedding_dim
        if quant_method is None and quant_config is not None:
            quant_method = quant_config.get_quant_method(self, prefix=prefix)
        if quant_method is None:
            quant_method = UnquantizedEmbeddingMethod()

        # If we are making an embedding layer, then our quantization linear
        # method must implement the embedding operation. If we are another
        # layer type like ParallelLMHead, this is not important.
        is_embedding_layer = type(self) is VocabParallelEmbedding
        quant_method_implements_embedding = method_has_implemented_embedding(type(quant_method))
        if is_embedding_layer and not quant_method_implements_embedding:
            raise NotImplementedError(
                f"The class {type(quant_method).__name__} must implement "
                "the 'embedding' method, see UnquantizedEmbeddingMethod."
            )

        self.quant_method: QuantizeMethodBase = quant_method

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        # Divide the weight matrix along the vocaburaly dimension.
        self.num_added_embeddings = self.num_embeddings - self.org_vocab_size
        self.num_embeddings_per_partition = divide(self.num_embeddings_padded, self.tp_size)
        assert self.shard_indices.num_elements_padded == self.num_embeddings_per_partition
        self.num_org_embeddings_per_partition = (
            self.shard_indices.org_vocab_end_index - self.shard_indices.org_vocab_start_index
        )
        self.num_added_embeddings_per_partition = (
            self.shard_indices.added_vocab_end_index - self.shard_indices.added_vocab_start_index
        )

        self.input_size = self.input_size_per_partition = self.embedding_dim
        self.output_size = self.num_embeddings_padded
        self.output_size_per_partition = self.num_embeddings_per_partition
        self.output_partition_sizes = [self.num_embeddings_per_partition]
        self.prefix = prefix
        self.quant_method.create_weights(
            self,
            self.embedding_dim,
            [self.num_embeddings_per_partition],
            self.embedding_dim,
            self.num_embeddings_padded,
            params_dtype=params_dtype,
            weight_loader=self.weight_loader,
        )

        self.update_param_tp_status()

    def set_embedding_num_tokens_padded(self, num_tokens_padded: int) -> None:
        """Publish the padded batch length for lookup outside model forward."""
        # Empty batches still use a nonzero collective size; output rows are
        # cropped to the caller's actual input length after communication.
        self._embedding_num_tokens_padded = max(1, num_tokens_padded)

    def _mask_input_for_vocab_range(
        self,
        input_: torch.Tensor,
        org_vocab_start_index: int,
        org_vocab_end_index: int,
        num_org_vocab_padding: int,
        added_vocab_start_index: int,
        added_vocab_end_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # torch.compile will fuse all of the pointwise ops below
        # into a single kernel, making it very fast
        org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
        # Adapt: avoid create added_vocab_mask when added_vocab_start_index == added_vocab_end_index.
        if added_vocab_start_index == added_vocab_end_index:
            valid_offset = org_vocab_start_index * org_vocab_mask
            vocab_mask = org_vocab_mask
        else:
            added_vocab_mask = (input_ >= added_vocab_start_index) & (input_ < added_vocab_end_index)
            added_offset = (
                added_vocab_start_index - (org_vocab_end_index - org_vocab_start_index) - num_org_vocab_padding
            )
            valid_offset = (org_vocab_start_index * org_vocab_mask) + (added_offset * added_vocab_mask)
            vocab_mask = org_vocab_mask | added_vocab_mask
        # Adapt end.
        input_ = vocab_mask * (input_ - valid_offset)
        return input_, ~vocab_mask

    def forward(self, input_):
        if self.token_exchange_group is not None:
            return self._forward_with_token_exchange(input_)
        return self._forward_standard(input_)

    def _forward_with_token_exchange(self, input_):
        """Exchange token rows before lookup and restore local token rows.

        Fine-grained Embedding TP exchanges rows over its DP-axis group; PCP
        weight sharding exchanges rows over the PCP group. Both gather token
        IDs, perform lookup against the local vocabulary shard, then
        reduce-scatter embeddings back to the original token owners.

        PCP_X_TP deliberately performs the PCP reduce-scatter before the final
        TP all-reduce, so the TP collective carries only this PCP rank's token
        rows instead of all PCP token rows.

        Communication-order example with TP=2, PCP=2,
        capacity=num_tokens=2, and hidden_size=4096::

            After PCP token all-gather and local embedding lookup:
                output_parallel shape = [4, 4096] (16,384 elements)

            PCP-first (current):
                PCP reduce-scatter: [4, 4096] -> [2, 4096]
                TP all-reduce:      [2, 4096] (8,192 elements)

            TP-first (alternative):
                TP all-reduce:      [4, 4096] (16,384 elements)
                PCP reduce-scatter: [4, 4096] -> [2, 4096]
        """
        num_tokens = input_.shape[0]
        exchange_group = self.token_exchange_group
        assert exchange_group is not None

        # The scheduler's token limit covers the static buffers for both
        # prefill and decode.
        capacity = self.embedding_tp_capacity
        assert capacity is not None
        exchange_tokens = capacity
        # PCP ranks share one batch's padded length. Fine-grained embedding
        # TP spans DP ranks with independent batches, so it uses the capacity.
        if self.parallel_mode == VocabParallelMode.PCP_X_TP:
            if is_forward_context_available():
                # Text forward and dummy/profile/capture inputs already include
                # the common PCP padding or graph bucket. Their shape gives the
                # current communication length without reading saved MM state.
                exchange_tokens = num_tokens
            else:
                # MRV2 MM preparation runs before ForwardContext and passes only
                # valid local rows. For example, ranks with 98 and 130 rows must
                # both exchange 130 rows, using the length published by the runner.
                # Without a published length, keep the common capacity fallback.
                num_tokens_padded = self._embedding_num_tokens_padded
                if num_tokens_padded is not None:
                    exchange_tokens = num_tokens_padded
        if num_tokens > exchange_tokens:
            # Boot-only oversize is group-uniform, so a decode-only engine
            # stretches for that call; a prefill-capable engine's oversize
            # is a real bug, not a startup phase.
            if not self.embedding_tp_decode_only:
                raise ValueError(
                    f"embedding exchange forward of {num_tokens} tokens exceeds "
                    f"the static exchange span {exchange_tokens}."
                )
            oversize_limit = (
                self.embedding_tp_boot_ceiling
                if _embedding_tp_serving_started()
                else self.embedding_tp_startup_ceiling
            )
            if num_tokens > oversize_limit:
                # Above the allowed shapes on a decode-only declaration =
                # misdeclared prefill: per-shard stretches would desync the
                # collective. Refuse loudly. Before serving starts the limit is
                # the startup umbrella (group-uniform framework dummies only).
                raise ValueError(
                    f"embedding exchange span {exchange_tokens} got a forward of {num_tokens} "
                    f"tokens above the decode-only startup ceiling "
                    f"{oversize_limit}; such forwards are not covered by the "
                    f"decode-only declaration."
                )
            exchange_tokens = num_tokens
        if exchange_tokens > self.embedding_tp_max_capacity:
            raise ValueError(
                f"embedding exchange span {exchange_tokens} (num_tokens={num_tokens}) exceeds "
                f"the config-derived ceiling {self.embedding_tp_max_capacity}."
            )

        all_gather_input = torch.nn.functional.pad(input_, (0, exchange_tokens - num_tokens))
        all_gather_output = exchange_group.all_gather(all_gather_input, dim=0)

        # Out-of-vocabulary rows are masked below. The DP exchange padding and
        # PCP rank-local padding both use token ID 0, which is a valid token.
        masked_input, input_mask = self._mask_input_for_vocab_range(
            all_gather_output,
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
            self.shard_indices.num_org_vocab_padding,
            self.shard_indices.added_vocab_start_index,
            self.shard_indices.added_vocab_end_index,
        )
        output_parallel = self.quant_method.embedding(self, masked_input.long())
        torch.where(
            input_mask.unsqueeze(-1),
            output_parallel.new_zeros(()),
            output_parallel,
            out=output_parallel,
        )
        reduce_scatter_output = exchange_group.reduce_scatter(output_parallel, dim=0)

        # Preserve the caller's row count. In MM preparation this removes
        # exchange padding so embeddings match the unpadded is_multimodal mask.
        output = reduce_scatter_output[:num_tokens].view(num_tokens, self.embedding_dim)
        reduce_group = self.output_reduce_group
        if reduce_group is not None and reduce_group.world_size > 1:
            # The reduce-scatter covers this TP column only; add the rest.
            output = torch.ops.vllm.all_reduce(output, reduce_group.unique_name)
        return output

    def _forward_standard(self, input_):
        if self.tp_size > 1:
            # Build the mask.
            masked_input, input_mask = self._mask_input_for_vocab_range(
                input_,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
        else:
            masked_input = input_
        # Get the embeddings.
        output_parallel = self.quant_method.embedding(self, masked_input.long())
        # Mask the output embedding.
        if self.tp_size > 1:
            output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
        else:
            return output_parallel

        reduce_group = self.output_reduce_group
        if reduce_group is None or reduce_group.world_size == 1:
            return output_parallel
        # Standard vocabulary parallelism keeps identical token rows on every
        # rank. Sum the vocabulary-shard contributions without scattering the
        # token dimension; the first decoder layer expects the complete sequence.
        return torch.ops.vllm.all_reduce(output_parallel, reduce_group.unique_name)


class AscendParallelLMHead(ParallelLMHead):
    """
    Register ParallelLMHead as a custom op for Ascend."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        disable_tp: bool = False,
        quant_method: QuantizeMethodBase | None = None,
    ):
        AscendVocabParallelEmbedding.__init__(
            self,
            num_embeddings,
            embedding_dim,
            params_dtype,
            org_num_embeddings,
            padding_size,
            quant_config,
            prefix,
            disable_tp=disable_tp,
            quant_method=quant_method,
        )
        self.quant_config = quant_config
        if bias:
            self.bias = Parameter(torch.empty(self.num_embeddings_per_partition, dtype=params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)


def requires_draft_vocab_dp_sync(embedding: VocabParallelEmbedding, lm_head: ParallelLMHead) -> bool:
    """Report whether the shared vocabulary modules need aligned draft rows."""
    exchange_group = getattr(embedding, "token_exchange_group", None)
    return (getattr(lm_head, "parallel_mode", None) is VocabParallelMode.FINE_GRAINED and lm_head.tp_size > 1) or (
        exchange_group is not None and exchange_group.world_size > 1
    )


def supports_draft_vocab_dp_graph(embedding: VocabParallelEmbedding, lm_head: ParallelLMHead) -> bool:
    """Check vocab communication for a TP-local draft graph across DP replicas."""
    if lm_head.tp_size > 1 and getattr(lm_head, "parallel_mode", None) is not VocabParallelMode.FINE_GRAINED:
        return False
    if embedding.tp_size > 1 and getattr(embedding, "token_exchange_group", None) is None:
        return False
    reduce_group = getattr(embedding, "output_reduce_group", None)
    return reduce_group is None or reduce_group.world_size <= 1


def lmhead_all_to_all(
    logits: torch.Tensor,
    comm_group: GroupCoordinator,
) -> torch.Tensor:
    """All-to-all for lm-head TP: redistribute `[N, V/P]` (all tokens, partial
    vocab) into `[N/P, V]` (partial tokens, full vocab).

    Uses ``all_to_all_single`` on the P axis made explicit by a ``view``: the
    input is reshaped to ``[P, N/P, V/P]`` so that dim 0 carries the per-rank
    token shard. After the single collective, ``permute(1, 0, 2)`` interleaves
    the vocab shards of each token, and a final ``view`` flattens back to
    ``[N/P, V]``. This is mathematically equivalent to the list-based
    ``tensor_split(dim=0) + all_to_all(list) + cat(dim=-1)`` but keeps a single
    contiguous buffer for better HCCL fusion, and avoids the Python list of
    per-rank tensors.

    The vocab shard ``V/P`` is identical on every rank because
    ``pad_vocab_size`` + ``divide`` align it at build time. The token count
    ``N`` must be divisible by ``world_size`` so ``all_to_all_single`` can
    redistribute dim 0 equally; this is checked explicitly to give a clear
    error instead of the cryptic ``view`` shape failure.
    """
    world_size = comm_group.world_size
    if world_size == 1:
        return logits
    # all_to_all_single in SPMD mode requires equal split along dim 0:
    # the view [P, N/P, V/P] below needs N divisible by P.
    if logits.shape[0] % world_size != 0:
        raise ValueError(
            f"logits.shape[0] ({logits.shape[0]}) must be divisible by world_size ({world_size}) for lmhead_all_to_all."
        )
    vocab_per_partition = logits.shape[-1]
    # [N, V/P] -> [P, N/P, V/P]. The `.contiguous()` is a no-op on the live
    # lm-head path (fresh matmul output).
    input_ = logits.contiguous().view(world_size, -1, vocab_per_partition)
    output = torch.empty_like(input_)
    dist.all_to_all_single(output, input_, group=comm_group.device_group)
    # [P, N/P, V/P] -> [N/P, P, V/P] -> [N/P, V]
    return output.permute(1, 0, 2).contiguous().view(-1, world_size * vocab_per_partition)


def gather_lm_head_hidden_states(hidden_states: torch.Tensor, capacity: int | None = None) -> torch.Tensor:
    """Gather DP rows for vocabulary-sharded scoring; callers may supply padded rows."""
    if capacity is not None:
        hidden_states = lmhead_tp_pad_rows(hidden_states, capacity, "max_num_seqs * num_speculative_tokens")
    return get_lmhead_tp_group().all_gather(hidden_states, dim=0)


def gather_lm_head_outputs(
    output: torch.Tensor,
    parallel_mode: VocabParallelMode,
    output_gather_group: GroupCoordinator | None = None,
) -> torch.Tensor:
    """Exchange dense logits or candidates, keeping any trailing score/ID pairs intact.

    Dim 0 contains token rows and dim 1 vocabulary entries or candidates.
    Fine-grained TP routes rows to their DP owner; PCP/standard TP joins
    vocabulary shards for identical rows. ``output_gather_group`` completes a
    composed fine-grained exchange over the other TP columns. This helper does
    not select TopK.
    """
    if parallel_mode is VocabParallelMode.FINE_GRAINED:
        group = get_lmhead_tp_group()
        exchanged = lmhead_all_to_all(output.flatten(1), group)
        output = exchanged.reshape(
            output.shape[0] // group.world_size, output.shape[1] * group.world_size, *output.shape[2:]
        )
        if output_gather_group is not None and output_gather_group.world_size > 1:
            output = output_gather_group.all_gather(output.contiguous(), dim=1 - output.ndim)
        return output
    # Use the same vocabulary/candidate axis for [rows, vocab] logits and
    # [rows, candidates, 2] packed score/ID tensors.
    dim = 1 - output.ndim
    if parallel_mode is VocabParallelMode.PCP_X_TP:
        pcp_group = get_pcp_group()
        if pcp_group.world_size > 1:
            output = pcp_group.all_gather(output.contiguous(), dim=dim)
    if parallel_mode is not VocabParallelMode.REPLICATED:
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            output = tp_group.all_gather(output.contiguous(), dim=dim)
    return output


def project_fp32_lm_head(
    lm_head: ParallelLMHead,
    hidden_states: torch.Tensor,
    head_dtype: torch.dtype | None,
) -> torch.Tensor | None:
    """Project a BF16 vocabulary shard into FP32 without casting the weight."""
    weight = lm_head.weight
    if (
        head_dtype != torch.float32
        or hidden_states.device.type != "npu"
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim < 2
        or hidden_states.numel() == 0
        or not isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
        or weight.dtype != torch.bfloat16
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
    ):
        return None

    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = torch.mm(flat, weight.t(), out_dtype=torch.float32)
    return logits.reshape(*hidden_states.shape[:-1], -1)


class AscendLogitsProcessor(LogitsProcessor):
    """
    Register LogitsProcessor as a custom op for Ascend.
    Added the feature of lmheadTP in pure dp scenario
    """

    # A draft may share the head weights while owning its projection policy.
    projection_hook: Callable[[ParallelLMHead, torch.Tensor, torch.dtype | None], torch.Tensor | None] | None = None

    def _apply_head(
        self,
        lm_head: AscendParallelLMHead,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # A draft processor may project a local shard. Existing head-owned
        # kernels expect the full vocabulary and only run with TP=1.
        projection_hook = self.projection_hook
        if projection_hook is None:
            projection_hook = getattr(lm_head, "projection_hook", None)
            if projection_hook is not None and lm_head.tp_size != 1:
                projection_hook = None
        if projection_hook is not None and embedding_bias is None:
            logits = projection_hook(lm_head, hidden_states, self.head_dtype)
            if logits is not None:
                return logits
        return super()._apply_head(lm_head, hidden_states, embedding_bias)

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: AscendParallelLMHead,
        embedding_bias: torch.Tensor | None = None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        # vLLM #50465 added skip_gather; when set, upstream returns the
        # untruncated apply_head result for spec-decode/top-k callers.
        if skip_gather:
            return self._apply_head(lm_head, hidden_states, embedding_bias)
        if lm_head.parallel_mode is VocabParallelMode.PCP_X_TP:
            return self._get_logits_pcp_weight_sharding(hidden_states, lm_head, embedding_bias)
        # A replicated head (tp_size==1, e.g. the DSpark markov lm_head)
        # must take the normal path: the lmhead_tp path gathers hidden
        # states / scatters logits across the finegrained group, which a
        # replicated head must not participate in.
        if lm_head.parallel_mode is VocabParallelMode.FINE_GRAINED:
            return self._get_logits_lmheadtp(hidden_states, lm_head, embedding_bias)
        else:
            return self._get_logits_normal(hidden_states, lm_head, embedding_bias)

    def _get_logits_pcp_weight_sharding(
        self,
        hidden_states: torch.Tensor,
        lm_head: AscendParallelLMHead,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return full-vocab logits for globally restored token rows."""
        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        logits = gather_lm_head_outputs(logits, lm_head.parallel_mode)
        return logits[..., : self.org_vocab_size]

    def _get_logits_lmheadtp(
        self,
        hidden_states: torch.Tensor,
        lm_head: AscendParallelLMHead,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Gather hidden states from all devices in tensor parallel group
        gathered_hidden_states = gather_lm_head_hidden_states(hidden_states)
        logits = self._apply_head(lm_head, gathered_hidden_states, embedding_bias)
        # Gather logits for tensor parallel; a composed head also joins the other
        # TP columns after the all-to-all, so that collective moves local rows only.
        logits = gather_lm_head_outputs(logits, lm_head.parallel_mode, getattr(lm_head, "output_gather_group", None))

        # Remove paddings in vocab (if any)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return logits

    def _get_logits_normal(
        self,
        hidden_states: torch.Tensor,
        lm_head: AscendParallelLMHead,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        # Gather logits for tensor parallel. _gather_logits uses the global TP
        # group, so skip it for a replicated head (e.g. the DSpark Markov w2):
        # each rank already holds the full vocab logits locally and no
        # all-gather is needed.
        if lm_head.tp_size > 1:
            logits = self._gather_logits(logits)

        # Remove paddings in vocab (if any)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]

        return logits
