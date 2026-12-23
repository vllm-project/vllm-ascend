# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head sharding across TP and PCP for projections and recurrent state."""

from copy import copy

import torch
from vllm.distributed import divide, get_pcp_group, get_tp_group
from vllm.distributed.parallel_state import GroupCoordinator, get_world_group, init_model_parallel_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import BlockQuantScaleParameter
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.ops.recurrent_pcp import reduce_recurrent_pcp_projection


def create_head_parallel_group() -> GroupCoordinator:
    """Create the model-owned PCP x TP group in the same order on every rank."""
    size = get_tp_group().world_size * get_pcp_group().world_size
    world = torch.distributed.get_world_size()
    if world % size:
        raise ValueError(f"World size {world} is not divisible by head-parallel size {size}")
    ranks = torch.arange(world).reshape(-1, size).tolist()
    world_group = get_world_group()
    return init_model_parallel_group(
        ranks,
        world_group.local_rank,
        world_group.backend,
        group_name="head_parallel",
    )


def get_head_parallel_size(parallel_config) -> int:
    return parallel_config.tensor_parallel_size * parallel_config.prefill_context_parallel_size


def get_head_parallel_rank() -> int:
    return _head_parallel_rank(get_tp_group(), get_pcp_group())


def _head_parallel_rank(tp_group, pcp_group) -> int:
    if pcp_group is None:
        return tp_group.rank_in_group
    # Mooncake worker IDs use the same TP-major, PCP-minor order.
    return tp_group.rank_in_group * pcp_group.world_size + pcp_group.rank_in_group


def load_head_shard(param, loaded_weight, rank: int, *, dim: int = 0) -> None:
    shard_size = param.size(dim)
    shard = loaded_weight.narrow(dim, rank * shard_size, shard_size)
    default_weight_loader(param, shard.view_as(param))


def get_head_sharded_state_shape(vllm_config, upstream_get_shape):
    # Let the installed vLLM own state layout and RecoverSSM conventions.
    if vllm_config.parallel_config.prefill_context_parallel_size == 1:
        return upstream_get_shape(vllm_config)
    config = copy(vllm_config)
    config.parallel_config = copy(vllm_config.parallel_config)
    config.parallel_config.tensor_parallel_size = get_head_parallel_size(vllm_config.parallel_config)
    return upstream_get_shape(config)


class HeadParallelColumnLinear(ColumnParallelLinear):
    def __init__(self, input_size: int, output_size: int, *, tp_group=None, **kwargs) -> None:
        # An explicit projection group defines its own sharding and collectives.
        self.pcp_group = get_pcp_group() if tp_group is None else None
        self.tp_group = get_tp_group() if tp_group is None else tp_group
        pcp_size = self.pcp_group.world_size if self.pcp_group is not None else 1
        super().__init__(
            input_size,
            output_size,
            tp_rank=_head_parallel_rank(self.tp_group, self.pcp_group),
            tp_size=self.tp_group.world_size * pcp_size,
            **kwargs,
        )

    def forward(self, input_):
        bias = self.bias if not self.skip_bias_add else None
        output = self.quant_method.apply(self, input_, bias)
        if self.gather_output:
            if self.pcp_group is not None and self.pcp_group.world_size > 1:
                output = self.pcp_group.all_gather(output, dim=-1)
            if self.tp_group.world_size > 1:
                output = self.tp_group.all_gather(output, dim=-1)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None


class HeadParallelMergedColumnLinear(MergedColumnParallelLinear, HeadParallelColumnLinear):
    def __init__(
        self, input_size: int, output_sizes: list[int], *, padding_size: int = 0, tp_group=None, **kwargs
    ) -> None:
        # #66784 moves padding ownership to the merged layer, but this class
        # bypasses MergedColumnParallelLinear.__init__ (see below), so it must
        # append and zero the padding rows on every supported vLLM revision.
        # Recover the padding budget when the wrapper stored it on the instance.
        padding_size = padding_size or getattr(self, "padding_size", 0)
        self.padding_size = padding_size
        self.output_sizes = output_sizes.copy()
        self.shard_ids = tuple(range(len(output_sizes)))
        if padding_size:
            parallel_size = (
                tp_group.world_size
                if tp_group is not None
                else (get_tp_group().world_size * get_pcp_group().world_size)
            )
            self.output_sizes.append(padding_size * parallel_size)
        # Keep the merged checkpoint loaders, but allocate with explicit ranks.
        HeadParallelColumnLinear.__init__(self, input_size, sum(self.output_sizes), tp_group=tp_group, **kwargs)
        # vLLM #63752: custom allocation bypasses the stacked initializer.
        self.loaded_shard_ids: dict[str, set[str | int]] = {}
        if padding_size:
            for param in (self.weight, self.bias):
                if param is None:
                    continue
                self._zero_output_padding(param)
                set_weight_attrs(param, {"weight_loader_numel": param[:-padding_size].numel(), "fill_on_reload": True})


class ReplicatedMergedColumnLinear(MergedColumnParallelLinear):
    """Replicate selected checkpoint shards across the effective projection group.

    Sharded FP8 checkpoint tensors use rank-aligned blocks, or a single
    output scale shared by all ranks when ``replicate_small_block_scales`` is enabled.
    """

    tp_rank: int

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        *,
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        replicate_small_block_scales: bool = False,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = frozenset(replicated_shard_ids)
        self.replicate_small_block_scales = replicate_small_block_scales
        output_sizes = output_sizes.copy()
        for shard_id in self.replicated_shard_ids:
            output_sizes[shard_id] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)
        if tp_size != self.tp_size:
            raise ValueError(f"Replicated shard TP size {tp_size} does not match projection group size {self.tp_size}")

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None):
        self._load_replicated_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None):
        self._load_replicated_shard(super().weight_loader_v2, param, loaded_weight, loaded_shard_id)

    def _load_replicated_shard(self, loader, param, loaded_weight, shard_id) -> None:
        if shard_id not in self.replicated_shard_ids:
            if not self.replicate_small_block_scales or not isinstance(param, BlockQuantScaleParameter):
                loader(param, loaded_weight, shard_id)
                return
            blocks = loaded_weight.shape[param.output_dim]
            if blocks > 0 and blocks % self.tp_size == 0:
                loader(param, loaded_weight, shard_id)
                return
            if blocks != 1:
                raise ValueError(
                    f"FP8 shard {shard_id} has {blocks} output scale blocks for {self.tp_size} ranks. "
                    "Expected one shared block or an equal number of blocks per rank."
                )
        # Read the shared checkpoint slice into the current rank's parameter.
        rank = self.tp_rank
        param_rank = getattr(param, "tp_rank", None)
        self.tp_rank = 0
        if param_rank is not None:
            param.tp_rank = 0
        try:
            loader(param, loaded_weight, shard_id)
        finally:
            self.tp_rank = rank
            if param_rank is not None:
                param.tp_rank = param_rank


class HeadParallelReplicatedMergedColumnLinear(ReplicatedMergedColumnLinear, HeadParallelMergedColumnLinear):
    """Allocate replicated and sharded outputs with the effective projection group."""


class HeadParallelRowLinear(RowParallelLinear):
    pcp_output_layer_name: str | None = None
    pcp_shard_decode_requests: bool = True

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        tp_group=None,
        head_parallel_group: GroupCoordinator | None = None,
        pcp_output_layer_name: str | None = None,
        pcp_shard_decode_requests: bool = True,
        **kwargs,
    ) -> None:
        self.pcp_output_layer_name = pcp_output_layer_name
        self.pcp_shard_decode_requests = pcp_shard_decode_requests
        self.pcp_group = get_pcp_group() if tp_group is None else None
        self.tp_group = get_tp_group() if tp_group is None else tp_group
        pcp_size = self.pcp_group.world_size if self.pcp_group is not None else 1
        size = self.tp_group.world_size * pcp_size
        # The release RowParallelLinear has no explicit rank/size arguments.
        super().__init__(divide(input_size, size), output_size, disable_tp=True, **kwargs)
        self.input_size = input_size
        self.disable_tp = False
        self.tp_size = size
        self.tp_rank = _head_parallel_rank(self.tp_group, self.pcp_group)
        self.update_param_tp_status()
        self.head_parallel_group = head_parallel_group

    def can_reduce_scatter_rows(self, num_rows: int) -> bool:
        """Whether the combined TP x PCP group can split this row extent."""
        group = self.head_parallel_group
        return group is not None and num_rows % group.world_size == 0

    def _reduce_output(
        self,
        output: torch.Tensor,
        scatter_idx: torch.Tensor | None,
        scatter_mask: torch.Tensor | None,
        input_is_scatter_ordered: bool,
        pcp_output_indices: torch.Tensor | slice | None = None,
    ) -> torch.Tensor:
        if input_is_scatter_ordered or scatter_idx is not None:
            group = self.head_parallel_group
            if group is None:
                raise ValueError("Head-parallel reduce-scatter requires a configured group")
            if scatter_idx is not None:
                if scatter_mask is None:
                    raise ValueError("Head-parallel reduce-scatter requires a validity mask")
                from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask

                if not self.can_reduce_scatter_rows(scatter_idx.numel()):
                    raise ValueError(
                        "Head-parallel reduce-scatter token count must be divisible "
                        f"by the combined group size: {scatter_idx.numel()} vs {group.world_size}"
                    )
                output = pcp_index_mask(output, scatter_idx, scatter_mask)
            elif not self.can_reduce_scatter_rows(output.shape[0]):
                raise ValueError(
                    "Pre-scattered head-parallel token count must be divisible "
                    f"by the combined group size: {output.shape[0]} vs {group.world_size}"
                )
            return group.reduce_scatter(output, dim=0)

        # Sequence parallelism defers only TP reduction to the decoder.
        reduce_tp = self.reduce_results and self.tp_group.world_size > 1
        if self.pcp_output_layer_name is not None and self.pcp_shard_decode_requests:
            # Sharded batches always gather, so projections stay in the compiled graph.
            local_rows = output.shape[0] // self.pcp_group.world_size
            local_output = output.new_empty((local_rows, output.shape[1]))
            torch.ops.vllm.recurrent_pcp_reduce_output(output, local_output, reduce_tp, self.pcp_output_layer_name)
            output = local_output
        else:
            if self.pcp_output_layer_name is not None:
                # The enclosing projection op owns the local output and padding.
                metadata = (get_forward_context().attn_metadata or {}).get(self.pcp_output_layer_name)
                pcp_output_indices = getattr(metadata, "pcp_output_indices", None)
            output = reduce_recurrent_pcp_projection(
                output, self.pcp_group, pcp_output_indices, tp_group=self.tp_group if reduce_tp else None
            )
        return output

    def forward(
        self,
        input_,
        scatter_idx=None,
        scatter_mask=None,
        input_is_scatter_ordered: bool = False,
        *,
        pcp_output_indices=None,
    ):
        if not self.input_is_parallel:
            input_ = input_.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        if input_is_scatter_ordered and scatter_idx is not None:
            raise ValueError("Pre-scattered head-parallel input must not provide scatter metadata")
        bias = None if self.tp_rank > 0 or self.skip_bias_add else self.bias
        output = self.quant_method.apply(self, input_, bias)
        output = self._reduce_output(output, scatter_idx, scatter_mask, input_is_scatter_ordered, pcp_output_indices)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None
