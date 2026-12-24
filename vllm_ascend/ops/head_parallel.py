# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head sharding across TP and PCP for projections and recurrent state."""

from copy import copy
from inspect import signature

import torch
from vllm.distributed import divide, get_pcp_group, get_tp_group
from vllm.distributed.parallel_state import GroupCoordinator, get_world_group, init_model_parallel_group
from vllm.logger import logger
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.distributed.utils import GroupRankOrderError, all_gather_async, all_ranks_agree


def create_reverse_pcp_group() -> GroupCoordinator | None:
    """Reverse each existing PCP group without assuming contiguous world ranks."""
    pcp = get_pcp_group()
    # Ascend's GroupCoordinator patch retains the complete topology for HCCL restore.
    groups = getattr(pcp, "group_ranks", None)
    world = get_world_group()
    try:
        supports_order = "sort_ranks" in signature(torch.distributed.new_group).parameters
    except (TypeError, ValueError):
        supports_order = False
    # All processes create subgroups in the same order, including non-members.
    if not all_ranks_agree(bool(groups) and supports_order, world.cpu_group):
        logger.warning("Ordered PCP groups are unavailable. Using the standard GDN gather.")
        return None
    try:
        return init_model_parallel_group(
            [ranks[::-1] for ranks in groups],
            world.local_rank,
            world.backend,
            group_name="gdn_input",
            use_device_communicator=False,
        )
    except GroupRankOrderError:
        # The coordinator has already rolled back the failed order probe.
        logger.warning("Reverse PCP rank order was not preserved. Using the standard GDN gather.")
        return None


def gather_pcp_head_tail(hidden_states: torch.Tensor, pcp: GroupCoordinator, reverse: GroupCoordinator) -> torch.Tensor:
    """Gather balanced DualChunkSwap rows directly into logical token order."""
    if pcp.world_size == 1:
        return hidden_states
    if reverse.world_size != pcp.world_size or not hidden_states.shape[0] or hidden_states.shape[0] % 2:
        raise ValueError("Dual PCP gather requires matching groups and two equal nonempty chunks")
    # Rank r owns chunk r followed by chunk 2P-1-r. The two collectives write
    # disjoint halves in ascending and descending PCP rank order. Order them
    # sequentially on the current stream (async_op=False) rather than
    # overlapping two HCCL communicators: under HCCL_OP_EXPANSION_MODE=AIV,
    # back-to-back concurrent AIV collectives across distinct communicators can
    # deadlock on device AIV resources without a stream dependency.
    head, tail = hidden_states.contiguous().chunk(2, dim=0)
    output = hidden_states.new_empty((pcp.world_size * hidden_states.shape[0], *hidden_states.shape[1:]))
    first, second = output.chunk(2, dim=0)
    all_gather_async(head, pcp, output=first, async_op=False)
    all_gather_async(tail, reverse, output=second, async_op=False)
    return output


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
    # Mooncake worker IDs use the same TP-major, PCP-minor order.
    return get_tp_group().rank_in_group * get_pcp_group().world_size + get_pcp_group().rank_in_group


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
        if tp_group is None:
            self.tp_group = get_tp_group()
            self.pcp_group = get_pcp_group()
            rank = get_head_parallel_rank()
            size = self.tp_group.world_size * self.pcp_group.world_size
        else:
            self.tp_group = tp_group
            self.pcp_group = None
            rank = tp_group.rank_in_group
            size = tp_group.world_size
        super().__init__(input_size, output_size, tp_rank=rank, tp_size=size, **kwargs)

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
                tp_group.world_size if tp_group is not None else get_tp_group().world_size * get_pcp_group().world_size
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


class HeadParallelRowLinear(RowParallelLinear):
    def __init__(
        self, input_size: int, output_size: int, *, head_parallel_group: GroupCoordinator | None = None, **kwargs
    ) -> None:
        self.pcp_group = get_pcp_group()
        self.tp_group = get_tp_group()
        size = self.tp_group.world_size * self.pcp_group.world_size
        # The release RowParallelLinear has no explicit rank/size arguments.
        super().__init__(divide(input_size, size), output_size, disable_tp=True, **kwargs)
        self.input_size = input_size
        self.disable_tp = False
        self.tp_size = size
        self.tp_rank = get_head_parallel_rank()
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
        if self.pcp_group.world_size > 1:
            output = self.pcp_group.all_reduce(output)
        if self.reduce_results and self.tp_group.world_size > 1:
            output = self.tp_group.all_reduce(output)
        return output

    def forward(self, input_, scatter_idx=None, scatter_mask=None, input_is_scatter_ordered: bool = False):
        if not self.input_is_parallel:
            input_ = input_.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        if input_is_scatter_ordered and scatter_idx is not None:
            raise ValueError("Pre-scattered head-parallel input must not provide scatter metadata")
        bias = None if self.tp_rank > 0 or self.skip_bias_add else self.bias
        output = self.quant_method.apply(self, input_, bias)
        output = self._reduce_output(output, scatter_idx, scatter_mask, input_is_scatter_ordered)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None
