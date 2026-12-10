# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head sharding across TP and PCP for projections and recurrent state."""

from copy import copy

import torch
from vllm.distributed import divide, get_pcp_group, get_tp_group
from vllm.distributed.parallel_state import get_world_group, init_model_parallel_group
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.utils import vllm_version_is

_HEAD_PARALLEL_GROUP = None


def get_head_parallel_group():
    """Return one PP-local group spanning the PCP x TP head mesh."""
    global _HEAD_PARALLEL_GROUP
    if _HEAD_PARALLEL_GROUP is not None:
        return _HEAD_PARALLEL_GROUP
    size = get_tp_group().world_size * get_pcp_group().world_size
    if size == get_tp_group().world_size:
        _HEAD_PARALLEL_GROUP = get_tp_group()
        return _HEAD_PARALLEL_GROUP
    world = torch.distributed.get_world_size()
    if world % size:
        raise ValueError(f"World size {world} is not divisible by head-parallel size {size}")
    ranks = torch.arange(world).reshape(-1, size).tolist()
    world_group = get_world_group()
    _HEAD_PARALLEL_GROUP = init_model_parallel_group(
        ranks,
        world_group.local_rank,
        world_group.backend,
        group_name="head_parallel",
    )
    return _HEAD_PARALLEL_GROUP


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
        # v0.34.0's upstream wrapper consumes the keyword before super() and
        # only stashes it on the instance, so recover the budget from there.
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
                if vllm_version_is("0.34.0"):
                    # The release wrapper records its own load-completion attribute.
                    param.data[-padding_size:].zero_()
                else:
                    self._zero_output_padding(param)
                    set_weight_attrs(
                        param, {"weight_loader_numel": param[:-padding_size].numel(), "fill_on_reload": True}
                    )


class HeadParallelRowLinear(RowParallelLinear):
    def __init__(self, input_size: int, output_size: int, **kwargs) -> None:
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
        self.head_parallel_group = get_head_parallel_group()

    def can_reduce_scatter_rows(self, num_rows: int) -> bool:
        """Whether the combined TP x PCP group can split this row extent."""
        return num_rows % self.head_parallel_group.world_size == 0

    def forward(
        self,
        input_,
        scatter_idx=None,
        scatter_mask=None,
        input_is_scatter_ordered: bool = False,
        *,
        all_reduce_heads: bool = False,
    ):
        if not self.input_is_parallel:
            input_ = input_.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        if input_is_scatter_ordered and scatter_idx is not None:
            raise ValueError("Pre-scattered head-parallel input must not provide scatter metadata")
        bias = None if self.tp_rank > 0 or self.skip_bias_add else self.bias
        output = self.quant_method.apply(self, input_, bias)
        if input_is_scatter_ordered:
            if not self.can_reduce_scatter_rows(output.shape[0]):
                raise ValueError(
                    "Pre-scattered head-parallel row count must be divisible "
                    f"by the combined group size: {output.shape[0]} vs "
                    f"{self.head_parallel_group.world_size}"
                )
            output = self.head_parallel_group.reduce_scatter(output, dim=0)
            if not self.return_bias:
                return output
            return output, self.bias if self.skip_bias_add else None
        if scatter_idx is not None:
            if scatter_mask is None:
                raise ValueError("Head-parallel reduce-scatter requires a validity mask")
            from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask

            if not self.can_reduce_scatter_rows(scatter_idx.numel()):
                raise ValueError(
                    "Head-parallel reduce-scatter row count must be divisible "
                    f"by the combined group size: {scatter_idx.numel()} vs "
                    f"{self.head_parallel_group.world_size}"
                )

            output = pcp_index_mask(output, scatter_idx, scatter_mask)
            output = self.head_parallel_group.reduce_scatter(output, dim=0)
            if not self.return_bias:
                return output
            return output, self.bias if self.skip_bias_add else None
        if all_reduce_heads:
            output = self.head_parallel_group.all_reduce(output)
            if not self.return_bias:
                return output
            return output, self.bias if self.skip_bias_add else None
        # Sequence parallelism defers only TP reduction to the decoder.
        if self.pcp_group.world_size > 1:
            output = self.pcp_group.all_reduce(output)
        if self.reduce_results:
            if self.tp_group.world_size > 1:
                output = self.tp_group.all_reduce(output)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None
