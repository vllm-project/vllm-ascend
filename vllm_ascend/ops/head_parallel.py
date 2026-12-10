# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head sharding across TP and PCP for projections and recurrent state."""

from copy import copy

import torch
from vllm.distributed import divide, get_pcp_group, get_tp_group
from vllm.distributed.parallel_state import get_world_group, init_model_parallel_group
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.ops.recurrent_pcp import select_pcp_rows
from vllm_ascend.utils import vllm_version_is


def create_recurrent_head_group():
    """Create the PP-local TP x PCP group before selecting the local GDN blocks."""
    tp_group = get_tp_group()
    pcp_group = get_pcp_group()
    size = tp_group.world_size * pcp_group.world_size
    world_size = torch.distributed.get_world_size()
    if world_size % size:
        raise ValueError("World size must be divisible by TP x PCP")
    ranks = [list(range(start, start + size)) for start in range(0, world_size, size)]
    world = get_world_group()
    backend = torch.distributed.get_backend(world.device_group)
    group = init_model_parallel_group(ranks, world.local_rank, backend, group_name="recurrent_pcp_heads")
    if group.rank_in_group != pcp_group.rank_in_group * tp_group.world_size + tp_group.rank_in_group:
        raise ValueError("Recurrent head group rank order must be PCP-major, TP-minor")
    return group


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
    def __init__(self, input_size: int, output_size: int, *, shard_pcp: bool = True, **kwargs) -> None:
        self.shard_pcp = shard_pcp
        self.head_parallel_group = None
        self.pcp_group = get_pcp_group()
        self.tp_group = get_tp_group()
        size = self.tp_group.world_size * self.pcp_group.world_size if shard_pcp else self.tp_group.world_size
        rank = get_head_parallel_rank() if shard_pcp else self.tp_group.rank_in_group
        # The release RowParallelLinear has no explicit rank/size arguments.
        super().__init__(divide(input_size, size), output_size, disable_tp=True, **kwargs)
        self.input_size = input_size
        self.disable_tp = False
        self.tp_size = size
        self.tp_rank = rank
        self.update_param_tp_status()

    def forward(self, input_, *, all_reduce_heads=False, scatter_idx=None):
        if not self.input_is_parallel:
            input_ = input_.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        bias = None if self.tp_rank > 0 or self.skip_bias_add else self.bias
        output = self.quant_method.apply(self, input_, bias)
        if scatter_idx is not None:
            output = select_pcp_rows(output, scatter_idx)
            output = self.head_parallel_group.reduce_scatter(output, dim=0)
        elif all_reduce_heads:
            output = self.head_parallel_group.all_reduce(output)
        else:
            # Sequence parallelism defers only TP reduction to the decoder.
            if self.shard_pcp and self.pcp_group.world_size > 1:
                output = self.pcp_group.all_reduce(output)
            if self.reduce_results and self.tp_group.world_size > 1:
                output = self.tp_group.all_reduce(output)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None
