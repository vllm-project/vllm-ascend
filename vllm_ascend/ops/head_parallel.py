# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head sharding across TP and PCP for projections and recurrent state."""

from copy import copy

import torch
from vllm.distributed import divide, get_pcp_group, get_tp_group
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import BlockQuantScaleParameter
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.ops.recurrent_pcp import reduce_recurrent_pcp_projection
from vllm_ascend.utils import vllm_version_is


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
    default_weight_loader(param, loaded_weight.narrow(dim, rank * shard_size, shard_size))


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
        # Reserve the padding rows here because we bypass the merged initializer.
        self.padding_size = padding_size
        self._legacy_padding_size = padding_size if vllm_version_is("0.34.0") else 0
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
                if self._legacy_padding_size:
                    param.data[-padding_size:].zero_()
                    set_weight_attrs(param, {"weight_loader_numel": param[:-padding_size].numel()})
                else:
                    self._zero_output_padding(param)
                    set_weight_attrs(
                        param, {"weight_loader_numel": param[:-padding_size].numel(), "fill_on_reload": True}
                    )

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None):
        super().weight_loader(param, loaded_weight, loaded_shard_id)
        self._zero_legacy_padding(param)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None):
        super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        self._zero_legacy_padding(param)

    def _zero_legacy_padding(self, param) -> None:
        # The v0.34.0 merged loader leaves padding to its caller.
        if self._legacy_padding_size and (param is self.weight or param is self.bias):
            param.data[-self._legacy_padding_size :].zero_()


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

    def __init__(
        self, input_size: int, output_size: int, *, tp_group=None, pcp_output_layer_name: str | None = None, **kwargs
    ) -> None:
        self.pcp_output_layer_name = pcp_output_layer_name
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

    def forward(self, input_, pcp_output_indices=None):
        if not self.input_is_parallel:
            input_ = input_.chunk(self.tp_size, dim=-1)[self.tp_rank].contiguous()
        bias = None if self.tp_rank > 0 or self.skip_bias_add else self.bias
        output = self.quant_method.apply(self, input_, bias)
        # Sequence parallelism defers only TP reduction to the decoder.
        reduce_tp = self.reduce_results and self.tp_group.world_size > 1
        if self.pcp_output_layer_name is not None:
            local_rows = output.shape[0] // self.pcp_group.world_size
            local_output = output.new_empty((local_rows, output.shape[1]))
            torch.ops.vllm.recurrent_pcp_reduce_output(output, local_output, reduce_tp, self.pcp_output_layer_name)
            output = local_output
        else:
            if self.pcp_group is not None and self.pcp_group.world_size > 1:
                output = reduce_recurrent_pcp_projection(output, self.pcp_group, pcp_output_indices)
            if reduce_tp:
                if self.pcp_group is None and pcp_output_indices is not None:
                    output = self.tp_group.reduce_scatter(output[pcp_output_indices], dim=0)
                else:
                    output = self.tp_group.all_reduce(output)
        if not self.return_bias:
            return output
        return output, self.bias if self.skip_bias_add else None
