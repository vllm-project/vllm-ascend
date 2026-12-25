# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-only GLM input projection. Import after selecting the NPU."""

from vllm.distributed.parallel_state import GroupCoordinator
from vllm.models.glm5next.common.kda import _Glm5NextMergedColumnParallelLinear

from vllm_ascend.ops.head_parallel import HeadParallelMergedColumnLinear, get_projection_parallel_size


class _GlmHeadParallelLinear(_Glm5NextMergedColumnParallelLinear, HeadParallelMergedColumnLinear):
    """Use GLM's replicated-shard loaders with Ascend's projection-group allocation."""


def make_kda_input_projection(
    input_size: int,
    output_sizes: list[int],
    *,
    use_pcp_head_sharding: bool,
    tp_group: GroupCoordinator | None = None,
    **kwargs,
) -> _Glm5NextMergedColumnParallelLinear:
    projection = _Glm5NextMergedColumnParallelLinear
    if use_pcp_head_sharding or tp_group is not None:
        projection = _GlmHeadParallelLinear
        kwargs["tp_group"] = tp_group
    return projection(
        input_size,
        output_sizes,
        replicated_shard_ids=(4, 5),
        tp_size=get_projection_parallel_size(tp_group),
        **kwargs,
    )
