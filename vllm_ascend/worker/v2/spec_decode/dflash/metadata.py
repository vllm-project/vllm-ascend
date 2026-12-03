# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager


def configure_flashmla_metadata_builds(
    speculator: Any, model_state: Any, target_attn_groups: list[list[AttentionGroup]]
) -> None:
    """Leave independent FlashMLA draft metadata to the draft runner.

    Capture and eager target execution keep the original groups. FULL target
    replay may omit dedicated draft groups, while the draft graph manager still
    refreshes its own captured buffers from the current proposal before replay.
    """
    speculator._flashmla_replay_builds_metadata = False
    if model_state is None:
        return
    model_state._flashmla_target_graph_groups = None
    parallel = speculator.attn_vllm_config.parallel_config
    if (
        getattr(speculator, "context_kv_only", False)
        or getattr(speculator, "use_dcp", False)
        or getattr(speculator, "replicated_pcp", False)
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or speculator.vllm_config.kv_transfer_config is not None
        or model_state.pcp_manager is not None
        or getattr(model_state, "_offload_req_ids", None) is not None
    ):
        return

    draft_groups = [group for groups in speculator.attn_groups for group in groups]
    if not draft_groups or any(
        not group.metadata_builders or getattr(group.get_metadata_builder(0), "flashmla_state", None) is None
        for group in draft_groups
    ):
        return

    speculator._flashmla_replay_builds_metadata = True
    target_only_groups = [
        [
            group
            for group in groups
            if not (
                group.layer_names
                and speculator.draft_attn_layer_names.issuperset(group.layer_names)
                and group.metadata_builders
                and getattr(group.get_metadata_builder(0), "flashmla_state", None) is not None
            )
        ]
        for groups in target_attn_groups
    ]
    # Retain empty KV groups: block tables and slot mappings use their indices.
    model_state._flashmla_target_graph_groups = target_attn_groups, target_only_groups


def can_skip_flashmla_proposal_metadata(
    speculator: Any,
    batch_desc: BatchExecutionDescriptor,
    num_reqs: int,
    dcp_local_seq_lens: Any = None,
) -> bool:
    """Skip only the unused proposal build, never the replay refresh."""
    return (
        batch_desc.cg_mode == CUDAGraphMode.FULL
        and getattr(speculator, "_flashmla_replay_builds_metadata", False)
        and num_reqs == getattr(speculator, "_draft_metadata_num_reqs", None)
        and dcp_local_seq_lens is None
        and isinstance(getattr(speculator, "query_cudagraph_manager", None), DFlashAclGraphManager)
    )
