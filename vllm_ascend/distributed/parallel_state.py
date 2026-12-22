from importlib import import_module
from typing import TYPE_CHECKING

import torch
from vllm.config import ParallelConfig, get_current_vllm_config
from vllm.distributed import parallel_state as vllm_parallel_state
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_world_group,
    init_model_parallel_group,
)

from vllm_ascend.ascend_config import get_ascend_config, is_draft_config_context

if TYPE_CHECKING:
    from vllm.config import EngramConfig

# Currently, mc2 op need their own group coordinator.
_MC2: GroupCoordinator | None = None

# Module specific tensor parallel groups
projection_tp = (
    import_module("vllm.model_executor.layers.projection_tp") if hasattr(ParallelConfig, "has_cross_dp_tp") else None
)
_UPSTREAM_TP_GROUPS: dict[str, GroupCoordinator | None] = {}
_MLP_TP: GroupCoordinator | None = None
_SHARED_EXPERT_TP: GroupCoordinator | None = None
_OTP: GroupCoordinator | None = None
_LMTP: GroupCoordinator | None = None
_EMBED_TP: GroupCoordinator | None = None
_QKV_IPROJ_TP: GroupCoordinator | None = None
_GPROJ_TP: GroupCoordinator | None = None

_P_TP: GroupCoordinator | None = None

_KVPP: GroupCoordinator | None = None


class ReplicatedGroup:
    """A no-communication stand-in for a TP group of world_size 1.

    Used to replicate a parameter across ranks (e.g. a disable_tp layer such
    as the DSpark Markov lm_head): every rank holds the full weight, so there
    is nothing to all-reduce / all-gather. Unlike a real ``GroupCoordinator``,
    constructing this does **not** call ``hcclCommInitRootInfoConfig`` — it is
    a pure logical object exposing just the attributes
    ``AscendVocabParallelEmbedding`` reads (``world_size``, ``rank_in_group``)
    plus no-op comm methods for safety.
    """

    world_size = 1
    rank_in_group = 0
    device_group = None

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        return input_

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return input_

    def destroy(self) -> None:
        pass


# Singleton: identical on every rank, no HCCL comm created.
_REPLICATED = ReplicatedGroup()


def init_ascend_model_parallel(
    parallel_config: ParallelConfig,
    engram_config: "EngramConfig | None" = None,
):
    if model_parallel_initialized():
        return
    assert torch.distributed.is_initialized()
    world_size = torch.distributed.get_world_size()
    backend = torch.distributed.get_backend(get_world_group().device_group)
    global_tp_size = parallel_config.tensor_parallel_size
    global_dp_size = parallel_config.data_parallel_size
    global_pp_size = parallel_config.pipeline_parallel_size
    global_pcp_size = parallel_config.prefill_context_parallel_size

    # The layout of all ranks: ExternalDP * EP
    # ExternalDP is the data parallel group that is not part of the model,
    # every dp rank can generate independently (in verl integration).
    all_ranks = torch.arange(world_size).reshape(
        -1,
        global_dp_size,
        global_pp_size,
        global_pcp_size,
        global_tp_size,
    )

    # Engram Tensor Parallel (ETP) group shards the PLE/Engram embedding table.
    # Upstream initializes _ETP from the (possibly hidden) engram_config; with
    # PCP>1 the worker clears it so _ETP falls back to _TP. Rebuild a true
    # TP x DP group when embedding_across_dp asks for it. Must write the
    # upstream _ETP global so model code calling get_etp_group() sees it.
    # Tests pass a SimpleNamespace stand-in without get_parallel_size, so guard
    # with getattr and fall back to global_tp_size (upstream keeps _ETP as-is).
    get_etp_size = getattr(engram_config, "get_parallel_size", None) if engram_config is not None else None
    etp_size = get_etp_size(parallel_config) if get_etp_size is not None else global_tp_size
    if etp_size != global_tp_size and (
        vllm_parallel_state._ETP is None or vllm_parallel_state._ETP is vllm_parallel_state.get_tp_group()
    ):
        # Overwrite only when the upstream group is still the TP fallback (or
        # not yet built); an already-created independent ETP group is kept.
        etp_ranks = all_ranks.permute(0, 2, 3, 1, 4).reshape(-1, etp_size).unbind(0)
        vllm_parallel_state._ETP = init_model_parallel_group(
            [ranks.tolist() for ranks in etp_ranks],
            get_world_group().local_rank,
            backend,
            group_name="etp",
        )

    # With PCP > 1, worker initialization defers the upstream Engram group
    # so Ascend can create it with DP x PCP ranks. With PCP == 1, shared PLE
    # tables need a DP group connecting replicas of the same TP shard; create
    # it only if upstream left it unset, otherwise reuse the existing group.
    if engram_config is not None and (
        global_pcp_size > 1
        or (engram_config.dp_shared_memory and global_dp_size > 1 and vllm_parallel_state.get_engram_dp_group() is None)
    ):
        # PCP > 1 requires the deferred group to be unset; PCP == 1 checks
        # this in the condition above. Upstream owns its getter and teardown.
        assert vllm_parallel_state.get_engram_dp_group() is None
        # Reuse upstream node boundaries and shard-size fallback for DP x PCP.
        engram_size = vllm_parallel_state._engram_dp_shard_size(
            world_size,
            global_dp_size * global_pcp_size,
            global_tp_size * global_pp_size,
        )
        if engram_size > 1:
            group_ranks = all_ranks.permute(0, 2, 4, 1, 3).reshape(-1, engram_size).unbind(0)
            shared = engram_config.dp_shared_memory
            vllm_parallel_state._ENGRAM_DP = init_model_parallel_group(
                [ranks.tolist() for ranks in group_ranks],
                get_world_group().local_rank,
                "gloo" if shared else backend,
                group_name="edp",
                use_device_communicator=not shared,
            )

    kvpp_size = get_ascend_config().kvpp_config.size
    global _KVPP
    assert _KVPP is None, "KV layer parallel group is already initialized"
    if kvpp_size > 1:
        # One cache-replica domain per DP replica and PP stage. PCP's
        # prefill gather replicates MLA KV across PCP as well as TP ranks.
        assert kvpp_size == global_pcp_size * global_tp_size
        kvpp_group_ranks = all_ranks.flatten(-2).reshape(-1, kvpp_size).unbind(0)
        _KVPP = init_model_parallel_group(
            [ranks.tolist() for ranks in kvpp_group_ranks],
            get_world_group().local_rank,
            backend,
            group_name="kvpp",
        )

    pd_tp_ratio = get_ascend_config().pd_tp_ratio
    pd_head_ratio = get_ascend_config().pd_head_ratio
    global _P_TP
    assert _P_TP is None, "distributed prefill tensor parallel group is already initialized"
    prefill_tensor_model_parallel_size = pd_tp_ratio
    # divide alltoall groups
    if pd_head_ratio > 1 and get_current_vllm_config().kv_transfer_config.is_kv_producer:
        num_head_replica = get_ascend_config().num_head_replica
        remote_tp_size = global_tp_size // pd_tp_ratio
        if num_head_replica <= 1:
            group_ranks = all_ranks.view(-1, prefill_tensor_model_parallel_size).unbind(0)
        else:
            group_ranks = all_ranks.clone().view(
                global_dp_size * global_pp_size * global_pcp_size, -1, num_head_replica
            )  # [DP_size, num_head, num_head_replica]
            group_ranks = group_ranks.permute(0, 2, 1)
            group_ranks = group_ranks.reshape(-1, group_ranks.size(-1))  # [DP_size * num_head_replica, num_head]
            alltoall_group_size = group_ranks.size(-1) // remote_tp_size
            group_ranks = group_ranks.unsqueeze(-1).view(
                global_dp_size * global_pp_size * global_pcp_size,
                num_head_replica,
                -1,
                alltoall_group_size,
            )  # [DP_size, num_head_replica, num_alltoall_group, alltoall_group_size]
            group_ranks = group_ranks.reshape(-1, alltoall_group_size).unbind(0)
        group_ranks = [x.tolist() for x in group_ranks]
        local_rank = get_world_group().local_rank
        num = next((i for i, ranks in enumerate(group_ranks) if local_rank in ranks), None)
        _P_TP = init_model_parallel_group(group_ranks, get_world_group().local_rank, backend, group_name=f"p_tp_{num}")

    # EP like group ranks
    group_ranks = (
        all_ranks.transpose(1, 2)
        .reshape(
            -1,
            global_dp_size * global_pcp_size * global_tp_size,
        )
        .unbind(0)
    )
    group_ranks = [x.tolist() for x in group_ranks]

    global _MC2
    _MC2 = init_model_parallel_group(group_ranks, get_world_group().local_rank, backend, group_name="mc2")

    # Components with the same local TP size reuse the same group along the DP axis.
    _group_cache = {}
    sizes = getattr(parallel_config, "tensor_parallel_group_sizes", None)
    if projection_tp is not None and isinstance(sizes, dict):
        # vLLM owns the groups. Defer get_tp_group until a layer actually
        # requests it so unused group warnings remain accurate.
        for name, size in sizes.items():
            if size > 1 and name not in ("embed_tokens", "lm_head"):
                group = vllm_parallel_state.peek_tp_group_for_parallel_group(name)
                if group is None or group.world_size != size:
                    raise RuntimeError(f"Missing upstream -tp.{name} group of size {size}.")
                _UPSTREAM_TP_GROUPS[str(name)] = None

    def _create_or_get_group(group_size: int, group_name: str) -> GroupCoordinator:
        if group_size is None:
            return None
        if group_size not in _group_cache:
            rank_grid = torch.arange(world_size).reshape(global_pp_size, global_dp_size, global_tp_size)
            num_chunks = global_dp_size // group_size
            group_ranks = []
            for pp_idx in range(global_pp_size):
                stage_ranks = rank_grid[pp_idx]  # (dp, tp)
                for chunk in range(num_chunks):
                    for tp_idx in range(global_tp_size):
                        group = stage_ranks[chunk * group_size : (chunk + 1) * group_size, tp_idx].tolist()
                        group_ranks.append(group)
            pg = init_model_parallel_group(group_ranks, get_world_group().local_rank, backend, group_name=group_name)
            _group_cache[group_size] = pg

        return _group_cache[group_size]

    otp_size = get_ascend_config().finegrained_tp_config.oproj_tensor_parallel_size
    lmhead_tp_size = get_ascend_config().finegrained_tp_config.lmhead_tensor_parallel_size
    embedding_tp_size = get_ascend_config().finegrained_tp_config.embedding_tensor_parallel_size
    mlp_tp_size = get_ascend_config().finegrained_tp_config.mlp_tensor_parallel_size
    shared_tp_size = get_ascend_config().finegrained_tp_config.shared_expert_tensor_parallel_size
    qkv_iproj_tp_size = get_ascend_config().finegrained_tp_config.qkv_iproj_tensor_parallel_size
    gproj_tp_size = get_ascend_config().finegrained_tp_config.gproj_tensor_parallel_size

    global _OTP, _LMTP, _EMBED_TP, _MLP_TP, _QKV_IPROJ_TP, _GPROJ_TP, _SHARED_EXPERT_TP

    if otp_size > 1 and "o_proj" not in _UPSTREAM_TP_GROUPS:
        _OTP = _create_or_get_group(otp_size, "otp")
    if lmhead_tp_size > 1:
        _LMTP = _create_or_get_group(lmhead_tp_size, "lmheadtp")
    if embedding_tp_size > 1:
        _EMBED_TP = _create_or_get_group(embedding_tp_size, "emtp")
    if mlp_tp_size > 1 and "mlp" not in _UPSTREAM_TP_GROUPS:
        _MLP_TP = _create_or_get_group(mlp_tp_size, "mlptp")
    if shared_tp_size > 1 and "shared_expert" not in _UPSTREAM_TP_GROUPS:
        _SHARED_EXPERT_TP = _create_or_get_group(shared_tp_size, "shared_expert_tp")
    if qkv_iproj_tp_size > 1 and "qkv_iproj" not in _UPSTREAM_TP_GROUPS:
        _QKV_IPROJ_TP = _create_or_get_group(qkv_iproj_tp_size, "qkv_iproj_tp")
    if gproj_tp_size > 1 and "g_proj" not in _UPSTREAM_TP_GROUPS:
        _GPROJ_TP = _create_or_get_group(gproj_tp_size, "gproj_tp")


def model_parallel_initialized():
    return _MC2 is not None


def get_mc2_group() -> GroupCoordinator:
    assert _MC2 is not None, "mc2 group is not initialized"
    return _MC2


def _upstream_projection_group(name: str) -> GroupCoordinator:
    group = _UPSTREAM_TP_GROUPS[name]
    if group is None:
        from vllm.config import parallel

        group = vllm_parallel_state.get_tp_group(parallel.ParallelGroup(name))
        # A draft can have dense layers even when every target layer is MoE.
        if not is_draft_config_context():
            _UPSTREAM_TP_GROUPS[name] = group
    return group


def validate_projection_tp_groups() -> None:
    """Reject groups requested on the CLI but unused by the loaded target."""
    unused = sorted(f"-tp.{name}" for name, group in _UPSTREAM_TP_GROUPS.items() if group is None)
    if unused:
        raise ValueError(f"No target layer uses the requested projection groups {', '.join(unused)}.")


def get_mlp_tp_group() -> GroupCoordinator:
    if "mlp" in _UPSTREAM_TP_GROUPS:
        return _upstream_projection_group("mlp")
    assert _MLP_TP is not None, "mlp group is not initialized"
    return _MLP_TP


def get_shared_expert_tp_group() -> GroupCoordinator:
    if "shared_expert" in _UPSTREAM_TP_GROUPS:
        return _upstream_projection_group("shared_expert")
    assert _SHARED_EXPERT_TP is not None, "shared-expert TP group is not initialized"
    return _SHARED_EXPERT_TP


def get_otp_group() -> GroupCoordinator:
    if "o_proj" in _UPSTREAM_TP_GROUPS:
        return _upstream_projection_group("o_proj")
    assert _OTP is not None, "output tensor parallel group is not initialized"
    return _OTP


def get_lmhead_tp_group() -> GroupCoordinator:
    assert _LMTP is not None, "lm head tensor parallel group is not initialized"
    return _LMTP


def get_embed_tp_group() -> GroupCoordinator:
    assert _EMBED_TP is not None, "emtp group is not initialized"
    return _EMBED_TP


def get_qkv_iproj_tp_group() -> GroupCoordinator:
    if "qkv_iproj" in _UPSTREAM_TP_GROUPS:
        return _upstream_projection_group("qkv_iproj")
    assert _QKV_IPROJ_TP is not None, "QKV input projection tensor parallel group is not initialized"
    return _QKV_IPROJ_TP


def get_gproj_tp_group() -> GroupCoordinator:
    if "g_proj" in _UPSTREAM_TP_GROUPS:
        return _upstream_projection_group("g_proj")
    assert _GPROJ_TP is not None, "G projection TP group is not initialized"
    return _GPROJ_TP


def get_replicated_group() -> ReplicatedGroup:
    return _REPLICATED


def get_p_tp_group() -> GroupCoordinator:
    assert _P_TP is not None, "distributed prefill tensor parallel group is not initialized"
    return _P_TP


def get_kvpp_group() -> GroupCoordinator:
    assert _KVPP is not None, "KV layer parallel group is not initialized"
    return _KVPP


def destroy_ascend_model_parallel():
    global _KVPP
    if _KVPP:
        _KVPP.destroy()
    _KVPP = None

    global _MC2
    if _MC2:
        _MC2.destroy()
    _MC2 = None

    global _MLP_TP, _LMTP, _EMBED_TP, _OTP, _QKV_IPROJ_TP, _GPROJ_TP, _SHARED_EXPERT_TP
    _UPSTREAM_TP_GROUPS.clear()
    seen = set()
    for group in (_MLP_TP, _LMTP, _EMBED_TP, _OTP, _QKV_IPROJ_TP, _GPROJ_TP, _SHARED_EXPERT_TP):
        if group is not None and id(group) not in seen:
            group.destroy()
            seen.add(id(group))
    _MLP_TP = _LMTP = _EMBED_TP = _OTP = _QKV_IPROJ_TP = _GPROJ_TP = _SHARED_EXPERT_TP = None

    global _P_TP
    if _P_TP:
        _P_TP.destroy()
    _P_TP = None


def get_global_rank(parallel_config: ParallelConfig | None = None) -> int:
    """Return a globally unique rank for the current worker across all parallel
     dimensions (TP/PP/CP/DP), compatible with both dense and MoE models.

     vLLM does not expose a single ready-to-use cross-DP global rank:
       - For dense models each DP rank is launched as an independent DP=1 engine,
         so ``data_parallel_rank`` is reset to 0 and ``get_world_group()`` only
         spans one replica (``rank_in_group`` is the local rank in the replica).
       - For MoE DP / external_launcher the world group spans all DP ranks, so
         ``rank_in_group`` already encodes the DP offset.

     ``data_parallel_index`` always keeps the true DP rank (it is never reset),
     and ``rank_in_group % replica_size`` yields the local rank within a replica
     in both cases, so the formula below is correct everywhere. It mirrors vLLM's
     own ``data_parallel_rank * world_size + rank`` (see
     vllm/distributed/parallel_state.py).

    Note: DCP (decode context parallel) reuses the TP NPUs and EP overlays
    TP/DP, so neither adds new ranks and they are intentionally excluded from
    ``replica_size``.
    """
    if parallel_config is None:
        parallel_config = get_current_vllm_config().parallel_config
    # Number of NPUs in a single DP replica (TP * PP * prefill-CP).
    replica_size = (
        parallel_config.tensor_parallel_size
        * parallel_config.pipeline_parallel_size
        * parallel_config.prefill_context_parallel_size
    )
    rank_in_replica = get_world_group().rank_in_group % replica_size
    return parallel_config.data_parallel_index * replica_size + rank_in_replica
