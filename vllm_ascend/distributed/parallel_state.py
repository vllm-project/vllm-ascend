from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from vllm.config import ParallelConfig, get_current_vllm_config
from vllm.distributed import parallel_state as vllm_parallel_state
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    Handle,
    TensorMetadata,
    _RetainedHandle,
    _split_tensor_dict,
    get_world_group,
    init_model_parallel_group,
)

from vllm_ascend.ascend_config import get_ascend_config

if TYPE_CHECKING:
    from vllm.config import EngramConfig

# Currently, mc2 op need their own group coordinator.
_MC2: GroupCoordinator | None = None

# Module specific tensor parallel groups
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


class BatchedPPTransport:
    def __init__(self, pp: GroupCoordinator) -> None:
        self.pp = pp
        self.warmup()

    def warmup(self) -> None:
        # Only two neighbors participate in a batch. Initialize the communicator
        # on every PP rank before the first point-to-point operation.
        dist.barrier(group=self.pp.device_group)

    def _submit(self, tensors: list[torch.Tensor], peer: int, *, send: bool) -> list[Handle]:
        op = dist.isend if send else dist.irecv
        rank = self.pp.ranks[peer]
        handles: list[Handle] = []
        device_tensors = []
        for tensor in tensors:
            if tensor.is_cpu:
                handles.append(op(tensor, rank, group=self.pp.cpu_group))
            else:
                device_tensors.append(tensor)

        group = self.pp.device_group
        if len(device_tensors) > 1:
            ops = [dist.P2POp(op, tensor, rank, group=group) for tensor in device_tensors]
            handles.extend(dist.batch_isend_irecv(ops))
        elif device_tensors:
            handles.append(op(device_tensors[0], rank, group=group))
        return handles

    def _tp_slice(self, key: str, tensor: torch.Tensor, tp: GroupCoordinator | None) -> torch.Tensor:
        if tp is not None and self.pp._should_use_all_gather(key, tensor.numel(), tp, None):
            return tensor.reshape(tp.world_size, -1)[tp.rank_in_group]
        return tensor

    def isend_tensor_dict(
        self, tensor_dict: dict[str, Any], *, all_gather_group: GroupCoordinator | None
    ) -> list[Handle]:
        dst = self.pp.rank_in_group + 1
        metadata, _ = _split_tensor_dict(tensor_dict)
        handles = [self.pp.isend_object(metadata, dst=dst)]
        # HCCL transfers a flat buffer, and the metadata carries no strides.
        tensors = [
            self._tp_slice(key, value, all_gather_group).contiguous()
            for key, value in tensor_dict.items()
            if isinstance(value, torch.Tensor) and value.numel()
        ]
        handles.extend(self._submit(tensors, dst, send=True))
        # Retain the actual wire buffers, including copies of strided slices.
        return [_RetainedHandle(handles, tuple(tensors))]

    def irecv_tensor_dict(
        self, *, all_gather_group: GroupCoordinator | None
    ) -> tuple[dict[str, Any], list[Handle], list[Callable[[], None]]]:
        src = self.pp.rank_in_group - 1
        data: dict[str, Any] = {}
        tensors = []
        postprocess: list[Callable[[], None]] = []
        for key, value in self.pp.recv_object(src=src):
            if not isinstance(value, TensorMetadata):
                data[key] = value
                continue
            full = torch.empty(value.size, dtype=value.dtype, device=value.device)
            if not full.numel():
                data[key] = full
                continue
            tensor = self._tp_slice(key, full, all_gather_group)
            tensors.append(tensor)
            data[key] = tensor
            if tensor is full:
                continue

            def gather(key: str = key, shape: torch.Size = full.shape) -> None:
                assert all_gather_group is not None
                data[key] = all_gather_group.all_gather(data[key], dim=0).reshape(shape)

            postprocess.append(gather)

        return data, self._submit(tensors, src, send=False), postprocess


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

    if otp_size > 1:
        _OTP = _create_or_get_group(otp_size, "otp")
    if lmhead_tp_size > 1:
        _LMTP = _create_or_get_group(lmhead_tp_size, "lmheadtp")
    if embedding_tp_size > 1:
        _EMBED_TP = _create_or_get_group(embedding_tp_size, "emtp")
    if mlp_tp_size > 1:
        _MLP_TP = _create_or_get_group(mlp_tp_size, "mlptp")
    if shared_tp_size > 1:
        _SHARED_EXPERT_TP = _create_or_get_group(shared_tp_size, "shared_expert_tp")
    if qkv_iproj_tp_size > 1:
        _QKV_IPROJ_TP = _create_or_get_group(qkv_iproj_tp_size, "qkv_iproj_tp")
    if gproj_tp_size > 1:
        _GPROJ_TP = _create_or_get_group(gproj_tp_size, "gproj_tp")


def model_parallel_initialized():
    return _MC2 is not None


def get_mc2_group() -> GroupCoordinator:
    assert _MC2 is not None, "mc2 group is not initialized"
    return _MC2


def get_mlp_tp_group() -> GroupCoordinator:
    assert _MLP_TP is not None, "mlp group is not initialized"
    return _MLP_TP


def get_shared_expert_tp_group() -> GroupCoordinator:
    assert _SHARED_EXPERT_TP is not None, "shared-expert TP group is not initialized"
    return _SHARED_EXPERT_TP


def get_otp_group() -> GroupCoordinator:
    assert _OTP is not None, "output tensor parallel group is not initialized"
    return _OTP


def get_lmhead_tp_group() -> GroupCoordinator:
    assert _LMTP is not None, "lm head tensor parallel group is not initialized"
    return _LMTP


def get_embed_tp_group() -> GroupCoordinator:
    assert _EMBED_TP is not None, "emtp group is not initialized"
    return _EMBED_TP


def get_qkv_iproj_tp_group() -> GroupCoordinator:
    assert _QKV_IPROJ_TP is not None, "QKV input projection tensor parallel group is not initialized"
    return _QKV_IPROJ_TP


def get_gproj_tp_group() -> GroupCoordinator:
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
