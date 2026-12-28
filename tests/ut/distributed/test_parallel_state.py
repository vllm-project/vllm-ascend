from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import ParallelConfig

from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.distributed import parallel_state
from vllm_ascend.distributed.parallel_state import (
    _LMTP,
    _MC2,
    _OTP,
    _P_TP,
    destroy_ascend_model_parallel,
    get_global_rank,
    get_lmhead_tp_group,
    get_mc2_group,
    get_otp_group,
    get_p_tp_group,
    init_ascend_model_parallel,
)


@pytest.fixture
def parallel_config():
    return ParallelConfig(
        data_parallel_size=2,
        tensor_parallel_size=4,
        pipeline_parallel_size=2,
    )


@pytest.fixture
def mock_distributed():
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=16),
        patch("torch.distributed.get_backend", return_value="nccl"),
        patch("vllm_ascend.distributed.parallel_state.get_world_group") as mock_group,
    ):
        mock_group.return_value.local_rank = 0
        mock_group.return_value.device_group = MagicMock()
        yield


@pytest.mark.parametrize("otp_size", [0, 1, 2])
@pytest.mark.parametrize("shared_size", [0, 1, 2])
def test_init_ascend_model_parallel(mock_distributed, parallel_config, otp_size, shared_size):
    mock_ascend_config = MagicMock()
    mock_ascend_config.kvpp_config.size = 1
    mock_ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size = 2
    mock_ascend_config.finegrained_tp_config.oproj_tensor_parallel_size = otp_size
    mock_ascend_config.finegrained_tp_config.embedding_tensor_parallel_size = 2
    mock_ascend_config.finegrained_tp_config.mlp_tensor_parallel_size = 2
    mock_ascend_config.finegrained_tp_config.qkv_iproj_tensor_parallel_size = 1
    mock_ascend_config.finegrained_tp_config.gproj_tensor_parallel_size = 1
    mock_ascend_config.finegrained_tp_config.shared_expert_tensor_parallel_size = shared_size
    mock_ascend_config.pd_tp_ratio = 2
    mock_ascend_config.num_head_replica = 0
    mock_ascend_config.pd_head_ratio = 2
    mock_ascend_config.enable_context_parallel = False
    mock_vllm_config = MagicMock()
    mock_vllm_config.kv_transfer_config.is_kv_producer = True
    with (
        patch("vllm_ascend.distributed.parallel_state.model_parallel_initialized", return_value=False),
        patch("vllm_ascend.distributed.parallel_state.init_model_parallel_group"),
        patch("vllm_ascend.distributed.parallel_state.get_current_vllm_config", return_value=mock_vllm_config),
        patch("vllm_ascend.distributed.parallel_state.get_ascend_config", return_value=mock_ascend_config),
        patch("vllm_ascend.utils.get_ascend_config", return_value=mock_ascend_config),
    ):
        init_ascend_model_parallel(parallel_config)

        from vllm_ascend.distributed.parallel_state import get_mlp_tp_group, get_shared_expert_tp_group

        if shared_size > 1:
            assert get_shared_expert_tp_group() is get_mlp_tp_group()
        else:
            with pytest.raises(AssertionError, match="shared-expert TP group is not initialized"):
                get_shared_expert_tp_group()
        mc2_group = get_mc2_group()
        lmheadtp_group = get_lmhead_tp_group()
        if otp_size > 1:
            assert get_otp_group() is not None
        else:
            with pytest.raises(AssertionError, match="output tensor parallel group is not initialized"):
                get_otp_group()
        p_tp_group = get_p_tp_group()
        assert mc2_group is not None
        assert lmheadtp_group is not None
        assert p_tp_group is not None

        destroy_ascend_model_parallel()
        assert _MC2 is None
        assert _LMTP is None
        assert _OTP is None
        assert _P_TP is None


@pytest.mark.parametrize("size", [2, 4, 8])
def test_qkv_iproj_groups_partition_dp_ranks(mock_distributed, monkeypatch, size):
    config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1),
        pd_tp_ratio=1,
        pd_head_ratio=1,
        finegrained_tp_config=FinegrainedTPConfig(qkv_iproj_tensor_parallel_size=size),
    )
    parallel = ParallelConfig(tensor_parallel_size=1, data_parallel_size=8)
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(parallel_state, "get_ascend_config", lambda: config)
    monkeypatch.setattr(parallel_state, "model_parallel_initialized", lambda: False)
    with patch.object(parallel_state, "init_model_parallel_group") as create:
        init_ascend_model_parallel(parallel)
        call = next(call for call in create.call_args_list if call.kwargs.get("group_name") == "qkv_iproj_tp")
        assert call.args[0] == [list(range(start, start + size)) for start in range(0, 8, size)]
        assert parallel_state.get_qkv_iproj_tp_group() is create.return_value
        destroy_ascend_model_parallel()
        with pytest.raises(AssertionError, match="QKV input projection tensor parallel group is not initialized"):
            parallel_state.get_qkv_iproj_tp_group()


@pytest.mark.parametrize(
    "parallel_kwargs, world_size, group_name, expected_groups",
    [
        (
            dict(tensor_parallel_size=2, data_parallel_size=2, pipeline_parallel_size=2),
            8,
            "otp",
            [[0, 4], [1, 5], [2, 6], [3, 7]],
        ),
        (
            dict(tensor_parallel_size=1, data_parallel_size=2, prefill_context_parallel_size=2),
            4,
            "lmheadtp",
            [[0, 2], [1, 3]],
        ),
    ],
)
def test_finegrained_tp_groups_follow_the_global_rank_layout(
    mock_distributed, monkeypatch, parallel_kwargs, world_size, group_name, expected_groups
):
    config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1),
        pd_tp_ratio=1,
        pd_head_ratio=1,
        finegrained_tp_config=FinegrainedTPConfig(
            oproj_tensor_parallel_size=2 if group_name == "otp" else 1,
            lmhead_tensor_parallel_size=2 if group_name == "lmheadtp" else 1,
        ),
    )
    parallel = ParallelConfig(**parallel_kwargs)
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_ascend_config", lambda: config)
    monkeypatch.setattr(parallel_state, "model_parallel_initialized", lambda: False)
    with patch.object(parallel_state, "init_model_parallel_group") as create:
        init_ascend_model_parallel(parallel)
        call = next(call for call in create.call_args_list if call.kwargs.get("group_name") == group_name)
        assert call.args[0] == expected_groups
        assert sorted(rank for group in call.args[0] for rank in group) == list(range(world_size))
        destroy_ascend_model_parallel()


def _expected_finegrained_tp_groups(external_dp, dp, pp, pcp, tp, group_size):
    """Build expected groups from the global (ExternalDP, DP, PP, PCP, TP) rank layout."""

    def rank(ext, d, p, c, t):
        return (((ext * dp + d) * pp + p) * pcp + c) * tp + t

    groups = []
    for ext in range(external_dp):
        for p in range(pp):
            for c in range(pcp):
                for d_start in range(0, dp, group_size):
                    for t in range(tp):
                        groups.append([rank(ext, d, p, c, t) for d in range(d_start, d_start + group_size)])
    return groups


def test_finegrained_tp_groups_cover_all_parallel_axes(mock_distributed, monkeypatch):
    # Every axis of the global (ExternalDP, DP, PP, PCP, TP) layout is active.
    # Two distinct fine-grained TP sizes exercise two separate group names.
    external_dp, dp, pp, pcp, tp = 2, 4, 2, 2, 2
    world_size = external_dp * dp * pp * pcp * tp
    config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1),
        pd_tp_ratio=1,
        pd_head_ratio=1,
        finegrained_tp_config=FinegrainedTPConfig(
            lmhead_tensor_parallel_size=2,
            embedding_tensor_parallel_size=4,
        ),
    )
    parallel = ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
    )
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_ascend_config", lambda: config)
    monkeypatch.setattr(parallel_state, "model_parallel_initialized", lambda: False)
    with patch.object(parallel_state, "init_model_parallel_group") as create:
        init_ascend_model_parallel(parallel)
        finegrained_calls = [
            (call.kwargs.get("group_name"), call.args[0])
            for call in create.call_args_list
            if call.kwargs.get("group_name") in {"lmheadtp", "emtp"}
        ]
        assert [name for name, _ in finegrained_calls] == ["lmheadtp", "emtp"]
        for (group_name, groups), group_size in zip(finegrained_calls, (2, 4)):
            assert groups == _expected_finegrained_tp_groups(external_dp, dp, pp, pcp, tp, group_size), group_name
            assert all(len(group) == group_size for group in groups), group_name
            # Every global rank belongs to exactly one group under this group name.
            assert sorted(rank for group in groups for rank in group) == list(range(world_size)), group_name
        destroy_ascend_model_parallel()


def _build_parallel_config(
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    prefill_context_parallel_size=1,
    data_parallel_index=0,
):
    return SimpleNamespace(
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        prefill_context_parallel_size=prefill_context_parallel_size,
        data_parallel_index=data_parallel_index,
    )


@pytest.mark.parametrize(
    "parallel_config_kwargs, rank_in_group, expected",
    [
        # No parallelism at all (single card): replica_size == 1.
        (dict(tensor_parallel_size=1), 0, 0),
        # TP only: rank_in_group is the local rank within the single replica.
        (dict(tensor_parallel_size=4), 0, 0),
        (dict(tensor_parallel_size=4), 3, 3),
        # Dense DP: world group spans one replica, rank_in_group is local and
        # data_parallel_index supplies the DP offset.
        (dict(tensor_parallel_size=4, data_parallel_index=0), 2, 2),
        (dict(tensor_parallel_size=4, data_parallel_index=1), 2, 6),
        # MoE DP / external_launcher: world group spans all DP ranks, so
        # rank_in_group is already global; the modulo strips the DP offset and
        # data_parallel_index re-adds it (result equals rank_in_group).
        (dict(tensor_parallel_size=4, data_parallel_index=1), 6, 6),
        (dict(tensor_parallel_size=4, data_parallel_index=1), 7, 7),
        # TP * PP * prefill-CP all contribute to replica_size; DCP/EP do not.
        (dict(tensor_parallel_size=2, pipeline_parallel_size=2, data_parallel_index=1), 1, 5),
        (
            dict(
                tensor_parallel_size=2, pipeline_parallel_size=2, prefill_context_parallel_size=2, data_parallel_index=1
            ),
            3,
            11,
        ),
    ],
)
def test_get_global_rank(parallel_config_kwargs, rank_in_group, expected):
    parallel_config = _build_parallel_config(**parallel_config_kwargs)
    with patch("vllm_ascend.distributed.parallel_state.get_world_group") as mock_group:
        mock_group.return_value.rank_in_group = rank_in_group
        assert get_global_rank(parallel_config) == expected


def test_get_global_rank_defaults_to_current_config():
    parallel_config = _build_parallel_config(tensor_parallel_size=4, data_parallel_index=1)
    mock_vllm_config = MagicMock()
    mock_vllm_config.parallel_config = parallel_config
    with (
        patch(
            "vllm_ascend.distributed.parallel_state.get_current_vllm_config",
            return_value=mock_vllm_config,
        ),
        patch("vllm_ascend.distributed.parallel_state.get_world_group") as mock_group,
    ):
        mock_group.return_value.rank_in_group = 3
        # data_parallel_index(1) * replica_size(4) + 3 == 7
        assert get_global_rank() == 7


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_kvpp_group_stays_inside_pipeline_stage(monkeypatch, size, pcp_size):
    from vllm_ascend.distributed import parallel_state

    for name in ("_KVPP", "_MC2", "_P_TP", "_OTP", "_LMTP", "_EMBED_TP", "_MLP_TP"):
        monkeypatch.setattr(parallel_state, name, None)
    config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=size),
        pd_tp_ratio=1,
        pd_head_ratio=1,
        finegrained_tp_config=SimpleNamespace(
            oproj_tensor_parallel_size=0,
            lmhead_tensor_parallel_size=0,
            embedding_tensor_parallel_size=0,
            mlp_tensor_parallel_size=0,
            qkv_iproj_tensor_parallel_size=1,
            gproj_tensor_parallel_size=1,
            shared_expert_tensor_parallel_size=1,
        ),
    )
    calls, groups = {}, {}

    def init_group(ranks, local_rank, backend, *, group_name):
        calls[group_name] = (ranks, local_rank, backend)
        groups[group_name] = MagicMock()
        return groups[group_name]

    monkeypatch.setattr(parallel_state.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(parallel_state.torch.distributed, "get_backend", lambda _: "hccl")
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(local_rank=4, device_group=object()))
    monkeypatch.setattr(parallel_state, "get_ascend_config", lambda: config)
    monkeypatch.setattr(parallel_state, "init_model_parallel_group", init_group)
    parallel_state.init_ascend_model_parallel(
        SimpleNamespace(
            tensor_parallel_size=4 // pcp_size,
            pipeline_parallel_size=2,
            data_parallel_size=1,
            prefill_context_parallel_size=pcp_size,
        )
    )
    if size == 1:
        assert "kvpp" not in calls
        assert parallel_state._KVPP is None
    else:
        assert calls["kvpp"] == ([[0, 1, 2, 3], [4, 5, 6, 7]], 4, "hccl")
        assert parallel_state.get_kvpp_group() is groups["kvpp"]
        assert groups["kvpp"] is not groups["mc2"]
    parallel_state.destroy_ascend_model_parallel()
    if size > 1:
        groups["kvpp"].destroy.assert_called_once_with()
    assert parallel_state._KVPP is None


@pytest.mark.parametrize("shared,pcp", [(False, 2), (True, 2), (True, 1)])
@pytest.mark.parametrize("shard_size", [1, 4])
def test_engram_dp_pcp_group_reuses_upstream_node_partition(monkeypatch, shared, pcp, shard_size):
    from vllm_ascend.distributed import parallel_state

    for name in ("_KVPP", "_MC2", "_P_TP", "_OTP", "_LMTP", "_EMBED_TP", "_MLP_TP"):
        monkeypatch.setattr(parallel_state, name, None)
    config = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1),
        pd_tp_ratio=1,
        pd_head_ratio=1,
        finegrained_tp_config=SimpleNamespace(
            oproj_tensor_parallel_size=0,
            lmhead_tensor_parallel_size=0,
            embedding_tensor_parallel_size=0,
            mlp_tensor_parallel_size=0,
            qkv_iproj_tensor_parallel_size=1,
            gproj_tensor_parallel_size=1,
            shared_expert_tensor_parallel_size=1,
        ),
    )
    upstream = parallel_state.vllm_parallel_state
    for name in ("_ENGRAM_DP", "_TP", "_ETP", "_DCP", "_PCP", "_PP", "_DP", "_EP", "_EPLB"):
        monkeypatch.setattr(upstream, name, None)
    node_partition = MagicMock(return_value=shard_size)
    monkeypatch.setattr(upstream, "_engram_dp_shard_size", node_partition)
    init_group = MagicMock(side_effect=lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(parallel_state.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(parallel_state.torch.distributed, "get_backend", lambda _: "hccl")
    monkeypatch.setattr(parallel_state, "get_world_group", lambda: SimpleNamespace(local_rank=0, device_group=object()))
    monkeypatch.setattr(parallel_state, "get_ascend_config", lambda: config)
    monkeypatch.setattr(parallel_state, "init_model_parallel_group", init_group)
    topology = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        data_parallel_size=4 // pcp,
        prefill_context_parallel_size=pcp,
    )
    engram = SimpleNamespace(dp_shared_memory=shared)
    parallel_state.init_ascend_model_parallel(topology, engram)
    node_partition.assert_called_once_with(8, 4, 2)
    group = upstream.get_engram_dp_group()
    if shard_size > 1:
        assert init_group.call_args_list[0].args == ([[0, 2, 4, 6], [1, 3, 5, 7]], 0, "gloo" if shared else "hccl")
        assert init_group.call_args_list[0].kwargs == {"group_name": "edp", "use_device_communicator": not shared}
        assert group is not None
    else:
        assert upstream.get_engram_dp_group() is None
        assert all(call.kwargs["group_name"] != "edp" for call in init_group.call_args_list)
    parallel_state.destroy_ascend_model_parallel()
    assert upstream.get_engram_dp_group() is group
    if group is not None:
        group.destroy.assert_not_called()
    upstream.destroy_model_parallel()
    assert upstream.get_engram_dp_group() is None
    if group is not None:
        group.destroy.assert_called_once_with()
    parallel_state.init_ascend_model_parallel(topology, engram)
    if shard_size > 1:
        assert upstream.get_engram_dp_group() is not None
        assert upstream.get_engram_dp_group() is not group
    parallel_state.destroy_ascend_model_parallel()
    upstream.destroy_model_parallel()
