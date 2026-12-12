# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from .conftest import load_rfork_helpers
from .rfork_test_support import _load_module

WORLD_SIZE = 4
LAST_STAGE = [2, 3]
TIMEOUT = timedelta(seconds=30)


def _config(pp_size=2, is_moe=True):
    target = SimpleNamespace(is_moe=is_moe, runner_type="generate")
    return SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(
            target_model_config=target,
            target_parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        engram_config=object(),
    )


@pytest.mark.parametrize(("pp_size", "is_moe"), [(1, True), (2, False)])
def test_draft_keeps_world_group_without_moe_pipeline(rfork_helpers, monkeypatch, pp_size, is_moe):
    world = SimpleNamespace(world_size=WORLD_SIZE, cpu_group=object())
    monkeypatch.setattr(sys.modules["vllm.distributed.parallel_state"], "get_world_group", lambda: world)
    coordinator = rfork_helpers.loader._RForkLoadCoordinator(
        _config(pp_size, is_moe), SimpleNamespace(runner_type="draft")
    )
    assert coordinator.group is world.cpu_group
    assert coordinator.size == WORLD_SIZE


@pytest.mark.parametrize("error", [AssertionError("uninitialized"), None], ids=["uninitialized", "missing"])
def test_draft_requires_stage_group(rfork_helpers, monkeypatch, error):
    loader = rfork_helpers.loader
    monkeypatch.setattr(loader, "get_ep_group", Mock(side_effect=error, return_value=None))
    with pytest.raises(loader._RForkLoadAborted, match="EP group") as failure:
        loader._RForkLoadCoordinator(_config(), SimpleNamespace(runner_type="draft"))
    assert failure.value.__cause__ is error


def test_single_rank_draft_skips_collectives(rfork_helpers, monkeypatch):
    loader = rfork_helpers.loader
    monkeypatch.setattr(loader, "get_ep_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: pytest.fail("unexpected collective"))
    coordinator = loader._RForkLoadCoordinator(_config(), SimpleNamespace(runner_type="draft"))
    with coordinator.stage("transfer"):
        assert coordinator.reuse_shared_weights(True)


def _run_pipeline_rank(rank, rendezvous):
    from vllm import config as vllm_config
    from vllm.distributed import parallel_state

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=WORLD_SIZE, timeout=TIMEOUT)
    try:
        with pytest.MonkeyPatch.context() as patch:
            # Let vLLM assign the ranks for PP=2, PCP=2. Only the EP CPU
            # communicator is needed for the draft collectives.
            def init_group(group_ranks, local_rank, backend, *, group_name, **kwargs):
                if group_name != "ep":
                    return Mock()
                ranks = next(ranks for ranks in group_ranks if rank in ranks)
                group = dist.new_group(ranks, backend=backend, timeout=TIMEOUT, use_local_synchronization=True)
                return SimpleNamespace(
                    cpu_group=group, world_size=dist.get_world_size(group), rank_in_group=dist.get_rank(group)
                )

            topology = SimpleNamespace(
                model_config=SimpleNamespace(is_moe=True),
                parallel_config=SimpleNamespace(
                    data_parallel_size=1, enable_elastic_ep=False, enable_eplb=False, use_all2all=False
                ),
                engram_config=None,
            )
            world = SimpleNamespace(world_size=WORLD_SIZE, cpu_group=dist.group.WORLD, local_rank=rank)
            patch.setattr(vllm_config, "get_current_vllm_config", lambda: topology)
            patch.setattr(parallel_state, "get_world_group", lambda: world)
            patch.setattr(parallel_state, "init_model_parallel_group", init_group)
            parallel_state.initialize_model_parallel(
                pipeline_model_parallel_size=2, prefill_context_model_parallel_size=2, backend="gloo"
            )
            ep = parallel_state.get_ep_group()
            assert dist.get_process_group_ranks(ep.cpu_group) == (LAST_STAGE if rank in LAST_STAGE else [0, 1])

            _load_module(patch, "vllm_ascend.model_loader.rfork.local_weights", "local_weights.py")
            loader = load_rfork_helpers(patch).loader
            patch.setattr(sys.modules["vllm.distributed.parallel_state"], "get_world_group", lambda: world)
            patch.setattr(loader, "get_ep_group", parallel_state.get_ep_group)
            patch.setattr(loader, "get_pp_group", lambda: SimpleNamespace(world_size=1))
            config = _config()
            main = loader._RForkLoadCoordinator(config, config.model_config)
            assert main.group is world.cpu_group
            with main.stage("session setup"):
                pass
            if rank in LAST_STAGE:
                draft = loader._RForkLoadCoordinator(config, SimpleNamespace(runner_type="draft"))
                assert draft.group is ep.cpu_group
                assert draft.reuse_shared_weights(True)
                with pytest.raises(loader._RForkLoadAborted, match="reuse"):
                    draft.reuse_shared_weights(rank == LAST_STAGE[0])
                with pytest.raises(RuntimeError, match="transfer") as failure, draft.stage("transfer"):
                    if rank == LAST_STAGE[0]:
                        raise RuntimeError("transfer failed")
                assert not isinstance(failure.value, loader._RForkLoadAborted)
                with (
                    pytest.raises(loader._RForkLoadAborted, match="construction"),
                    draft.stage("construction", fallback=False),
                ):
                    if rank == LAST_STAGE[0]:
                        raise RuntimeError("construction failed")
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_only_last_pipeline_stage_coordinates_draft(tmp_path):
    mp.spawn(_run_pipeline_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=WORLD_SIZE)
