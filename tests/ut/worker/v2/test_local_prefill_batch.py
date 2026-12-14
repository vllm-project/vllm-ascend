# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.worker.v2 import model_runner


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(model_runner, "is_deepseek_v41", lambda _: True)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=8),
        kv_transfer_config=None,
        model_config=SimpleNamespace(enforce_eager=True, hf_config=None),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    return SimpleNamespace(
        vllm_config=cfg,
        ascend_config=SimpleNamespace(enable_standalone_prefill_local_batch=True),
        model_state=SimpleNamespace(decoder_replay_state=SimpleNamespace(local_batch_dp_only=True)),
        _prefill_mega_ready=Mock(return_value=True),
    )


@pytest.mark.parametrize(
    "requested,ready,peer_votes,enabled",
    [(True, True, 7, True), (True, True, 6, False), (True, False, 7, False), (False, True, 7, False)],
)
def test_local_batch_requires_unanimous_vote(runner, monkeypatch, requested, ready, peer_votes, enabled):
    dp = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=object())
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: dp)
    runner.ascend_config.enable_standalone_prefill_local_batch = requested
    runner._prefill_mega_ready.return_value = ready

    def vote(value, group):
        assert group is dp.cpu_group
        assert value.tolist() == [int(requested and ready)]
        value.add_(peer_votes)

    reduce = Mock(side_effect=vote)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    model_runner.NPUModelRunner._configure_local_prefill_batch(runner)
    reduce.assert_called_once()
    assert runner.model_state.decoder_replay_state.local_batch_dp_only is enabled


@pytest.mark.parametrize("unsupported", ["connector", "graph", "non_eager", "dp_size"])
def test_unsupported_deployment_keeps_batch_exchange(runner, monkeypatch, unsupported):
    cfg = runner.vllm_config
    if unsupported == "connector":
        cfg.kv_transfer_config = object()
    elif unsupported == "graph":
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    elif unsupported == "non_eager":
        cfg.model_config.enforce_eager = False
    else:
        cfg.parallel_config.data_parallel_size = 4

    reduce = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    model_runner.NPUModelRunner._configure_local_prefill_batch(runner)
    reduce.assert_not_called()
    runner._prefill_mega_ready.assert_not_called()
    assert not runner.model_state.decoder_replay_state.local_batch_dp_only
