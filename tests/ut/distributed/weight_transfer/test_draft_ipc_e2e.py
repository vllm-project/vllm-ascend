# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU checks for the two IPC producers used by draft weight-transfer E2E tests."""

import os
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch

from tests.e2e.common.rlhf.weight_transfer import draft, npu_ipc
from tests.e2e.common.rlhf.weight_transfer.case import QWEN3_EAGLE3_CASE

UPDATE_PLAN = (("draft", 101), ("draft", 202))


def test_draft_ipc_sets_serialization_and_graph_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(npu_ipc.torch.npu, "device_count", lambda: 2)
    monkeypatch.setattr(npu_ipc, "INFERENCE_DEVICE_INDEX", 0)
    observed = []
    monkeypatch.setattr(
        npu_ipc,
        "run_draft_weight_transfer",
        lambda *args, **kwargs: observed.append(
            (os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"], kwargs["enforce_eager"], kwargs["draft_only"])
        ),
    )

    npu_ipc.run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, object())

    assert observed == [("1", False, True)]


@pytest.mark.parametrize("stale_restore", [False, True])
def test_draft_only_runner_checks_restoration_with_two_server_starts(monkeypatch, tmp_path, stale_restore):
    checkpoints, started, sent = {}, [], []

    def make_source(case, device, *, seed, draft_case, draft_seed):
        return SimpleNamespace(seed=seed, draft_source=SimpleNamespace(seed=draft_seed))

    @contextmanager
    def checkpoint(source):
        path = str(tmp_path / f"checkpoint-{source.seed}-{source.draft_source.seed}")
        checkpoints[path] = source
        yield path

    @contextmanager
    def server(checkpoint, **kwargs):
        model = SimpleNamespace(seed=checkpoints[checkpoint].draft_source.seed)
        started.append(model.seed)
        yield model

    def observe(server, case, **kwargs):
        snapshots = [
            {
                role: {"weight": {"digest": str(server.seed if role == "draft" else 0), "data_ptr": rank}}
                for role in ("target", "draft")
            }
            for rank in range(2)
        ]
        observation = {
            "parameters": [draft.parameter_digests(snapshot) for snapshot in snapshots],
            "generation": [server.seed],
            "draft_outputs": [[server.seed]],
            "context_projections": [{}, {}],
        }
        return snapshots, observation, {"projection_addresses": [{}, {}]}

    @contextmanager
    def transfer_context(server, updates):
        def send(role, source):
            assert role == "draft"
            sent.append(source.seed)
            if not (stale_restore and source.seed == 0):
                server.seed = source.seed

        yield send

    monkeypatch.setattr(draft.envs, "VLLM_USE_MODELSCOPE", False)
    monkeypatch.setattr(
        draft,
        "torch",
        SimpleNamespace(npu=SimpleNamespace(set_device=MagicMock()), device=lambda *_: torch.device("cpu")),
    )
    monkeypatch.setattr(draft, "FixedRandomWeightSource", make_source)
    monkeypatch.setattr(draft, "fixed_startup_checkpoint", checkpoint)
    monkeypatch.setattr(draft, "rlhf_server", server)
    monkeypatch.setattr(draft, "draft_serve_args", MagicMock(return_value=[]))
    monkeypatch.setattr(draft, "wait_for_free_device_memory", MagicMock())
    monkeypatch.setattr(draft, "collect_draft_observation", observe)
    monkeypatch.setattr(draft, "post_control", MagicMock())
    monkeypatch.setattr(draft, "_worker_results", MagicMock(return_value=[QWEN3_EAGLE3_CASE.draft_architecture] * 2))
    expected = (
        pytest.raises(AssertionError, match="draft update 2 differs from startup") if stale_restore else nullcontext()
    )
    with expected:
        draft.run_draft_weight_transfer(
            tmp_path,
            monkeypatch,
            enforce_eager=True,
            speculative_case=QWEN3_EAGLE3_CASE,
            backend="npu_ipc",
            tensor_parallel_size=2,
            inference_device_index=0,
            trainer_device_index=0,
            transfer_context=transfer_context,
            draft_only=True,
        )
    assert started == [1, 0]
    assert sent == [1, 0]


@pytest.fixture
def ipc_runtime(monkeypatch):
    """Replace device, process, HTTP and collective boundaries without starting them."""
    events = []
    client = SimpleNamespace(is_draft=False)
    engine = MagicMock()
    engine.send_weights.side_effect = lambda: events.append(("send", client.is_draft, engine.source))
    trainer_factory = MagicMock(return_value=engine)
    process = MagicMock()
    process.is_alive.return_value = False
    peer = SimpleNamespace(join=MagicMock(return_value=True), processes=[process])
    spawn = MagicMock(return_value=peer)
    distributed = SimpleNamespace(
        init_process_group=MagicMock(),
        barrier=MagicMock(side_effect=lambda: events.append("barrier")),
        is_initialized=MagicMock(return_value=True),
        destroy_process_group=MagicMock(),
    )
    npu = SimpleNamespace(
        set_device=MagicMock(),
        empty_cache=MagicMock(side_effect=lambda: events.append("release")),
    )
    cpu_device = torch.device("cpu")
    mock_torch = SimpleNamespace(npu=npu, device=MagicMock(return_value=cpu_device))
    client_factory = MagicMock(return_value=client)
    first_device_index = 4
    port = 23456
    monkeypatch.setattr(npu_ipc, "torch", mock_torch)
    monkeypatch.setattr(npu_ipc, "dist", distributed)
    monkeypatch.setattr(npu_ipc, "mp", SimpleNamespace(spawn=spawn))
    monkeypatch.setattr(npu_ipc, "get_open_port", MagicMock(return_value=port))
    monkeypatch.setattr(npu_ipc, "WeightUpdateClient", client_factory)
    monkeypatch.setattr(npu_ipc, "_create_draft_ipc_trainer", trainer_factory)
    monkeypatch.setattr(npu_ipc, "INFERENCE_DEVICE_INDEX", first_device_index)
    return SimpleNamespace(
        events=events,
        client=client,
        client_factory=client_factory,
        engine=engine,
        trainer_factory=trainer_factory,
        process=process,
        peer=peer,
        spawn=spawn,
        distributed=distributed,
        torch=mock_torch,
        first_device_index=first_device_index,
        cpu_device=cpu_device,
        case=SimpleNamespace(draft=object(), target=object()),
        updates=tuple(
            (role, SimpleNamespace(seed=seed), label) for (role, seed), label in zip(UPDATE_PLAN, ("D1", "D0"))
        ),
        server=SimpleNamespace(url_root="http://unused-server"),
        rendezvous=f"tcp://127.0.0.1:{port}",
    )


def test_draft_ipc_peer_rebuilds_each_update_on_its_rollout_device(monkeypatch, ipc_runtime):
    runtime = ipc_runtime
    sources = []

    def make_source(case, device, *, seed):
        source = SimpleNamespace(case=case, device=device, seed=seed)
        sources.append(source)
        return source

    source_factory = MagicMock(side_effect=make_source)
    monkeypatch.setattr(npu_ipc, "FixedRandomWeightSource", source_factory)

    npu_ipc._draft_ipc_trainer_peer(0, runtime.case, UPDATE_PLAN, runtime.server.url_root, runtime.rendezvous)

    # Spawn's local rank 0 is global rank 1, on the second rollout worker's NPU.
    peer_rank = 1
    device_index = runtime.first_device_index + peer_rank
    runtime.torch.npu.set_device.assert_called_once_with(device_index)
    assert runtime.torch.device.call_args_list == [call("npu", device_index)] * len(UPDATE_PLAN)
    assert source_factory.call_args_list == [
        call(runtime.case.draft, runtime.cpu_device, seed=seed) for _, seed in UPDATE_PLAN
    ]
    runtime.distributed.init_process_group.assert_called_once_with(
        "gloo",
        init_method=runtime.rendezvous,
        rank=peer_rank,
        world_size=2,
        timeout=timedelta(seconds=npu_ipc.UPDATE_TIMEOUT),
    )
    runtime.client_factory.assert_called_once_with(runtime.server.url_root)
    runtime.trainer_factory.assert_called_once_with(runtime.client, sources[0], rank=peer_rank)
    expected_events = []
    for (role, _), source in zip(UPDATE_PLAN, sources):
        expected_events.extend(["barrier", ("send", role == "draft", source), "release", "barrier"])
    assert runtime.events == expected_events
    runtime.engine.shutdown.assert_called_once_with()
    runtime.distributed.destroy_process_group.assert_called_once_with()


def test_draft_ipc_parent_routes_all_updates_and_joins_peer(ipc_runtime):
    runtime = ipc_runtime

    with npu_ipc._draft_ipc_transfer_context(
        runtime.server, runtime.updates, speculative_case=runtime.case
    ) as send_update:
        for role, source, _ in runtime.updates:
            send_update(role, source)

    # Only the seeds/roles travel to the peer; device-local sources stay local.
    runtime.spawn.assert_called_once_with(
        npu_ipc._draft_ipc_trainer_peer,
        args=(runtime.case, UPDATE_PLAN, runtime.server.url_root, runtime.rendezvous),
        nprocs=1,
        join=False,
    )
    runtime.distributed.init_process_group.assert_called_once_with(
        "gloo",
        init_method=runtime.rendezvous,
        rank=0,
        world_size=2,
        timeout=timedelta(seconds=npu_ipc.UPDATE_TIMEOUT),
    )
    runtime.trainer_factory.assert_called_once_with(runtime.client, runtime.updates[0][1], rank=0)
    expected_events = []
    for role, source, _ in runtime.updates:
        expected_events.extend(["barrier", ("send", role == "draft", source), "release", "barrier"])
    assert runtime.events == expected_events
    runtime.peer.join.assert_called_once_with(timeout=npu_ipc.CONTROL_TIMEOUT)
    runtime.engine.shutdown.assert_called_once_with()
    runtime.process.terminate.assert_not_called()
    runtime.process.join.assert_called_once_with(timeout=npu_ipc.CONTROL_TIMEOUT)
    runtime.distributed.destroy_process_group.assert_called_once_with()


@pytest.mark.parametrize("failure_stage", ["transfer", "shutdown"])
def test_draft_ipc_parent_reaps_peer_even_when_transfer_or_shutdown_fails(ipc_runtime, failure_stage):
    runtime = ipc_runtime
    runtime.process.is_alive.return_value = True
    failing_method = runtime.engine.send_weights if failure_stage == "transfer" else runtime.engine.shutdown
    failing_method.side_effect = RuntimeError(f"{failure_stage} failed")

    with (
        pytest.raises(RuntimeError, match=f"{failure_stage} failed"),
        npu_ipc._draft_ipc_transfer_context(
            runtime.server, runtime.updates, speculative_case=runtime.case
        ) as send_update,
    ):
        role, source, _ = runtime.updates[0]
        send_update(role, source)

    runtime.engine.shutdown.assert_called_once_with()
    runtime.process.terminate.assert_called_once_with()
    runtime.process.join.assert_called_once_with(timeout=npu_ipc.CONTROL_TIMEOUT)
    runtime.distributed.destroy_process_group.assert_called_once_with()
    if failure_stage == "transfer":
        runtime.peer.join.assert_not_called()
        # A send failure must not pretend the payload is released and synchronized.
        assert runtime.events == ["barrier"]
        runtime.torch.npu.empty_cache.assert_not_called()
    else:
        runtime.peer.join.assert_called_once_with(timeout=npu_ipc.CONTROL_TIMEOUT)
