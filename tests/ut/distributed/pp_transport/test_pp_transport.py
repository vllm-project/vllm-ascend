# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch
from weakref import ref

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.pp_transport import AsyncIntermediateTensors
from vllm.distributed.pp_transport.copy_engine import CopyEngineUnavailable
from vllm.sequence import IntermediateTensors

from vllm_ascend.distributed.pp_transport import HcclTransport, PPRecvRuntime, PPSendRuntime, create_pp_transport
from vllm_ascend.distributed.pp_transport import pp_util as pp_transport
from vllm_ascend.distributed.pp_transport.pp_util import resolve_spec_pp_support


@pytest.mark.parametrize(
    "indexer_type,use_index_cache,pattern,expected",
    [
        ("full", True, "FFSF", True),
        ("full", True, "FFFF", False),
        ("full", False, "FFSF", False),
        ("shared", False, "FFFF", True),
        ("shared", True, "FFFF", True),
        ("shared", True, "FFSF", True),
    ],
)
def test_topk_boundary_combines_indexshare_and_indexcache(indexer_type, use_index_cache, pattern, expected):
    config = SimpleNamespace(
        num_hidden_layers=4,
        indexer_types=["full", "shared", indexer_type, "shared"],
        use_index_cache=use_index_cache,
        index_topk_pattern=pattern,
    )
    assert pp_transport.pp_stage_requires_topk_indices(config, 2) is expected
    assert not pp_transport.pp_stage_requires_topk_indices(config, 0)
    assert not pp_transport.pp_stage_requires_topk_indices(config, config.num_hidden_layers)


@pytest.mark.parametrize(
    "method,architecture,needs_aux",
    [
        ("mtp", "Qwen3_5ForConditionalGeneration", False),
        ("eagle3", "MiniMaxM3SparseForCausalLM", True),
        ("eagle3", "MiniMaxM3SparseForConditionalGeneration", True),
        ("dspark", "DeepseekV4ForCausalLM", True),
        ("dspark", "GlmMoeDsaForCausalLM", True),
    ],
)
@pytest.mark.parametrize("pp_size", [1, 2])
def test_resolve_spec_pp_support(method, architecture, needs_aux, pp_size):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(architecture=architecture),
        speculative_config=SimpleNamespace(method=method),
    )
    support = resolve_spec_pp_support(config)
    if pp_size == 1:
        assert support is None
    else:
        assert support.needs_aux_hidden_states is needs_aux


@pytest.mark.parametrize("method", [None, "ngram", "eagle3"])
def test_unregistered_spec_pp_support(method):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=SimpleNamespace(architecture="OtherModel"),
        speculative_config=SimpleNamespace(method=method) if method else None,
    )
    assert resolve_spec_pp_support(config) is None


def test_aux_buffer_includes_stage_boundary():
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4), start_layer=2, aux_hidden_state_layers=(0, 2, 4))
    factory = pp_transport.make_empty_intermediate_tensors(
        model, lambda batch, dtype, device: IntermediateTensors({"hidden_states": torch.zeros(batch, 4)})
    )
    tensors = factory(3, torch.float32, torch.device("cpu"))
    aux = pp_transport.get_pp_transport_tensors(tensors, pp_transport.PPTransportDataType.AUX_HIDDEN_STATES)
    assert len(aux) == 2
    assert all(t.shape == (3, 4) for t in aux)


def _make_config(
    architecture: str,
    *,
    method: str = "dspark",
    pipeline_parallel_size: int = 2,
):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
        ),
        model_config=SimpleNamespace(architecture=architecture),
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "KimiLinearForCausalLM",
        "KimiK3ForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ],
)
def test_kimi_k3_dspark_pp_supports_all_target_aliases(architecture):
    support = resolve_spec_pp_support(_make_config(architecture))

    assert support is not None
    assert support.needs_aux_hidden_states


@pytest.mark.parametrize(
    "config",
    [
        _make_config("KimiLinearForCausalLM", pipeline_parallel_size=1),
        _make_config("KimiK31ForConditionalGeneration", pipeline_parallel_size=1),
        _make_config("UnsupportedForPP"),
        _make_config("KimiLinearForCausalLM", method="eagle"),
        _make_config("KimiK31ForConditionalGeneration", method="eagle"),
    ],
)
def test_kimi_k3_dspark_pp_support_stays_scoped(config):
    assert resolve_spec_pp_support(config) is None


@pytest.fixture
def npu(monkeypatch):
    device = Mock()
    device.current_stream = lambda: device.compute
    device.Stream.side_effect = [device.recv_stream, device.send_stream]

    @contextmanager
    def stream(current):
        with patch.object(device, "current_stream", lambda: current):
            yield

    device.stream.side_effect = stream
    monkeypatch.setattr(torch, "npu", device, raising=False)
    return device


def _configure_send(transport, *, mode=CUDAGraphMode.NONE, last=False, ubatch=None, topk=False):
    manager = SimpleNamespace(
        is_last_pp_rank=last,
        cudagraph_mode=mode,
        ubatch_runner=ubatch,
    )
    model = SimpleNamespace(model=SimpleNamespace(send_pp_topk_indices=topk))
    transport.configure_send_overlap(manager, model, torch.device("cpu"))


def test_explicit_copy_engine_unavailable():
    with (
        patch("vllm.distributed.parallel_state.get_pp_group", return_value=Mock(world_size=2)),
        patch("vllm.envs.VLLM_PP_TRANSPORT", "copy_engine"),
        pytest.raises(CopyEngineUnavailable),
    ):
        create_pp_transport(Mock(), None)


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_per_tensor_sp_and_send_order(npu, mode):
    payload = {"hidden_states": torch.zeros(2, 4), "topk": torch.zeros(4, 2, dtype=torch.int32)}
    handler = SimpleNamespace(sequence_parallel=frozenset({"hidden_states"}))
    group = Mock(world_size=3, rank_in_group=1, is_first_rank=False, is_last_rank=False)
    metadata, work = Mock(), Mock()
    group.irecv_tensor_dict.return_value = (payload, [], [])
    events = []

    def send(*args, **kwargs):
        events.append(("send", npu.current_stream()))
        return [metadata, work]

    group.isend_tensor_dict.side_effect = send
    work.wait.side_effect = lambda: events.append(("wait", npu.current_stream()))
    npu.send_stream.wait_stream.side_effect = lambda stream: events.append(("producer", stream))

    def exchange(specs, local, group):
        specs[1] = specs[2] = local

    with (
        patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
        patch("vllm.envs.VLLM_PP_TRANSPORT", "auto"),
        patch("torch.distributed.all_gather_object", side_effect=exchange),
        patch("vllm.distributed.parallel_state.get_tp_group") as get_tp,
    ):
        transport = create_pp_transport(Mock(), IntermediateTensors(payload), handler)
        assert isinstance(transport, HcclTransport)
        _configure_send(transport, mode=mode)
        assert transport.recv(group)["hidden_states"] is payload["hidden_states"]
        transport.mark_consumed()
        npu.Event.return_value.record.side_effect = lambda stream: events.append(("done", stream))
        transport.send(payload, group)
        if mode == CUDAGraphMode.NONE:
            assert events == [
                ("producer", npu.compute),
                ("send", npu.send_stream),
                ("wait", npu.send_stream),
                ("done", npu.send_stream),
            ]
        else:
            assert events == [("send", npu.compute)]
        transport.wait_sends()
        npu.compute.wait_stream.assert_called_once_with(npu.recv_stream)
        npu.send_stream.synchronize.assert_not_called()
        with pytest.raises(RuntimeError, match="do not match"):
            transport.send({"topk": payload["topk"]}, group)

    policy = {"all_gather_group": get_tp.return_value, "all_gather_tensors": {"hidden_states": False}}
    group.isend_tensor_dict.assert_called_once_with(payload, **policy)
    group.irecv_tensor_dict.assert_called_once_with(**policy)
    metadata.wait.assert_not_called()
    work.wait.assert_called_once_with()


@pytest.mark.parametrize(
    "options",
    [{"mode": mode} for mode in CUDAGraphMode if mode != CUDAGraphMode.NONE]
    + [{"last": True}, {"ubatch": object()}, {"topk": True}],
)
def test_no_send_stream_for_last_rank_or_reused_outputs(npu, options):
    group = Mock(world_size=2, rank_in_group=0, is_first_rank=True, is_last_rank=False)
    with patch("torch.distributed.all_gather_object"):
        transport = HcclTransport(group, {})
    _configure_send(transport, **options)
    npu.Stream.assert_not_called()


@pytest.mark.parametrize("abandon", [False, True])
def test_receive_waits_on_first_read_or_drain(npu, abandon):
    events = []

    class Input:
        device = SimpleNamespace(type="npu")

        def record_stream(self, stream):
            events.append(("retain", stream))

    def receive():
        events.append(("post", npu.current_stream()))
        tensors: dict[str, Any] = {"batch": 7}
        handle = Mock()
        handle.wait.side_effect = lambda: events.append(("wait", npu.current_stream()))

        def gather():
            events.append(("gather", npu.current_stream()))
            tensors["hidden_states"] = Input()

        return AsyncIntermediateTensors(tensors, comm_handles=[handle], comm_postprocess=[gather])

    npu.compute.wait_stream.side_effect = lambda stream: events.append(("ready", stream))
    npu.synchronize.side_effect = lambda: events.append(("sync", npu.current_stream()))
    runtime = PPRecvRuntime(npu)
    received = runtime.receive(receive)
    assert events == [("post", npu.recv_stream)]
    assert npu.current_stream() is npu.compute
    if not abandon:
        with pytest.raises(RuntimeError, match="preceding"):
            runtime.receive(receive)
        with pytest.raises(RuntimeError, match="Wait for"):
            runtime.mark_consumed()
        payload = ref(received["hidden_states"])
        received.wait_for_comm()
        runtime.mark_consumed()
        del received
        assert payload() is None
    runtime.drain()
    assert events == [
        ("post", npu.recv_stream),
        ("wait", npu.recv_stream),
        ("gather", npu.recv_stream),
        ("ready", npu.recv_stream),
        ("retain", npu.compute),
        ("sync", npu.compute),
    ]


@pytest.mark.parametrize("completed", [False, True])
def test_third_batch_waits_only_for_unfinished_oldest_events(npu, completed):
    calls = Mock()
    calls.post.return_value = AsyncIntermediateTensors({})
    recv_done = Mock(query=Mock(return_value=False), synchronize=calls.wait_recv)
    send_done = Mock(query=Mock(return_value=False), synchronize=calls.wait_send)
    npu.Event.side_effect = [recv_done, send_done, Mock(), Mock(), Mock(), Mock()]
    receiver = PPRecvRuntime(npu)
    sender = PPSendRuntime(torch.device("cpu"))

    for batch in range(3):
        if batch == 2:
            recv_done.query.return_value = send_done.query.return_value = completed
        received = receiver.receive(calls.post)
        sender.wait_for_slot()
        calls.forward()
        received.wait_for_comm()
        receiver.mark_consumed()
        sender.send({}, calls.send)

    step = [call.post(), call.forward(), call.send({})]
    third = step if completed else [call.wait_recv(), call.post(), call.wait_send(), call.forward(), call.send({})]
    assert calls.mock_calls == step * 2 + third
    recv_done.record.assert_called_once_with(npu.compute)
    send_done.record.assert_called_once_with(npu.send_stream)
    npu.synchronize.assert_not_called()
