# SPDX-License-Identifier: Apache-2.0
"""Keep the HCCL trainer outside all inference ranks, including TP4."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tests.e2e.common.rlhf.weight_transfer import hccl
from tests.e2e.common.rlhf.weight_transfer.case import MODEL_CASES


@pytest.mark.parametrize(("case_tp", "inference_tp"), [(None, 1), (4, 4)])
@pytest.mark.parametrize("packed", [False, True])
def test_transaction_keeps_trainer_outside_inference_devices(case_tp, inference_tp, packed):
    case = replace(MODEL_CASES[0], tensor_parallel_size=case_tp)
    source = SimpleNamespace(seed=0)
    server, engine = Mock(), Mock()
    reference = [("answer", (-0.1,))]
    with (
        patch.object(hccl, "INFERENCE_DEVICE_INDEX", 1),
        patch.object(hccl.torch.npu, "device_count", return_value=inference_tp + 2),
        patch.object(hccl.torch.npu, "set_device") as set_device,
        patch.object(hccl, "make_weight_source", return_value=source) as make_source,
        patch.object(hccl, "server_visible_devices", return_value="inference-devices") as visible,
        patch.object(hccl, "HTTPVLLMWeightSyncClient"),
        patch.object(hccl, "weight_transfer_servers", return_value=nullcontext((server, reference, []))) as servers,
        patch.object(hccl, "create_hccl_trainer", return_value=engine) as create,
        patch.object(hccl, "post_control") as control,
        patch.object(hccl, "generation_signature", return_value=reference),
    ):
        hccl.run_hccl_weight_transfer_transaction(case, packed, reload_mode="layerwise")

    set_device.assert_called_once_with(1 + inference_tp)
    assert make_source.call_args.args[1].index == 1 + inference_tp
    visible.assert_called_once_with(1, inference_tp)
    assert servers.call_args.kwargs["tensor_parallel_size"] == inference_tp
    assert servers.call_args.kwargs["env_dict"]["ASCEND_RT_VISIBLE_DEVICES"] == "inference-devices"
    assert create.call_args.kwargs["inference_world_size"] == inference_tp
    assert create.call_args.args[2] is packed
    assert engine.send_weights.call_count == 2
    assert [call.args[1] for call in control.call_args_list] == ["pause", "resume", "pause", "resume"]
    engine.shutdown.assert_called_once()


def test_tp4_rejects_four_devices_before_allocating_trainer():
    case = replace(MODEL_CASES[0], tensor_parallel_size=4)
    with (
        patch.object(hccl, "INFERENCE_DEVICE_INDEX", 0),
        patch.object(hccl.torch.npu, "device_count", return_value=4),
        patch.object(hccl.torch.npu, "set_device") as set_device,
        pytest.raises(pytest.skip.Exception, match="plus one trainer"),
    ):
        hccl.run_hccl_weight_transfer_transaction(case, False, reload_mode="layerwise")
    set_device.assert_not_called()


@pytest.mark.parametrize(("kwargs", "expected_world_size"), [({}, 2), ({"inference_world_size": 4}, 5)])
def test_trainer_communicator_includes_all_inference_ranks(kwargs, expected_world_size):
    source, client = Mock(), Mock()
    with (
        patch.object(hccl, "register_engines_once"),
        patch.object(hccl, "get_ip", return_value="127.0.0.1"),
        patch.object(hccl, "get_open_port", return_value=12345),
        patch.object(hccl, "packed_buffer_size_for", return_value=1024),
        patch.object(hccl.WeightTransferTrainerFactory, "trainer_init") as initialize,
    ):
        hccl.create_hccl_trainer(client, source, packed=True, **kwargs)
    info = initialize.call_args.args[0]
    assert info.world_size == expected_world_size
    assert info.rank == 0
    assert info.packed
    assert initialize.call_args.kwargs["source"] is source
