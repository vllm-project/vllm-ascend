# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase

from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator
from vllm_ascend.models.common.ops import sequence_parallel as sp
from vllm_ascend.models.hy_v4_flash.parallel import FLASHCOMM_950_PEER_BYTES, FlashSequenceCommunicator


@pytest.mark.parametrize("custom_collective", [False, True])
@pytest.mark.parametrize("num_tokens,tp_size", [(8, 4), (10, 4), (1, 4), (3, 1), (0, 4)])
def test_reduce_scatter_padding(monkeypatch, custom_collective, num_tokens, tp_size):
    x = torch.arange(num_tokens * 8, dtype=torch.float32).reshape(num_tokens, 8)
    padding = (-num_tokens) % tp_size
    expected = torch.nn.functional.pad(x, (0, 0, 0, padding))
    inputs = []

    def reduce_scatter(value):
        inputs.append(value)
        torch.testing.assert_close(value, expected)
        if padding == 0:
            # The aligned path must preserve the input buffer, avoiding Cat.
            assert value is x
        return value[: value.shape[0] // tp_size]

    custom = Mock(side_effect=reduce_scatter) if custom_collective else Mock(return_value=None)
    fallback = Mock(side_effect=lambda value, dim: reduce_scatter(value))
    communicator = SimpleNamespace(custom_reduce_scatter=custom)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp, "get_tp_group", lambda: SimpleNamespace(device_communicator=communicator))
    monkeypatch.setattr(sp, "tensor_model_parallel_reduce_scatter", fallback)

    # This CPU-only test exercises the custom-op implementation directly;
    # the public wrapper intentionally registers only the PrivateUse1 kernel.
    result = sp._ascend_sp_reduce_scatter_impl(x)

    assert len(inputs) == 1
    torch.testing.assert_close(result, expected[: expected.shape[0] // tp_size])
    custom.assert_called_once()
    if custom_collective:
        fallback.assert_not_called()
    else:
        fallback.assert_called_once_with(inputs[0], 0)


def test_chunked_sequence_collectives_preserve_rank_and_row_order(monkeypatch):
    comm = object.__new__(FlashSequenceCommunicator)
    comm.world_size = 2
    comm.max_sequence_collective_peer_bytes = 16
    input_rows = torch.arange(15, dtype=torch.float32).view(5, 3)
    peer_rows = input_rows + 100
    full_rows = torch.cat((input_rows, peer_rows), dim=0)

    def gather(self, chunk, dim):
        assert dim == 0 and chunk.numel() * chunk.element_size() <= comm.max_sequence_collective_peer_bytes
        return torch.cat((chunk, chunk + 100))

    def reduce(self, chunks, dim):
        rank_chunks = chunks.view(self.world_size, -1)
        assert dim == 0 and rank_chunks[0].numel() * chunks.element_size() <= comm.max_sequence_collective_peer_bytes
        return rank_chunks[1]

    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", gather)
    monkeypatch.setattr(DeviceCommunicatorBase, "reduce_scatter", reduce)
    torch.testing.assert_close(comm.all_gather(input_rows, dim=0), full_rows)
    torch.testing.assert_close(comm.reduce_scatter(full_rows, dim=0), peer_rows)


@pytest.mark.parametrize(
    "name,size,tp,pp,role,capped",
    [
        ("tp:0", 4, 4, 1, "kv_producer", True),
        ("ep:1", 4, 2, 2, "kv_producer", True),
        ("tp:2", 2, 2, 2, "kv_producer", False),
        ("ep:0", 2, 2, 2, "kv_consumer", True),
        ("pp:0", 4, 4, 1, "kv_producer", False),
    ],
)
def test_flash_sequence_communicator_scope(monkeypatch, name, size, tp, pp, role, capped):
    from vllm_ascend.models.hy_v4_flash import parallel

    def init_group(comm):
        comm.world_size = size
        comm.unique_name = name

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp),
        kv_transfer_config=SimpleNamespace(kv_role=role),
    )
    monkeypatch.setattr(NPUCommunicator, "__init__", init_group)
    monkeypatch.setattr(parallel, "get_current_vllm_config", lambda: config)
    assert FlashSequenceCommunicator().max_sequence_collective_peer_bytes == (
        FLASHCOMM_950_PEER_BYTES if capped else None
    )


@pytest.mark.parametrize(
    "model_type,sequence_parallel,a5,expected",
    [
        ("hy_v4_flash", True, True, FlashSequenceCommunicator),
        ("hy_v4_flash", False, True, NPUCommunicator),
        ("hy_v4_flash", True, False, NPUCommunicator),
        ("other", True, True, NPUCommunicator),
    ],
)
def test_device_communicator_selection(monkeypatch, model_type, sequence_parallel, a5, expected):
    from vllm_ascend.platform import NPUPlatform

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=sequence_parallel),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr("vllm_ascend.device.device_config.is_950", lambda: a5)
    assert NPUPlatform.get_device_communicator_cls() == f"{expected.__module__}.{expected.__name__}"
