# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import torch

from vllm_ascend.device.device_config import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.ops.triton.spec_decode import prepare_dflash_inputs as dflash


def _run_prepare(monkeypatch):
    calls = []

    class _FakeKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((grid, args, kwargs))

    monkeypatch.setattr(dflash, "_prepare_dflash_inputs_kernel", _FakeKernel())
    monkeypatch.setattr(dflash, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(dflash, "get_vectorcore_num", lambda: 8)
    scalar = torch.zeros(1, dtype=torch.int32)
    input_buffers = SimpleNamespace(
        input_ids=torch.zeros(4, dtype=torch.int64),
        positions=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        seq_lens=torch.zeros(4, dtype=torch.int32),
        is_padding=torch.zeros(8, dtype=torch.bool),
    )
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_scheduled_tokens=torch.tensor([4], dtype=torch.int32),
        positions=input_buffers.positions,
        query_start_loc=input_buffers.query_start_loc,
        idx_mapping=torch.zeros(4, dtype=torch.int32),
    )
    # fmt: off
    dflash.prepare_dflash_inputs_triton(
        input_buffers, scalar, scalar, scalar, scalar, scalar, scalar, scalar, scalar, input_batch,
        scalar, scalar, scalar, scalar, scalar, scalar, torch.zeros((2, 4), dtype=torch.int32),
        4, 0, 1, False, 0, 3, 2, 2, 8, 64,
    )
    # fmt: on
    return calls


def test_launch_forwards_query_start_loc_pad_contract(monkeypatch):
    profile = get_hardware_profile(AscendDeviceType.A5)
    enabled = replace(profile, capabilities=profile.capabilities | {HardwareCapability.INCREASING_QUERY_START_LOC_PAD})
    for current, expected in ((profile, False), (enabled, True)):
        monkeypatch.setattr(dflash, "get_current_hardware_profile", lambda current=current: current)
        assert dflash._increasing_query_start_loc_pad() is expected
        assert _run_prepare(monkeypatch)[0][2]["INCREASING_QUERY_START_LOC_PAD"] is expected
