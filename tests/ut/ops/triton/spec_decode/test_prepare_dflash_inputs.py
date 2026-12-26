# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import torch

from vllm_ascend.device.device_config import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.ops.triton.spec_decode import prepare_dflash_inputs as dflash


def test_increasing_query_start_loc_pad_is_opt_in(monkeypatch):
    profile = get_hardware_profile(AscendDeviceType.A5)
    monkeypatch.setattr(dflash, "get_current_hardware_profile", lambda: profile)
    assert not dflash._increasing_query_start_loc_pad()

    enabled = replace(
        profile,
        capabilities=profile.capabilities | {HardwareCapability.INCREASING_QUERY_START_LOC_PAD},
    )
    monkeypatch.setattr(dflash, "get_current_hardware_profile", lambda: enabled)
    assert dflash._increasing_query_start_loc_pad()


def _run_prepare(monkeypatch, enabled: bool):
    calls = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))

            return launch

    monkeypatch.setattr(dflash, "_prepare_dflash_inputs_kernel", _FakeKernel())
    monkeypatch.setattr(dflash, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(dflash, "get_vectorcore_num", lambda: 8)
    profile = get_hardware_profile(AscendDeviceType.A5)
    capabilities = profile.capabilities | ({HardwareCapability.INCREASING_QUERY_START_LOC_PAD} if enabled else set())
    monkeypatch.setattr(
        dflash,
        "get_current_hardware_profile",
        lambda: replace(profile, capabilities=capabilities),
    )

    def one():
        return torch.zeros(1, dtype=torch.int32)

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
        positions=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        idx_mapping=torch.zeros(4, dtype=torch.int32),
    )
    dflash.prepare_dflash_inputs_triton(
        input_buffers=input_buffers,
        query_slot_mapping=one(),
        context_positions=one(),
        context_slot_mapping=one(),
        sample_indices=one(),
        sample_pos=one(),
        sample_idx_mapping=one(),
        temperature=one(),
        seeds=one(),
        input_batch=input_batch,
        num_sampled=one(),
        num_rejected=one(),
        last_sampled=one(),
        next_prefill_tokens=one(),
        input_temperature=one(),
        input_seeds=one(),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        block_size=4,
        cp_rank=0,
        cp_size=1,
        cp_interleave=False,
        parallel_drafting_token_id=0,
        num_query_per_req=3,
        num_speculative_steps=2,
        max_num_reqs=2,
        max_num_tokens=8,
        max_model_len=64,
    )
    return calls


def test_launch_forwards_query_start_loc_pad_contract(monkeypatch):
    default_calls = _run_prepare(monkeypatch, enabled=False)
    assert default_calls[0][2]["INCREASING_QUERY_START_LOC_PAD"] is False

    enabled_calls = _run_prepare(monkeypatch, enabled=True)
    assert enabled_calls[0][2]["INCREASING_QUERY_START_LOC_PAD"] is True
