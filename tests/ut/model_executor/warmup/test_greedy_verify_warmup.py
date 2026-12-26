# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.worker.v2.spec_decode import rejection_sampler_utils as verify_utils

_SELECT_ARG_NAMES = (
    "sampled_ptr",
    "sampled_stride",
    "num_sampled_ptr",
    "target_top_ptr",
    "draft_sampled_ptr",
    "cu_num_logits_ptr",
    "MAX_SPEC_STEPS",
)
_VERIFY_ARG_NAMES = (
    "sampled_ptr",
    "sampled_stride",
    "num_sampled_ptr",
    "num_rejected_ptr",
    "target_top_ptr",
    "input_ids_ptr",
    "positions_ptr",
    "logits_indices_ptr",
    "expanded_idx_mapping_ptr",
    "expanded_local_pos_ptr",
    "cu_num_logits_ptr",
    "seq_lens_ptr",
    "idx_mapping_ptr",
    "prefill_len_ptr",
    "MAX_SPEC_STEPS",
)


@pytest.fixture(autouse=True)
def _clear_rollback_envs(monkeypatch):
    for name in (
        "VLLM_ASCEND_DISABLE_TARGET_ARGMAX_VERIFY",
        "VLLM_ASCEND_DISABLE_GREEDY_VERIFY_FUSION",
    ):
        monkeypatch.delenv(name, raising=False)
    for wrapper in (
        verify_utils._GREEDY_SELECT_FROM_ARGMAX_KERNEL,
        verify_utils._GREEDY_VERIFY_FROM_ARGMAX_KERNEL,
    ):
        wrapper.__dict__.pop("_kernel_arg_names", None)


def _mock_kernel(monkeypatch, wrapper, arg_names):
    jit_kernel = Mock(arg_names=list(arg_names))
    launch = Mock()
    jit_kernel.__getitem__ = Mock(return_value=launch)
    monkeypatch.setattr(wrapper, "kernel", jit_kernel)
    wrapper.__dict__.pop("_kernel_arg_names", None)
    return jit_kernel, launch


def test_greedy_verify_registers_in_active_window(monkeypatch):
    monkeypatch.setattr(verify_utils, "HAS_TRITON", True)
    registry = make_registry()

    assert verify_utils.register_greedy_verify_warmup(3) == 2
    assert len(registry) == 0

    with registry.activate():
        assert verify_utils.register_greedy_verify_warmup(3) == 2

    assert registry._registrations[verify_utils._GREEDY_SELECT_FROM_ARGMAX_KERNEL] == [((3,), {})]
    assert registry._registrations[verify_utils._GREEDY_VERIFY_FROM_ARGMAX_KERNEL] == [((3,), {})]


def test_greedy_verify_warmup_respects_rollback_env(monkeypatch):
    monkeypatch.setattr(verify_utils, "HAS_TRITON", True)
    registry = make_registry()
    monkeypatch.setenv("VLLM_ASCEND_DISABLE_TARGET_ARGMAX_VERIFY", "1")

    with registry.activate():
        assert verify_utils.register_greedy_verify_warmup(2) == 0
    assert len(registry) == 0


def test_greedy_verify_warmup_binds_runtime_inputs_without_launch(monkeypatch):
    monkeypatch.setattr(verify_utils, "HAS_TRITON", True)
    select_kernel, _ = _mock_kernel(
        monkeypatch,
        verify_utils._GREEDY_SELECT_FROM_ARGMAX_KERNEL,
        _SELECT_ARG_NAMES,
    )
    verify_kernel, _ = _mock_kernel(
        monkeypatch,
        verify_utils._GREEDY_VERIFY_FROM_ARGMAX_KERNEL,
        _VERIFY_ARG_NAMES,
    )

    select_key = verify_utils._GREEDY_SELECT_FROM_ARGMAX_KERNEL.get_warmup_keys(3)[0]
    assert select_key.max_spec_steps == 3
    verify_utils._GREEDY_SELECT_FROM_ARGMAX_KERNEL.compile(select_key)
    args = select_kernel.warmup.call_args.kwargs
    assert args["grid"] == (1,)
    assert args["sampled_stride"] == 4
    assert args["MAX_SPEC_STEPS"] == 3
    for name, dtype in (
        ("sampled_ptr", torch.int64),
        ("num_sampled_ptr", torch.int32),
        ("target_top_ptr", torch.int64),
        ("draft_sampled_ptr", torch.int64),
        ("cu_num_logits_ptr", torch.int32),
    ):
        assert isinstance(args[name], TritonWarmupTensor)
        assert args[name].dtype == dtype
    select_kernel.__getitem__.assert_not_called()

    verify_key = verify_utils._GREEDY_VERIFY_FROM_ARGMAX_KERNEL.get_warmup_keys(3)[0]
    assert verify_key.max_spec_steps == 3
    verify_utils._GREEDY_VERIFY_FROM_ARGMAX_KERNEL.compile(verify_key)
    args = verify_kernel.warmup.call_args.kwargs
    assert args["grid"] == (1,)
    assert args["sampled_stride"] == 4
    assert args["MAX_SPEC_STEPS"] == 3
    for name, dtype in (
        ("sampled_ptr", torch.int64),
        ("num_sampled_ptr", torch.int32),
        ("num_rejected_ptr", torch.int32),
        ("target_top_ptr", torch.int64),
        ("input_ids_ptr", torch.int32),
        ("positions_ptr", torch.int64),
        ("logits_indices_ptr", torch.int64),
        ("expanded_idx_mapping_ptr", torch.int64),
        ("expanded_local_pos_ptr", torch.int32),
        ("cu_num_logits_ptr", torch.int32),
        ("seq_lens_ptr", torch.int32),
        ("idx_mapping_ptr", torch.int64),
        ("prefill_len_ptr", torch.int32),
    ):
        assert isinstance(args[name], TritonWarmupTensor)
        assert args[name].dtype == dtype
    verify_kernel.__getitem__.assert_not_called()
