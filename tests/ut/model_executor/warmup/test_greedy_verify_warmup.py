# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.qwen4_exp import mtp_sampling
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
_PACK_ARG_NAMES = (
    "logits_ptr",
    "indices_ptr",
    "out_pair_ptr",
    "logits_stride_0",
    "logits_stride_1",
    "rows",
    "vocab_start",
    "NAN_KEY",
    "BLOCK_M",
)
_REDUCE_ARG_NAMES = (
    "gathered_pair_ptr",
    "out_ids_ptr",
    "rows",
    "TP_SIZE",
    "BLOCK_M",
)


@pytest.fixture(autouse=True)
def _clear_rollback_envs(monkeypatch):
    for name in (
        "VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR",
        "VLLM_ASCEND_DISABLE_TARGET_ARGMAX_VERIFY",
        "VLLM_ASCEND_DISABLE_GREEDY_VERIFY_FUSION",
    ):
        monkeypatch.delenv(name, raising=False)
    for wrapper in (
        verify_utils._GREEDY_SELECT_FROM_ARGMAX_KERNEL,
        verify_utils._GREEDY_VERIFY_FROM_ARGMAX_KERNEL,
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL,
        mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL,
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


def test_argmax_pair_registers_and_skips_disabled(monkeypatch):
    monkeypatch.setattr(mtp_sampling, "HAS_TRITON", True)
    registry = make_registry()

    with registry.activate():
        assert mtp_sampling.register_argmax_pair_warmup(
            tp_size=2, logits_dtypes={torch.bfloat16, torch.float32}
        ) == 5
    assert set(registry._registrations) == {
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL,
        mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL,
    }
    for dtype in (torch.bfloat16, torch.float32):
        pack_keys = mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL.get_warmup_keys(dtype)
        assert {(key.logits_dtype, key.row_stride_rep) for key in pack_keys} == {
            (dtype, 16),
            (dtype, 2),
        }

    monkeypatch.setenv("VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR", "1")
    disabled_registry = make_registry()
    with disabled_registry.activate():
        assert mtp_sampling.register_argmax_pair_warmup(tp_size=2, logits_dtypes=(torch.bfloat16,)) == 0
    assert len(disabled_registry) == 0


def test_argmax_pair_warmup_binds_runtime_inputs_without_launch(monkeypatch):
    pack_kernel, _ = _mock_kernel(
        monkeypatch,
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL,
        _PACK_ARG_NAMES,
    )
    reduce_kernel, _ = _mock_kernel(
        monkeypatch,
        mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL,
        _REDUCE_ARG_NAMES,
    )

    pack_key = mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL.get_warmup_keys(torch.bfloat16)[0]
    assert pack_key.row_stride_rep == 16
    mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL.compile(pack_key)
    args = pack_kernel.warmup.call_args.kwargs
    assert args["grid"] == (1,)
    assert args["logits_stride_0"] == 16
    assert args["logits_stride_1"] == 1
    assert args["rows"] == 1
    assert args["vocab_start"] == 0
    assert args["NAN_KEY"] == mtp_sampling._NAN_ORDERED_KEY
    assert args["BLOCK_M"] == mtp_sampling._ARGMAX_PAIR_BLOCK_M
    assert args["num_warps"] == 1
    assert isinstance(args["logits_ptr"], TritonWarmupTensor)
    assert args["logits_ptr"].dtype == torch.bfloat16
    assert isinstance(args["indices_ptr"], TritonWarmupTensor)
    assert args["indices_ptr"].dtype == torch.int64
    assert isinstance(args["out_pair_ptr"], TritonWarmupTensor)
    assert args["out_pair_ptr"].dtype == torch.int32
    pack_kernel.__getitem__.assert_not_called()

    reduce_key = mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL.get_warmup_keys(2)[0]
    mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL.compile(reduce_key)
    args = reduce_kernel.warmup.call_args.kwargs
    assert args["grid"] == (1,)
    assert args["rows"] == 1
    assert args["TP_SIZE"] == 2
    assert args["BLOCK_M"] == mtp_sampling._ARGMAX_PAIR_BLOCK_M
    assert args["num_warps"] == 1
    assert isinstance(args["gathered_pair_ptr"], TritonWarmupTensor)
    assert args["gathered_pair_ptr"].dtype == torch.int32
    assert isinstance(args["out_ids_ptr"], TritonWarmupTensor)
    assert args["out_ids_ptr"].dtype == torch.int64
    reduce_kernel.__getitem__.assert_not_called()


def test_argmax_pair_runtime_reuses_warmup_wrapper(monkeypatch):
    pack_kernel, pack_launch = _mock_kernel(
        monkeypatch,
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL,
        _PACK_ARG_NAMES,
    )
    logits = torch.empty((3, 64), dtype=torch.bfloat16)
    indices = torch.zeros(3, dtype=torch.int64)
    out_pair = torch.empty((3, 2), dtype=torch.int32)
    mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL(
        logits,
        indices,
        out_pair,
        rows=3,
        vocab_start=128,
        BLOCK_M=16,
    )
    pack_kernel.__getitem__.assert_called_once_with((1,))
    pack_launch.assert_called_once_with(
        logits_ptr=logits,
        indices_ptr=indices,
        out_pair_ptr=out_pair,
        logits_stride_0=64,
        logits_stride_1=1,
        rows=3,
        vocab_start=128,
        NAN_KEY=mtp_sampling._NAN_ORDERED_KEY,
        BLOCK_M=16,
        num_warps=1,
    )

    reduce_kernel, reduce_launch = _mock_kernel(
        monkeypatch,
        mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL,
        _REDUCE_ARG_NAMES,
    )
    gathered = torch.empty((6, 2), dtype=torch.int32)
    out_ids = torch.empty((3,), dtype=torch.int64)
    mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL(
        gathered,
        out_ids,
        rows=3,
        TP_SIZE=2,
        BLOCK_M=16,
    )
    reduce_kernel.__getitem__.assert_called_once_with((1,))
    reduce_launch.assert_called_once_with(
        gathered_pair_ptr=gathered,
        out_ids_ptr=out_ids,
        rows=3,
        TP_SIZE=2,
        BLOCK_M=16,
        num_warps=1,
    )
