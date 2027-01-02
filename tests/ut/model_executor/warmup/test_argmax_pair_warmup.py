# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.qwen4_exp import mtp_sampling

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
    monkeypatch.delenv("VLLM_ASCEND_DISABLE_TARGET_TOP_TOKENS_PAIR", raising=False)
    for wrapper in (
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


def test_argmax_pair_registers_and_skips_disabled(monkeypatch):
    monkeypatch.setattr(mtp_sampling, "HAS_TRITON", True)
    registry = make_registry()

    with registry.activate():
        assert mtp_sampling.register_argmax_pair_warmup(tp_size=2, logits_dtypes={torch.bfloat16, torch.float32}) == 9
    assert set(registry._registrations) == {
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL,
        mtp_sampling._REDUCE_TP_ARGMAX_PAIRS_KERNEL,
    }
    for dtype in (torch.bfloat16, torch.float32):
        pack_keys = mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL.get_warmup_keys(dtype)
        assert {(key.logits_dtype, key.row_stride_rep, key.nan_as_neg_inf) for key in pack_keys} == {
            (dtype, 16, False),
            (dtype, 2, False),
            (dtype, 16, True),
            (dtype, 2, True),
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

    draft_pack_key = next(
        key for key in mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL.get_warmup_keys(torch.bfloat16) if key.nan_as_neg_inf
    )
    mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL.compile(draft_pack_key)
    draft_args = pack_kernel.warmup.call_args.kwargs
    assert draft_args["NAN_KEY"] == mtp_sampling._NEG_INF_ORDERED_KEY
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


def test_argmax_pair_runtime_selects_nan_policy(monkeypatch):
    pack_kernel, pack_launch = _mock_kernel(
        monkeypatch,
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL,
        _PACK_ARG_NAMES,
    )
    logits = torch.empty((2, 32), dtype=torch.bfloat16)
    indices = torch.zeros(2, dtype=torch.int64)
    out_pair = torch.empty((2, 2), dtype=torch.int32)
    for nan_as_neg_inf, expected_key in (
        (False, mtp_sampling._NAN_ORDERED_KEY),
        (True, mtp_sampling._NEG_INF_ORDERED_KEY),
    ):
        mtp_sampling._PACK_LOCAL_ARGMAX_PAIR_KERNEL(
            logits,
            indices,
            out_pair,
            rows=2,
            vocab_start=0,
            nan_as_neg_inf=nan_as_neg_inf,
            BLOCK_M=16,
        )
        assert pack_launch.call_args.kwargs["NAN_KEY"] == expected_key
    assert pack_kernel.__getitem__.call_count == 2
