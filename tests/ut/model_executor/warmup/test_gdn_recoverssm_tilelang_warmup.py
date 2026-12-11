# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JitWarmupRegistry integration tests for single-JITImpl GDN RecoverSSM TileLang kernels."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_worker, make_registry
from vllm_ascend.ops.tilelang import gdn_recoverssm as pkg
from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops
from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import GenericCommitJitKernel, PlanJitKernel, StateCommitJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import FusedVerifyJitKernel, SimtVerifyJitKernel

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")

_WARMUP_KW = dict(
    a_log_dtype=torch.float32,
    dt_bias_dtype=torch.bfloat16,
    checkpoint_stride=(8 * 16384, 16384, 128, 1),
    replay_stride=(8 * 4 * 257, 4 * 257, 257, 1),
    conv_dtype=torch.bfloat16,
    conv_channels=2048,
    conv_history_len=3,
    conv_shared_dim_stride=1,
    num_layers=4,
    capacity=16,
    align=False,
)


def _make_fake_jit_impl(counter: list[int]):
    jit_impl = MagicMock()
    jit_impl._kernel_cache = {}

    def parse_args(*args, **kwargs):
        sig = (
            kwargs.get("key"),
            tuple((getattr(a, "dtype", type(a).__name__), a.stride() if hasattr(a, "stride") else None) for a in args),
        )
        return sig, {}

    def compile_fn(*args, **kwargs):
        counter[0] += 1
        return MagicMock()

    def launch(*args, **kwargs):
        key, _ = parse_args(*args, **kwargs)
        if key not in jit_impl._kernel_cache:
            jit_impl._kernel_cache[key] = compile_fn(*args, **kwargs)
        return jit_impl._kernel_cache[key](*args)

    jit_impl.func.parse_args.side_effect = parse_args
    jit_impl.compile.side_effect = compile_fn
    jit_impl.side_effect = launch
    return jit_impl


@pytest.fixture
def npu_warmup_env(monkeypatch):
    counter = [0]
    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    for cls in (
        FusedVerifyJitKernel,
        SimtVerifyJitKernel,
        PlanJitKernel,
        CompactJitKernel,
        StateCommitJitKernel,
        GenericCommitJitKernel,
    ):
        monkeypatch.setattr(cls, "_build_jit", lambda self: _make_fake_jit_impl(counter))

    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.is_current_stream_capturing.return_value = False
        yield npu, counter


def test_import_and_registration_do_not_import_tilelang(monkeypatch):
    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    with patch.dict(sys.modules, {"tilelang": None}):
        kernels = resolve_tilelang_ops(GDNRecoverSSMContract(2, 8, "bfloat16"))
        with make_registry().activate():
            kernels.register_warmup(**_WARMUP_KW)
        assert sys.modules["tilelang"] is None


def test_single_jitimpl_warmup_zero_serving_compiles_and_capture_guard(npu_warmup_env):
    npu, counter = npu_warmup_env
    kernels = resolve_tilelang_ops(GDNRecoverSSMContract(2, 8, "bfloat16", max_cube_blocks=24, max_vector_blocks=48))
    worker = make_mock_worker()
    with worker.model_runner.jit_warmup_registry.activate():
        kernels.register_warmup(**_WARMUP_KW)

    with (
        patch.object(kw, "HAS_TRITON", False),
        patch.object(kw, "HAS_TILELANG", True),
        patch.object(kw, "_register_dcp_warmup"),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)

    # 2 FusedVerify + 2 Plan + 1 Compact + 1 StateCommit = 6
    assert counter[0] == 6
    plan_jit = kernels.bind_commit.keywords["plan_jit"]
    assert plan_jit.kernel() is plan_jit._jit

    # Vary live batch, width, table_stride0 at runtime -> zero new compilations!
    plan = torch.zeros((6, 16), dtype=torch.int32)
    bound = kernels.bind_commit(
        plan=plan,
        state_table=torch.zeros((2, 2, 4), dtype=torch.int64),
        conv_table=torch.zeros((4, 4), dtype=torch.int64),
        checkpoint=torch.zeros((4, 8, 128, 128), dtype=torch.bfloat16),
        replay=torch.zeros((4, 8, 4, 257), dtype=torch.float32),
        conv=torch.zeros((4, 2048, 6), dtype=torch.bfloat16),
        window=4,
        history=3,
        conv_dim_stride=1,
    )
    for batch in (1, 3, 5):
        bound(
            torch.ones(batch, dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            torch.arange(batch + 1, dtype=torch.int32),
        )
    assert counter[0] == 6

    # During ACLGraph capture, unwarmed key raises; cross-device reuse raises.
    npu.is_current_stream_capturing.return_value = True
    with pytest.raises(RuntimeError, match="not warmed before ACL Graph capture"):
        bound(
            torch.ones(2, dtype=torch.int64),
            torch.ones(2, dtype=torch.int32),
            torch.arange(3, dtype=torch.int32),
        )
    npu.is_current_stream_capturing.return_value = False
    npu.current_device.return_value = 1
    with pytest.raises(RuntimeError, match="each NPU worker device"):
        bound(
            torch.ones(2, dtype=torch.int32),
            torch.ones(2, dtype=torch.int32),
            torch.arange(3, dtype=torch.int32),
        )
