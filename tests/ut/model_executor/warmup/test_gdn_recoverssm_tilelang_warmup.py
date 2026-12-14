# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JitWarmupRegistry integration tests for single-JITImpl GDN RecoverSSM TileLang kernels."""

from __future__ import annotations

import importlib
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_worker, make_registry
from vllm_ascend.ops.tilelang import gdn_recoverssm as pkg
from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops
from vllm_ascend.ops.tilelang.gdn_recoverssm._jit import _GDNTileLangJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import (
    GenericCommitJitKernel,
    PlanJitKernel,
    StateCommitJitKernel,
    _default_commit_kernels,
)
from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import (
    ChunkedVerifyJitKernel,
    RecurrentVerifyJitKernel,
    _default_verify_kernels,
)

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


@pytest.fixture
def npu_warmup_env(monkeypatch):
    compiler = MagicMock()

    def build_jit(self):
        jit = MagicMock()
        jit._kernel_cache = {}
        jit.compile = compiler

        # Use the real capture guard to reject a runtime key missing from warmup.
        def parse_args(*args, key):
            layout = tuple((a.dtype, a.stride()) if hasattr(a, "stride") else type(a) for a in args)
            return (key, layout), {}

        def launch(*args, **kwargs):
            signature, _ = parse_args(*args, **kwargs)
            if signature not in jit._kernel_cache:
                jit._kernel_cache[signature] = jit.compile(*args, **kwargs)
            return jit._kernel_cache[signature](*args)

        jit.side_effect = launch
        jit.func.parse_args.side_effect = parse_args
        return jit

    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    for cls in (
        ChunkedVerifyJitKernel,
        RecurrentVerifyJitKernel,
        PlanJitKernel,
        CompactJitKernel,
        StateCommitJitKernel,
    ):
        monkeypatch.setattr(cls, "_build_jit", build_jit)
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.is_current_stream_capturing.return_value = False
        try:
            yield npu, compiler
        finally:
            # Do not leak mocked JIT instances into a later lowering test.
            _default_verify_kernels.cache_clear()
            _default_commit_kernels.cache_clear()


def test_verify_fallback_and_dynamic_commit_reuse_warmed_kernels(npu_warmup_env):
    npu, compiler = npu_warmup_env
    kernels = resolve_tilelang_ops(GDNRecoverSSMContract(2, 8, "bfloat16", max_cube_blocks=24, max_vector_blocks=48))
    assert isinstance(kernels.verify, partial) and isinstance(kernels.commit, partial)
    assert kernels.verify.keywords["chunked_kernel"] is _default_verify_kernels(0)[0]
    assert kernels.commit.keywords["plan_jit"] is _default_commit_kernels(0)[0]
    assert _default_verify_kernels(0)[0] is not _default_verify_kernels(1)[0]
    assert _default_commit_kernels(0)[0] is not _default_commit_kernels(1)[0]
    worker = make_mock_worker()
    with patch.dict(sys.modules, {"tilelang": None}), worker.model_runner.jit_warmup_registry.activate():
        kernels.register_warmup(**_WARMUP_KW)

    with (
        patch.object(kw, "HAS_TRITON", False),
        patch.object(kw, "HAS_TILELANG", True),
        patch.object(kw, "_register_dcp_warmup"),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)

    # 2 chunked + 2 recurrent verify layouts, 2 plans, compact and state commit.
    assert compiler.call_count == 8
    compiler.reset_mock()

    # Preserve the real input layout and dispatch. Only the returned device and JIT are simulated.
    from vllm_ascend.ops.tilelang.gdn_recoverssm import verify

    prepare = verify.prepare

    def simulate_device(*args, **kwargs):
        _, cfg, views = prepare(*args, **kwargs)
        return SimpleNamespace(device=SimpleNamespace(type="npu"), numel=lambda: 1), cfg, views

    packed = torch.empty(1, 4, 12, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((2, 2, 8), dim=2)
    unaligned_k = torch.empty(packed.numel() + 1, dtype=k.dtype)[1:].view_as(packed)[:, :, 2:4]
    gate = torch.empty(4, 8, dtype=torch.bfloat16)
    for key, name in ((k, "chunked_kernel"), (unaligned_k, "recurrent_kernel")):
        args = (torch.zeros(8), gate, gate, torch.zeros(8, dtype=torch.bfloat16), q, key, v)
        kwargs = dict(
            checkpoint_state=torch.empty(4, 8, 128, 128, dtype=torch.bfloat16),
            replay_cache=torch.empty(4, 8, 4, 257),
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            state_indices=torch.tensor([1], dtype=torch.int32),
            spec_query_len=4,
        )
        jit = kernels.verify.keywords[name].kernel()
        with patch.object(verify, "prepare", simulate_device):
            kernels.verify(*args, **kwargs)
        jit.assert_called_once()

    # Changing live batch size should reuse the same plan kernel.
    plan = torch.zeros((6, 16), dtype=torch.int32)
    descriptors = kernels.prepare_commit(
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
    for batch, capturing in ((1, False), (5, True)):
        npu.is_current_stream_capturing.return_value = capturing
        kernels.commit(
            descriptors,
            torch.ones(batch, dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            torch.arange(batch + 1, dtype=torch.int32),
        )
    compiler.assert_not_called()


def test_registered_kernels_lower_with_dynamic_scalars(monkeypatch):
    tilelang = pytest.importorskip("tilelang")
    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    expected = {
        ChunkedVerifyJitKernel: ["rows", "pages"],
        RecurrentVerifyJitKernel: ["rows", "pages", "tokens"],
        PlanJitKernel: ["batch", "width", "table_stride0", "requests", "pages"],
        CompactJitKernel: ["batch", "pages"],
        StateCommitJitKernel: ["batch", "pages"],
        GenericCommitJitKernel: ["batch", "pages"],
    }

    # Lower one real registration per wrapper without launching anything on device.
    def lower_once(wrapper, jit_impl, args, kwargs):
        tail = expected.pop(type(wrapper), None)
        if tail is not None:
            func = jit_impl.get_tir(*args, **kwargs)
            assert [str(p.name) for p in func.params][-len(tail) :] == tail
            assert tilelang.lower(func, target="ascend").kernel_source

    monkeypatch.setattr(_GDNTileLangJitKernel, "launch", lower_once)
    registry = make_registry()
    with registry.activate():
        for contract in (GDNRecoverSSMContract(2, 8, "bfloat16"), GDNRecoverSSMContract(2, 8, "float32")):
            kernels = resolve_tilelang_ops(contract)
            kernels.register_warmup(**_WARMUP_KW)
    registry.warmup()
    assert not expected
