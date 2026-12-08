# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch, binding and geometry contracts for the frozen A5 operators."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang.gdn_recoverssm import validate_geometry


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("window", [1, 4, 32])
def test_a5_geometry_supports_both_state_precisions(dtype, window):
    validate_geometry(2, 8, 128, 128, window, dtype)


@pytest.mark.parametrize("window,dtype", [(0, "float32"), (33, "float32"), (4, "float16")])
def test_a5_unsupported_geometry_fails_before_launch(window, dtype):
    with pytest.raises(ValueError):
        validate_geometry(2, 8, 128, 128, window, dtype)


@pytest.fixture
def ops():
    pytest.importorskip("tilelang.ascend.language")
    from vllm_ascend.ops.tilelang.gdn_recoverssm import commit, compact, verify

    commit.compiled_commit.cache_clear()
    yield NS(commit=commit, compact=compact, verify=verify)
    commit.compiled_commit.cache_clear()


def config(dtype="bfloat16", window=4, conv=True):
    return (
        8,
        12,
        19,
        24,
        window,
        5120,
        3,
        16,
        (8, (1,), "int32"),
        dtype,
        "bfloat16",
        (16384, 128, 1),
        (window * 257, 257, 1),
        True,
        conv,
    )


@pytest.mark.parametrize(
    "dtype,window,conv,expected",
    [
        ("bfloat16", 4, True, ["compact", "state"]),
        ("bfloat16", 4, False, ["state"]),
        ("float32", 4, True, ["generic"]),
        ("bfloat16", 6, True, ["generic"]),
    ],
)
def test_dispatch_retains_single_state_launch_and_compact_order(monkeypatch, ops, dtype, window, conv, expected):
    events = []
    module = ops.commit
    monkeypatch.setattr(module, "state_commit_kernel", lambda *a: NS(kind="state"))
    monkeypatch.setattr(module, "compact_kernel", lambda *a, **k: NS(kind="compact"))
    monkeypatch.setattr(module, "commit_kernel", lambda *a: NS(kind="generic"))
    monkeypatch.setattr(module.tilelang, "compile", lambda op, **k: lambda *a: events.append(op.kind))
    module.compiled_commit(*config(dtype, window, conv), conv_dim_stride=1)("tables")
    assert events == expected


def test_binder_uses_explicit_plan_storage_and_fixed_cache_geometry(monkeypatch, ops):
    m = ops.commit
    plan = torch.zeros((6, 8), dtype=torch.int32)
    st = torch.zeros((2, 2, 1), dtype=torch.int64)
    ct = torch.zeros((4, 1), dtype=torch.int64)
    checkpoint = torch.zeros((4, 2, 128, 128), dtype=torch.bfloat16)
    replay = torch.zeros((4, 2, 4, 257), dtype=torch.float32)
    conv = torch.zeros((4, 512, 6), dtype=torch.bfloat16)
    bound = m.bind_commit(
        plan=plan,
        state_table=st,
        conv_table=ct,
        checkpoint=checkpoint,
        replay=replay,
        conv=conv,
        window=4,
        history=3,
        conv_dim_stride=None,
    )
    events = []
    plan_launch = Mock(side_effect=lambda *a: events.append("plan"))
    state_launch = Mock(side_effect=lambda *a: events.append("state"))
    monkeypatch.setattr(m, "compiled_plan", Mock(return_value=plan_launch))
    compiler = Mock(return_value=state_launch)
    monkeypatch.setattr(m, "compiled_commit", compiler)
    bound(
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([0, 4, 8], dtype=torch.int32),
    )
    assert events == ["plan", "state"]
    assert plan_launch.call_args.args[-1].data_ptr() == plan.data_ptr()
    assert state_launch.call_args.args[0].data_ptr() == st.data_ptr()
    assert compiler.call_args.kwargs == {"conv_dim_stride": None}
    assert all(t is not None for t in plan_launch.call_args.args)


@pytest.mark.parametrize("dtype,window", [(torch.float32, 4), (torch.bfloat16, 8)])
def test_nonfused_verify_uses_simt_without_projection_workspace(monkeypatch, ops, dtype, window):
    q = torch.zeros((1, 4, 2, 128), dtype=torch.bfloat16)
    out = NS(device=NS(type="npu"), numel=lambda: 1)
    monkeypatch.setattr(ops.verify, "prepare", Mock(return_value=(out, ("config",), ("input",))))
    simt = Mock()
    monkeypatch.setattr(ops.verify, "compiled", Mock(return_value=simt))
    fused = Mock(side_effect=AssertionError("unexpected mixed verify"))
    monkeypatch.setattr(ops.verify, "compile_fused", fused)
    state = torch.zeros((4, 8, 128, 128), dtype=dtype)
    result = ops.verify.verify(
        None, None, None, None, q, q, q, checkpoint_state=state, spec_query_len=window, state_indices=torch.tensor([1])
    )
    assert result is out
    simt.assert_called_once_with("input")
    fused.assert_not_called()


def test_compact_geometry_stays_within_frozen_ub_budget(ops):
    assert ops.compact.compact_geometry(5120, 3, "bfloat16", True) == (5120, 122880)
    for channels, dtype in [(8192, "bfloat16"), (5120, "float32")]:
        tile, ub = ops.compact.compact_geometry(channels, 3, dtype, True)
        assert tile < channels and ub <= 128 * 1024 and tile % 256 == 0
    assert ops.commit.state_task_geometry(32, 12, 24, 128, 64) == (4, 6, 64)


def test_contract_default_caps_return_unwrapped_ops(ops):
    from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops

    kernels = resolve_tilelang_ops(GDNRecoverSSMContract(2, 6, "bfloat16"))
    assert kernels.verify is ops.verify.verify
    assert kernels.bind_commit is ops.commit.bind_commit


def test_contract_forwards_physical_core_block_caps(monkeypatch, ops):
    from functools import partial

    from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops

    kernels = resolve_tilelang_ops(GDNRecoverSSMContract(8, 24, "bfloat16", max_cube_blocks=28, max_vector_blocks=56))
    assert isinstance(kernels.verify, partial)
    assert kernels.verify.keywords == {"cube_block_cap": 28, "block_cap": 56}
    assert isinstance(kernels.bind_commit, partial)
    assert kernels.bind_commit.keywords == {"block_cap": 56}

    # Verify non-divisible task counts (e.g. 96 * 8 = 768 tasks with 28 AICs) cap at 28 without divisor fallback.
    q = torch.zeros((1, 384, 8, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 384, 24, 128), dtype=torch.bfloat16)
    state = torch.zeros((10, 24, 128, 128), dtype=torch.bfloat16)
    replay = torch.zeros((10, 24, 4, 257), dtype=torch.float32)
    offsets = torch.arange(0, 385, 4, dtype=torch.int32)
    ids = torch.ones(96, dtype=torch.int32)
    fake_out = NS(device=NS(type="npu"), numel=lambda: 384)
    fake_inputs = tuple(torch.zeros((16, 128)) if i == 7 else torch.zeros(16) for i in range(12))
    monkeypatch.setattr(ops.verify, "prepare", Mock(return_value=(fake_out, ("cfg",), fake_inputs)))
    fused_launch = Mock()
    fused_compiler = Mock(return_value=fused_launch)
    monkeypatch.setattr(ops.verify, "compile_fused", fused_compiler)
    kernels.verify(
        torch.zeros(24),
        torch.zeros((384, 24), dtype=torch.bfloat16),
        torch.zeros((384, 24), dtype=torch.bfloat16),
        torch.zeros(24),
        q,
        q,
        v,
        checkpoint_state=state,
        replay_cache=replay,
        query_start_loc=offsets,
        state_indices=ids,
        spec_query_len=4,
    )
    assert fused_compiler.call_args.args == (("cfg",), 384, 28)
