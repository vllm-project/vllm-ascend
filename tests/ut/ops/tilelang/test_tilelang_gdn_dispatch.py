# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch, binding and geometry contracts for the A5 TileLang GDN operators."""

from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang import gdn_recoverssm as pkg
from vllm_ascend.ops.tilelang.gdn_recoverssm import (
    GDNRecoverSSMContract,
    commit,
    compact,
    resolve_tilelang_ops,
    validate_geometry,
    verify,
)


def _make_bound_commit(dtype, window, conv_dim_stride=1):
    events = []
    plan = torch.zeros((6, 8), dtype=torch.int32)
    st = torch.zeros((2, 2, 1), dtype=torch.int64)
    ct = torch.zeros((4, 1), dtype=torch.int64)
    mocks = {k: Mock(side_effect=lambda *a, _k=k: events.append(_k)) for k in ("plan", "compact", "state", "generic")}
    bound = commit.bind_commit(
        plan=plan,
        state_table=st,
        conv_table=ct,
        checkpoint=torch.zeros((4, 2, 128, 128), dtype=dtype),
        replay=torch.zeros((4, 2, window, 257), dtype=torch.float32),
        conv=torch.zeros((4, 512, 3 + window - 1), dtype=torch.bfloat16),
        window=window,
        history=3,
        conv_dim_stride=conv_dim_stride,
        plan_jit=mocks["plan"],
        compact_jit=mocks["compact"],
        state_jit=mocks["state"],
        generic_jit=mocks["generic"],
    )
    return bound, events, plan, st, mocks


def test_geometry_validation():
    for dtype in ("bfloat16", "float32"):
        validate_geometry(2, 8, 128, 128, 4, dtype)
    for window, dtype in ((0, "float32"), (33, "float32"), (4, "float16")):
        with pytest.raises(ValueError):
            validate_geometry(2, 8, 128, 128, window, dtype)


@pytest.mark.parametrize(
    "dtype,window,conv,expected",
    [
        (torch.bfloat16, 4, True, ["plan", "compact", "state"]),
        (torch.bfloat16, 4, False, ["plan", "state"]),
        (torch.float32, 4, True, ["plan", "generic"]),
        (torch.bfloat16, 6, True, ["plan", "generic"]),
    ],
)
def test_commit_dispatch_and_binder_contract(dtype, window, conv, expected):
    bound, events, plan, st, mocks = _make_bound_commit(dtype, window, conv_dim_stride=None)
    bound(
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([0, 4, 8], dtype=torch.int32),
        commit_conv=conv,
    )
    assert events == expected
    plan_key, plan_inputs, batch, width, table_stride0 = mocks["plan"].call_args.args
    assert (batch, width, table_stride0, plan_key.capacity) == (2, 1, 1, 8)
    assert plan_inputs[-1].data_ptr() == plan.data_ptr()
    if "state" in expected:
        state_key, st_arg, _, _, _, s_batch, s_pages = mocks["state"].call_args.args
        assert st_arg.data_ptr() == st.data_ptr()
        assert (s_batch, s_pages, state_key.layers) == (2, 4, 1)
    if "compact" in expected:
        assert mocks["compact"].call_args.args[0].shared_dim_stride is None


@pytest.mark.parametrize("dtype,window", [(torch.float32, 4), (torch.bfloat16, 8)])
def test_nonfused_verify_uses_simt_path(monkeypatch, dtype, window):
    q = torch.zeros((1, 4, 2, 128), dtype=torch.bfloat16)
    out = NS(device=NS(type="npu", index=0), numel=lambda: 1)
    cfg = (tuple((16, (1,), "bfloat16") for _ in range(12)), 1, 2, 8, 4, window, 8, 64, True, 128**-0.5, 1.0, 20.0)
    monkeypatch.setattr(verify, "prepare", Mock(return_value=(out, cfg, ("input",))))
    simt_jit, fused_jit = Mock(), Mock(side_effect=AssertionError("unexpected fused"))
    result = verify.verify(
        None,
        None,
        None,
        None,
        q,
        q,
        q,
        checkpoint_state=torch.zeros((4, 8, 128, 128), dtype=dtype),
        spec_query_len=window,
        state_indices=torch.tensor([1]),
        fused_kernel=fused_jit,
        simt_kernel=simt_jit,
    )
    assert result is out
    simt_jit.assert_called_once()
    assert simt_jit.call_args.args[1:] == (("input",), 1, 4)


def test_compact_ub_budget_and_per_worker_isolation(monkeypatch):
    assert compact.compact_geometry(5120, 3, "bfloat16", True) == (5120, 122880)
    for channels, dtype in ((8192, "bfloat16"), (5120, "float32")):
        tile, ub = compact.compact_geometry(channels, 3, dtype, True)
        assert tile < channels and ub <= 128 * 1024 and tile % 256 == 0
    assert commit.static_state_parts_per_task(12, 24, 128, 64) == 4

    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    c = GDNRecoverSSMContract(8, 24, "bfloat16", max_cube_blocks=28, max_vector_blocks=56)
    k1, k2 = resolve_tilelang_ops(c), resolve_tilelang_ops(c)
    assert isinstance(k1.verify, partial) and k1.verify.keywords["cube_block_cap"] == 28
    assert k1.verify.keywords["fused_kernel"] is not k2.verify.keywords["fused_kernel"]
    assert k1.bind_commit.keywords["state_jit"] is not k2.bind_commit.keywords["state_jit"]
