# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang_recoverssm_a3 import backend, recovery


@pytest.mark.parametrize("hk,hv", [(4, 16), (2, 8)])
def test_a3_verify_preserves_fp32_storage(monkeypatch, hk, hv):
    q = torch.zeros(1, 4, hk, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 4, hv, 128, dtype=torch.bfloat16)
    h = torch.zeros(3, hv, 128, 128)
    replay = torch.zeros(3, hv, 4, 257)
    gate = torch.zeros(4, hv, dtype=torch.bfloat16)
    launch = Mock()
    factory = Mock(return_value=object())
    monkeypatch.setattr(backend, "_launch", launch)
    monkeypatch.setattr(backend, "_verify", factory)
    result = backend.verify_step(
        torch.zeros(hv),
        gate,
        gate,
        torch.zeros(hv, dtype=torch.bfloat16),
        q,
        q,
        v,
        checkpoint_state=h,
        replay_cache=replay,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        state_indices=torch.tensor([1], dtype=torch.int32),
        spec_query_len=4,
        use_qk_l2norm_in_kernel=False,
    )
    assert result.shape == v.shape
    assert launch.call_args.args[8] is h
    assert launch.call_args.args[9] is replay
    assert h.dtype == torch.float32


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("conv", [False, True])
def test_a3_recovery_chain_uses_same_plan_and_order(monkeypatch, align, conv):
    from vllm_ascend.ops.triton.mamba import prepare_commit_plan as planner

    events = []
    monkeypatch.setattr(planner, "prepare_commit_plan", lambda *a, **k: events.append(("plan", a, k)))
    monkeypatch.setattr(backend, "compact", lambda *a, **k: events.append(("compact", a, k)))
    monkeypatch.setattr(backend, "commit", lambda *a, **k: events.append(("commit", a, k)))
    rows = tuple(torch.zeros(2, dtype=torch.int32) for _ in range(6))
    tensors = [torch.zeros(2, dtype=torch.int32) for _ in range(3)]
    recovery.commit(
        *tensors,
        conv=object(),
        checkpoint=object(),
        replay=object(),
        plan_rows=rows,
        conv_table=(1, 2, 3, 4),
        state_table=object(),
        spec_query_len=4,
        history_len=3,
        conv_dim_stride=1,
        table=torch.ones(2, 2, dtype=torch.int32) if align else None,
        computed=tensors[0] if align else None,
        block_size=1024 if align else None,
        commit_conv=conv,
    )
    assert [x[0] for x in events] == (["plan", "compact", "commit"] if conv else ["plan", "commit"])
    assert events[0][1][3] is rows[0]
    assert events[-1][1][4] is rows[0]
    assert events[-1][2]["align_mode"] is align
