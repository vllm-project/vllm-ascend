# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang_recoverssm_a3 import backend, recovery


@pytest.mark.parametrize("hk,hv", [(4, 16), (2, 8), (8, 24), (2, 6), (1, 3), (1, 1), (8, 32)])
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


def test_public_launcher_preserves_current_stream(monkeypatch):
    from types import SimpleNamespace

    current = Mock(return_value=SimpleNamespace(npu_stream=123))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=current), raising=False)
    kernel, arg = Mock(), torch.empty(1)
    backend._launch(kernel, arg)
    current.assert_called_once_with(arg.device)
    kernel.assert_called_once_with(arg, stream=123)


@pytest.mark.parametrize("hk,hv", [(1, 1), (1, 3), (8, 24)])
def test_generated_a3_verify_masks_tail_lane_without_changing_recurrence(monkeypatch, hk, hv):
    import inspect
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    language = SimpleNamespace(prim_func=lambda fn: fn, Tensor=lambda *a, **k: object())
    tilelang = SimpleNamespace(
        language=language,
        compile=lambda fn, **kw: fn,
        PassConfigKey=SimpleNamespace(TL_ASCEND_AUTO_SYNC=1, TL_ASCEND_MEMORY_PLANNING=2),
    )
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tilelang", tilelang)
        module = runpy.run_path(str(Path(backend.__file__).with_name("window_verify.py")))
        fn = module["build_window"](1, 3, 4, hv * 16384, hv * 1028, 1, hv, hv, hv * 128, hv, hk)
        cpp = inspect.getclosurevars(fn).nonlocals["cpp"]
        assert "@" not in cpp
        assert f"if (job < {hv})" in cpp
        assert cpp.index(f"if (job < {hv})") < cpp.index("slots.GetValue")


@pytest.mark.parametrize("rows", [0, 2])
def test_empty_verify_never_compiles_or_launches(monkeypatch, rows):
    factory = Mock(side_effect=AssertionError("empty kernel launch"))
    monkeypatch.setattr(backend, "_verify", factory)
    q = torch.empty(1, 0, 1, 128, dtype=torch.bfloat16)
    v = torch.empty(1, 0, 3, 128, dtype=torch.bfloat16)
    gate = torch.empty(0, 3, dtype=torch.bfloat16)
    out = backend.verify_step(
        torch.zeros(3),
        gate,
        gate,
        torch.zeros(3, dtype=torch.bfloat16),
        q,
        q,
        v,
        checkpoint_state=torch.zeros(1, 3, 128, 128),
        replay_cache=torch.zeros(1, 3, 4, 257),
        query_start_loc=torch.zeros(rows + 1, dtype=torch.int32),
        state_indices=torch.zeros(rows, dtype=torch.int32),
        spec_query_len=4,
        use_qk_l2norm_in_kernel=False,
    )
    assert out.shape == v.shape
    factory.assert_not_called()
