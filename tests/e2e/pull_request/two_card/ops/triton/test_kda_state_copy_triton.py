# SPDX-License-Identifier: Apache-2.0
"""Production-plan copy correctness adapted from PR #17301 at 5bcbad36fdc3.

Test-local worker plans are registered and compiled through JitWarmupRegistry
during setup, then exercised while compiler entry points are forbidden.
"""

import importlib

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops import kda_state_copy_plan as production


@torch.inference_mode()
def test_kda_state_copy_graph_replay_changed_indices_and_flags():
    backing = torch.full((12, 12, 128, 128), -23, dtype=torch.float32, device="npu")
    state = backing[1::3]
    for row in range(4):
        state[row].fill_(row + 1)
    indices = torch.tensor([0, 3, -1, 4], dtype=torch.int32, device="npu")
    flags = torch.ones(4, dtype=torch.bool, device="npu")
    packed = torch.empty((4, 12, 128, 128), device="npu")
    _copy_state(state, packed, indices, flags, False)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        _copy_state(state, packed, indices, flags, False)
    indices.copy_(torch.tensor([2, 1, 3, -1], dtype=torch.int32, device="npu"))
    flags.copy_(torch.tensor([True, False, True, True], device="npu"))
    graph.replay()
    expected = torch.zeros_like(packed, device="cpu")
    expected[0].fill_(3)
    expected[2].fill_(4)
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    assert torch.all(backing[0::3] == -23) and torch.all(backing[2::3] == -23)


@torch.inference_mode()
def test_kda_state_copy_address_beyond_four_gib():
    # Only touch small guards and two payloads; no 4 GiB host copy is needed.
    stride, offset, payload = 2**30 + 32, 16, 16
    backing = torch.empty(stride + offset + payload + 32, dtype=torch.float32, device="npu")
    backing[:64].fill_(-23)
    backing[-64:].fill_(-23)
    state = backing.as_strided((2, 1, 2, 8), (stride, 16, 8, 1), offset)
    state[0].fill_(3)
    state[1].fill_(7)
    assert state.stride(0) * state.element_size() > 2**32
    indices = torch.tensor([1, 0, -1, 2], dtype=torch.int32, device="npu")
    packed = torch.empty((4, 1, 2, 8), device="npu")
    _copy_state(state, packed, indices, None, False)
    expected = torch.zeros((4, 1, 2, 8))
    expected[0].fill_(7)
    expected[1].fill_(3)
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    packed.add_(10)
    _copy_state(state, packed, indices, None, True)
    torch.testing.assert_close(state[0].cpu(), torch.full((1, 2, 8), 13.0), rtol=0, atol=0)
    torch.testing.assert_close(state[1].cpu(), torch.full((1, 2, 8), 17.0), rtol=0, atol=0)
    assert torch.all(backing[:offset] == -23) and torch.all(backing[-32:] == -23)


@torch.inference_mode()
def test_kda_state_copy_empty_selection_and_inner_stride_rejection():
    state = torch.ones((2, 2, 3, 4), device="npu")
    empty = torch.empty((0, 2, 3, 4), device="npu")
    indices = torch.empty(0, dtype=torch.int32, device="npu")
    _copy_state(state, empty, indices, None, False)
    _copy_state(state, empty, indices, None, True)
    assert torch.all(state == 1)
    with pytest.raises(RuntimeError, match="dense inner"):
        _copy_state(state.transpose(-1, -2), torch.empty((0, 2, 4, 3), device="npu"), indices, None, False)


def _copy_state(state, packed, indices, flags, to_cache):
    """Placeholder replaced by the module-scoped, worker-plan adapter fixture."""
    raise AssertionError("Production plan fixture was not initialized")


@pytest.fixture(scope="module", autouse=True)
def prepared_state_copy():
    """Compile each test layout through the production plan before serving.

    Replaying the original assertions during startup discovers only test-local
    layouts. The formal cases then run with sealed plans and compiler APIs
    disabled; no process-global registration or JIT monkey-patch is installed
    by production code.
    """
    plans: dict[tuple, production.KDAStateCopyPlan] = {}
    preparing = True

    def copy(state, packed, indices, flags, to_cache):
        """Adapt a preallocated native test result to worker-plan execution."""
        signature = production.cache_signature(state)
        plan = plans.get(signature)
        if plan is None:
            if not preparing:
                # Preserve the original invalid-inner-layout assertion without
                # preparing a new plan (or entering JIT) during formal tests.
                production._validate_cache_layout(state)
                raise AssertionError("Unprepared production cache layout")
            registry = JitWarmupRegistry(None)
            with registry.activate():
                plan = production.KDAStateCopyPlan.prepare(state, 129)
            registry.warmup()
            plan.seal()
            plan._layer_name = "standalone_test"
            plans[signature] = plan
        if to_cache:
            plan.scatter(state, packed, indices)
        else:
            packed.copy_(plan.gather(state, indices, flags))

    def forbid_compile(*args, **kwargs):
        """Fail immediately if a formal test attempts compiler entry."""
        raise AssertionError("Compilation forbidden after KDA seal")

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(globals(), "_copy_state", copy)
        test_kda_state_copy_graph_replay_changed_indices_and_flags()
        test_kda_state_copy_address_beyond_four_gib()
        test_kda_state_copy_empty_selection_and_inner_stride_rejection()
        assert plans
        # Every plan was sealed before its first use, as production requires.
        assert all(plan._sealed for plan in plans.values())
        preparing = False
        patch.setattr(production._kda_state_copy_kernel, "run", forbid_compile)
        for name in ("triton", "triton.compiler", "triton.compiler.compiler", "triton.runtime.jit"):
            backend = importlib.import_module(name)
            if callable(getattr(backend, "compile", None)):
                patch.setattr(backend, "compile", forbid_compile)
        yield
        torch.npu.synchronize()
