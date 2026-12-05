# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for DSpark probabilistic sampling and resampling accuracy."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def _load_triton_interpreter_modules():
    """Load production categorical_sample and resample kernels under Triton's CPU interpreter."""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("triton is not installed")

    # tests/ut/conftest.py replaces sys.modules["triton.runtime"] with a MagicMock
    # on CPU-only runners. Temporarily restore the real module when available.
    saved_runtime = sys.modules.get("triton.runtime")
    restored_mock = isinstance(saved_runtime, MagicMock)
    if restored_mock:
        sys.modules.pop("triton.runtime", None)
    try:
        import triton
        from triton import language as tl  # type: ignore[import-untyped]
        from triton.runtime import interpreter as interp  # type: ignore[import-untyped]
        from triton.runtime.interpreter import InterpretedFunction  # type: ignore[import-untyped]
        from triton.runtime.jit import JITFunction  # type: ignore[import-untyped]
    except Exception as exc:
        if restored_mock and saved_runtime is not None:
            sys.modules["triton.runtime"] = saved_runtime
        pytest.skip(f"triton CPU interpreter unavailable: {exc}")

    def _jit(fn=None, **_kwargs):
        if fn is not None:
            return InterpretedFunction(fn)
        return lambda f: InterpretedFunction(f)

    def _exec_module(rel_path: str, extra_globals: dict) -> ModuleType:
        path = ROOT / rel_path
        mod = ModuleType(f"interp_{path.stem}")
        mod.__dict__.update(
            torch=torch,
            tl=tl,
            triton=SimpleNamespace(jit=_jit, next_power_of_2=triton.next_power_of_2, cdiv=triton.cdiv),
            **extra_globals,
        )
        tree = ast.parse(path.read_text())
        tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))]
        tree.body.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), mod.__dict__)
        return mod

    return triton, tl, interp, InterpretedFunction, JITFunction, _exec_module, restored_mock, saved_runtime


@pytest.fixture(scope="module")
def interpreted_kernels():
    triton, tl, interp, InterpretedFunction, JITFunction, exec_module, restored_mock, saved_runtime = (
        _load_triton_interpreter_modules()
    )

    orig_binary_op = interp.InterpreterBuilder.binary_op

    def _compat_binary_op(self, lhs, rhs, op):
        if op in (np.bitwise_and, np.bitwise_or, np.bitwise_xor) and (
            lhs.data.dtype == np.bool_ or rhs.data.dtype == np.bool_
        ):
            return interp.TensorHandle(op(lhs.data.astype(np.bool_), rhs.data.astype(np.bool_)), lhs.dtype.scalar)
        return orig_binary_op(self, lhs, rhs, op)

    cat = exec_module(
        "vllm_ascend/ops/triton/sample/categorical_sample.py",
        dict(
            Callable=object,
            spec_step_seed=InterpretedFunction(lambda s, step: s ^ (step + 1)),
            get_vectorcore_num=lambda: 1,
            init_device_properties_triton=lambda: None,
        ),
    )
    res = exec_module(
        "vllm_ascend/ops/triton/spec_decode/resample.py",
        dict(
            get_vectorcore_num=lambda: 1,
            init_device_properties_triton=lambda: None,
        ),
    )

    orig_resample_kernel = res._resample_kernel

    class _DropAscendKwargs:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                kwargs.pop("has_auto_blockify_blacklist_op", None)
                return self.fn[grid](*args, **kwargs)

            return _launch

    res._resample_kernel = _DropAscendKwargs(orig_resample_kernel)

    def _make_const_rand(value: float):
        ns = {"tl": tl, "_val": value}
        exec("def _const_rand(_seed, idx):\n    return tl.full(idx.shape, _val, tl.float32)\n", ns)
        return InterpretedFunction(ns["_const_rand"])

    with pytest.MonkeyPatch.context() as mp:
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "runtime"):
            mp.setattr(triton.knobs.runtime, "interpret", True)
        mp.setattr(interp.InterpreterBuilder, "binary_op", _compat_binary_op)
        for mod_obj in (tl, getattr(tl, "standard", None), getattr(tl, "random", None)):
            if mod_obj is None:
                continue
            for name, helper in list(vars(mod_obj).items()):
                if isinstance(helper, JITFunction):
                    mp.setattr(mod_obj, name, InterpretedFunction(helper.fn))
        yield SimpleNamespace(cat=cat, res=res, tl=tl, make_const_rand=_make_const_rand)

    if restored_mock and saved_runtime is not None:
        sys.modules["triton.runtime"] = saved_runtime


def test_resample_zero_residual_mass_falls_back_to_target_argmax(interpreted_kernels):
    """Sharp post-top_p residual underflow must emit target argmax, not token 0 (<bos>)."""
    res = interpreted_kernels.res
    vocab_size = 200
    target_logits = torch.full((2, vocab_size), float("-inf"), dtype=torch.float32)
    target_logits[0, 137] = 10.0
    target_logits[1, 42] = 10.0
    draft_logits = torch.full((1, 1, vocab_size), float("-inf"), dtype=torch.float32)
    draft_logits[0, 0, 137] = 10.0

    sampled = torch.full((1, 2), -1, dtype=torch.int64)
    num_sampled = torch.tensor([0], dtype=torch.int32)
    res.resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.logsumexp(target_logits[0:1], dim=-1),
        draft_logits=draft_logits,
        draft_rejected_logsumexp=torch.logsumexp(draft_logits[0, 0:1], dim=-1),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0, 0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1, 137], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([12345], dtype=torch.int64),
        pos=torch.tensor([10, 11], dtype=torch.int32),
    )

    assert sampled[0, 0].item() == 137
    assert num_sampled[0].item() == 1


@pytest.mark.parametrize("vocab_size,token_id", [(9000, 5), (4096, 5)])
def test_categorical_sample_tail_fallback_avoids_zero_mass_blocks(
    interpreted_kernels, monkeypatch, vocab_size, token_id
):
    """When threshold >= sum(mass), select the last positive-mass coarse/fine block."""
    cat = interpreted_kernels.cat
    tl = interpreted_kernels.tl
    monkeypatch.setattr(tl, "rand", interpreted_kernels.make_const_rand(1.0))

    logits = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32)
    logits[0, token_id] = 3.0
    out = cat._categorical_sample(
        logits,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        apply_temperature=True,
    )
    assert out[0].item() == token_id


def test_categorical_sample_zero_total_mass_falls_back_to_greedy_token(interpreted_kernels):
    """When total_mass == 0, emit greedy_token rather than token 0 (<bos>)."""
    cat = interpreted_kernels.cat
    vocab_size = 1024
    sampled = torch.full((1,), -1, dtype=torch.int64)
    block_argmax = torch.tensor([[77]], dtype=torch.int64)
    block_max = torch.tensor([[1.0]], dtype=torch.float32)
    block_mass = torch.tensor([[0.0]], dtype=torch.float32)
    fine_mass = torch.zeros((1, 1, cat._NUM_FINE_BLOCKS), dtype=torch.float32)
    logits = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32)
    logits[0, 77] = 1.0

    cat._categorical_sample_kernel[(1,)](
        sampled,
        block_argmax,
        block_argmax.stride(0),
        block_max,
        block_max.stride(0),
        block_mass,
        block_mass.stride(0),
        fine_mass,
        fine_mass.stride(0),
        fine_mass.stride(1),
        logits,
        logits.stride(0),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int64),
        None,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1.0], dtype=torch.float32),
        1,
        vocab_size,
        1,
        COARSE_BLOCK_SIZE=cat._COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=cat._FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=cat._NUM_FINE_BLOCKS,
        PADDED_NUM_BLOCKS=1,
        APPLY_TEMPERATURE=True,
        IS_DRAFTING=False,
        PER_TOKEN_COL=False,
    )
    assert sampled[0].item() == 77


def test_resample_tail_fallback_avoids_zero_mass_tail_block(interpreted_kernels, monkeypatch):
    """When threshold >= sum(block_mass), resample picks the last positive-mass block."""
    res = interpreted_kernels.res
    tl = interpreted_kernels.tl
    monkeypatch.setattr(tl, "rand", interpreted_kernels.make_const_rand(1.0))

    vocab_size = 1500
    target_logits = torch.full((2, vocab_size), float("-inf"), dtype=torch.float32)
    target_logits[0, 7] = 5.0
    target_logits[0, 19] = 6.0
    target_logits[1, 19] = 6.0

    sampled = torch.full((1, 2), -1, dtype=torch.int64)
    num_sampled = torch.tensor([0], dtype=torch.int32)
    res.resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.logsumexp(target_logits[0:1], dim=-1),
        draft_logits=None,
        draft_rejected_logsumexp=torch.zeros(1),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0, 0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1, 7], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([7], dtype=torch.int64),
        pos=torch.tensor([1, 2], dtype=torch.int32),
    )
    assert sampled[0, 0].item() == 19


@pytest.mark.parametrize(
    "world_size,sharded,num_reqs,has_device_group,expect_broadcast",
    [
        (4, False, 3, True, True),
        (1, False, 3, True, False),
        (4, True, 3, True, False),
        (4, False, 0, True, False),
        (4, False, 3, False, False),
    ],
)
def test_dspark_sample_logits_broadcasts_replicated_tp_drafts(
    monkeypatch, world_size, sharded, num_reqs, has_device_group, expect_broadcast
):
    """Replicated TP > 1 draft sampling broadcasts rank-0 tokens to prevent rank divergence."""
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    import vllm_ascend.worker.v2.spec_decode.dspark.speculator as dspark_module
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator

    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec._sharded_sequential_comm = object() if sharded else None

    # Use a non-contiguous slice to confirm contiguous() is applied before broadcast.
    base_tokens = torch.arange(max(num_reqs, 1) * 2, dtype=torch.int64)[::2][:num_reqs]
    monkeypatch.setattr(DSparkSpeculator, "_sample_logits", lambda *_args, **_kwargs: base_tokens)

    device_group = object() if has_device_group else None
    tp_group = SimpleNamespace(world_size=world_size, ranks=[0, 1, 2, 3][:world_size], device_group=device_group)
    monkeypatch.setattr(dspark_module, "get_tp_group", lambda: tp_group)

    broadcast_calls: list[tuple[torch.Tensor, int, object]] = []

    def _fake_broadcast(tensor, src, group):
        assert tensor.is_contiguous()
        broadcast_calls.append((tensor, src, group))
        tensor.fill_(99)

    monkeypatch.setattr(dspark_module.dist, "broadcast", _fake_broadcast)

    result = spec._sample_logits(
        torch.zeros((num_reqs, 8)),
        torch.arange(num_reqs, dtype=torch.int32),
        torch.arange(num_reqs, dtype=torch.int32),
        step=0,
    )
    if expect_broadcast:
        assert len(broadcast_calls) == 1
        assert broadcast_calls[0][1] == 0
        assert broadcast_calls[0][2] is device_group
        assert result.tolist() == [99] * num_reqs
    else:
        assert broadcast_calls == []
        assert result.tolist() == base_tokens.tolist()
