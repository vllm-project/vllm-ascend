# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for DSpark probabilistic sampling and resampling accuracy.

Harness note:
  These tests load the production Triton kernels verbatim (via AST extraction of
  top-level definitions) from ``categorical_sample.py`` and ``resample.py`` and
  execute them under Triton's CPU interpreter without requiring NPU hardware.
  Only the NPU runtime/launch helpers are stubbed:
    - ``get_vectorcore_num`` -> ``1`` and ``init_device_properties_triton`` -> no-op;
    - ``spec_step_seed`` -> deterministic bitwise mix for drafting tests;
    - deprecated Ascend-only kwarg ``has_auto_blockify_blacklist_op`` stripped;
    - NumPy 2.x bool-vs-int bitwise compatibility shim in ``InterpreterBuilder``.
  All RNG draws use Triton's real, unmocked Philox ``tl.rand`` / ``tl.randint``
  with strictly valid IEEE-754 ``[0, 1)`` values.
"""

import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]

# Real unmocked Philox (seed, pos) pairs producing strictly valid [0, 1) FP32 draws:
#   tl.rand(tl.randint(42, 13740194), [0])            == 0x3f7fffff (1 - 2^-24)
#   tl.rand(tl.randint(42, 3275148), [0])             == 0x3f7ffff8 (1 - 8*2^-24)
#   tl.rand(tl.randint(42, 3811159 + (1<<29)), [0])   == 0x3f7ffffc (1 - 4*2^-24)
_PHILOX_SEED = 42
_POS_U_MAX = 13740194
_POS_U_NEAR_ONE = 3275148
_POS_RESAMPLE_NEAR_ONE = 3811159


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
        yield SimpleNamespace(cat=cat, res=res)

    if restored_mock and saved_runtime is not None:
        sys.modules["triton.runtime"] = saved_runtime


def test_resample_zero_residual_mass_falls_back_to_target_argmax(interpreted_kernels):
    """Sharp post-top_p residual underflow must emit target argmax across blocks, not token 0 (<bos>)."""
    res = interpreted_kernels.res
    # Multi-block vocab (3 blocks of 1024) with argmax in block 2 and a NaN in block 0.
    vocab_size = 2500
    target_logits = torch.full((2, vocab_size), float("-inf"), dtype=torch.float32)
    target_logits[0, 5] = float("nan")
    target_logits[0, 2137] = 20.0
    target_logits[1, 42] = 20.0
    # Unmasked draft logits with gap=14.0: draft_lse rounds to 20.0 in FP32 so
    # target_prob == draft_prob == 1.0 and residual mass underflows to 0.0 everywhere.
    draft_logits = torch.full((1, 1, vocab_size), -15.0, dtype=torch.bfloat16)
    draft_logits[0, 0, 2137] = 20.0
    draft_logits[0, 0, 777] = 6.0

    sampled = torch.full((1, 2), -1, dtype=torch.int64)
    num_sampled = torch.tensor([0], dtype=torch.int32)
    res.resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.tensor([20.0], dtype=torch.float32),
        draft_logits=draft_logits,
        draft_rejected_logsumexp=torch.logsumexp(draft_logits[0, 0:1].float(), dim=-1),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0, 0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1, 777], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([12345], dtype=torch.int64),
        pos=torch.tensor([10, 11], dtype=torch.int32),
    )

    assert sampled[0, 0].item() == 2137
    assert num_sampled[0].item() == 1


def test_resample_block_verification_zero_residual_falls_back_to_target_argmax(interpreted_kernels):
    """Block verification with p_tau * target_prob <= draft_prob must emit target argmax, not <bos>."""
    res = interpreted_kernels.res
    vocab_size = 2500
    target_logits = torch.full((3, vocab_size), float("-inf"), dtype=torch.float32)
    target_logits[:, 1888] = 10.0
    draft_logits = torch.full((1, 2, vocab_size), -15.0, dtype=torch.bfloat16)
    draft_logits[0, 1, 1888] = 10.0
    draft_logits[0, 1, 333] = 8.0  # draft_prob(1888) ~= 0.88 > p_tau (0.5) * 1.0

    sampled = torch.full((1, 3), -1, dtype=torch.int64)
    num_sampled = torch.tensor([1], dtype=torch.int32)  # rejected at step 1
    res.resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=target_logits,
        target_rejected_logsumexp=torch.logsumexp(target_logits[1:2], dim=-1),
        draft_logits=draft_logits,
        draft_rejected_logsumexp=torch.logsumexp(draft_logits[0, 1:2].float(), dim=-1),
        cu_num_logits=torch.tensor([0, 3], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0, 0, 0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1, 1888, 333], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([12345], dtype=torch.int64),
        pos=torch.tensor([10, 11, 12], dtype=torch.int32),
        cumulative_log_p=torch.tensor([math.log(0.5), 0.0, 0.0], dtype=torch.float32),
        use_block_verification=True,
    )

    assert sampled[0, 1].item() == 1888
    assert num_sampled[0].item() == 2


def test_resample_normal_hot_path_and_greedy_bonus(interpreted_kernels):
    """Normal positive-residual resampling and greedy bonus preserve exact semantics."""
    res = interpreted_kernels.res
    vocab_size = 2500

    # 1. Normal positive-residual path (cold argmax loop is not taken).
    target_logits = torch.full((2, vocab_size), float("-inf"), dtype=torch.float32)
    target_logits[0, 1500] = 5.0
    target_logits[0, 42] = 0.0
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
        draft_sampled=torch.tensor([-1, 42], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([7], dtype=torch.int64),
        pos=torch.tensor([1, 2], dtype=torch.int32),
    )
    assert sampled[0, 0].item() == 1500
    assert num_sampled[0].item() == 1

    # 2. Greedy bonus path uses local_max / local_argmax directly.
    bonus_logits = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32)
    bonus_logits[0, 2222] = 9.0
    sampled_g = torch.full((1, 1), -1, dtype=torch.int64)
    num_sampled_g = torch.tensor([0], dtype=torch.int32)
    res.resample(
        sampled=sampled_g,
        num_sampled=num_sampled_g,
        target_logits=bonus_logits,
        target_rejected_logsumexp=torch.zeros(1),
        draft_logits=None,
        draft_rejected_logsumexp=torch.zeros(1),
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1], dtype=torch.int64),
        temperature=torch.tensor([0.0], dtype=torch.float32),
        seed=torch.tensor([7], dtype=torch.int64),
        pos=torch.tensor([1], dtype=torch.int32),
    )
    assert sampled_g[0, 0].item() == 2222
    assert num_sampled_g[0].item() == 1


def test_categorical_sample_fp32_rounding_avoids_oob_and_zero_mass_blocks(interpreted_kernels):
    """Real [0, 1) FP32 sum vs cumsum rounding must not emit OOB or zero-mass tokens."""
    cat = interpreted_kernels.cat
    vocab_size = 152064  # 18 * 8192 + 4608: fine blocks 5..7 of block 18 lie past vocab_size.
    eps_logit = float(np.log(2**-24))

    # 1. Fine-block rounding inside the partial tail coarse block (block 18).
    # Unpatched kernel falls back to fine block 7 -> OOB token 154624 >= 152064.
    oob_logits = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32)
    oob_logits[0, 18 * 8192 + 5] = 0.0
    for fb in range(1, 5):
        oob_logits[0, 18 * 8192 + fb * 1024 + 77] = eps_logit
    expected_fine_tok = 18 * 8192 + 4 * 1024 + 77

    out_fine = cat._categorical_sample(
        oob_logits,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([_PHILOX_SEED], dtype=torch.int64),
        torch.tensor([_POS_U_MAX], dtype=torch.int32),
        apply_temperature=True,
    )
    assert out_fine[0].item() == expected_fine_tok
    assert out_fine[0].item() < vocab_size

    # 2. Coarse-block rounding with zero-mass trailing block 18 and prefix_before > threshold.
    # Unpatched kernel emits -inf token 147456 (or 139264 if block_threshold goes negative).
    coarse_logits = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32)
    coarse_logits[0, 5] = 0.0
    for b in range(1, 18):
        coarse_logits[0, b * 8192 + 123] = eps_logit
    expected_coarse_tok = 17 * 8192 + 123

    out_coarse = cat._categorical_sample(
        coarse_logits,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([_PHILOX_SEED], dtype=torch.int64),
        torch.tensor([_POS_U_NEAR_ONE], dtype=torch.int32),
        apply_temperature=True,
    )
    assert out_coarse[0].item() == expected_coarse_tok
    assert torch.isfinite(coarse_logits[0, out_coarse[0].item()])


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


def test_resample_fp32_rounding_avoids_zero_mass_tail_block(interpreted_kernels):
    """Real [0, 1) FP32 sum vs cumsum rounding in resample must stay on positive-mass blocks."""
    res = interpreted_kernels.res

    # 1. Residual path with trailing all-(-inf) block 33.
    vocab_res = 34816
    eps25 = float(np.log(2**-25))
    res_logits = torch.full((2, vocab_res), float("-inf"), dtype=torch.float32)
    res_logits[0, 7] = -30.0
    res_logits[0, 19] = 0.0
    for b in range(1, 33):
        res_logits[0, b * 1024 + 42] = eps25
    res_logits[1, 19] = 0.0
    expected_res = 32 * 1024 + 42

    sampled = torch.full((1, 2), -1, dtype=torch.int64)
    num_sampled = torch.tensor([0], dtype=torch.int32)
    res.resample(
        sampled=sampled,
        num_sampled=num_sampled,
        target_logits=res_logits,
        target_rejected_logsumexp=torch.logsumexp(res_logits[0:1], dim=-1),
        draft_logits=None,
        draft_rejected_logsumexp=torch.zeros(1),
        cu_num_logits=torch.tensor([0, 2], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0, 0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1, 7], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([_PHILOX_SEED], dtype=torch.int64),
        pos=torch.tensor([_POS_RESAMPLE_NEAR_ONE, _POS_RESAMPLE_NEAR_ONE + 1], dtype=torch.int32),
    )
    assert sampled[0, 0].item() == expected_res
    assert torch.isfinite(res_logits[0, sampled[0, 0].item()])

    # 2. Bonus path with trailing all-(-inf) blocks 5..7.
    vocab_bonus = 8192
    eps24 = float(np.log(2**-24))
    bonus_logits = torch.full((1, vocab_bonus), float("-inf"), dtype=torch.float32)
    bonus_logits[0, 19] = 0.0
    for b in range(1, 5):
        bonus_logits[0, b * 1024 + 42] = eps24
    expected_bonus = 4 * 1024 + 42

    sampled_b = torch.full((1, 1), -1, dtype=torch.int64)
    num_sampled_b = torch.tensor([0], dtype=torch.int32)
    res.resample(
        sampled=sampled_b,
        num_sampled=num_sampled_b,
        target_logits=bonus_logits,
        target_rejected_logsumexp=torch.zeros(1),
        draft_logits=None,
        draft_rejected_logsumexp=torch.zeros(1),
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
        expanded_idx_mapping=torch.tensor([0], dtype=torch.int32),
        draft_sampled=torch.tensor([-1], dtype=torch.int64),
        temperature=torch.tensor([1.0], dtype=torch.float32),
        seed=torch.tensor([_PHILOX_SEED], dtype=torch.int64),
        pos=torch.tensor([_POS_U_MAX], dtype=torch.int32),
    )
    assert sampled_b[0, 0].item() == expected_bonus
    assert torch.isfinite(bonus_logits[0, sampled_b[0, 0].item()])
