# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the Qwen4Exp JIT warmup registrations."""

import importlib
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.triton_utils import HAS_TRITON

from tests.ut.model_executor.warmup.helpers import (
    make_mock_vllm_config,
    make_registry,
)
from vllm_ascend.ops.triton.qwen4_exp import qwen4_exp_warmup as warmup

# The compile keys need a real Triton kernel behind them; the
# without-device CI leg has no triton installed.
requires_triton = pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")

_HC_COUNT = 4
_HC_LOWRANK = 512
_HIDDEN_SIZE = 2048
_RMS_NORM_EPS = 1e-6

# The row count of the final combine kernels is a launch argument, so it
# specializes their compile key. Triton distinguishes three value classes.
_ROW_COUNT_CLASSES = (1, 16, 2)


@pytest.fixture(autouse=True)
def _next_power_of_2(monkeypatch):
    """The no-Triton shim has no next_power_of_2, which the constexpr
    helpers of the launchers use."""
    from vllm.triton_utils import triton

    if not hasattr(triton, "next_power_of_2"):
        monkeypatch.setattr(
            triton,
            "next_power_of_2",
            lambda n: 1 << (n - 1).bit_length(),
            raising=False,
        )


def _config() -> warmup.Qwen4ExpWarmupConfig:
    return warmup.Qwen4ExpWarmupConfig(
        hc_count=_HC_COUNT,
        hc_lowrank=_HC_LOWRANK,
        hidden_size=_HIDDEN_SIZE,
        rms_norm_eps=_RMS_NORM_EPS,
        dtype=torch.bfloat16,
    )


def _cases(kernel) -> list[dict]:
    """The warmup cases of one kernel owner."""
    for owner, cases in warmup.qwen4exp_warmup_variants(_config()):
        if owner is kernel:
            return cases
    raise AssertionError("the kernel owner has no warmup case")


def test_every_hc_kernel_has_a_variant():
    variants = warmup.qwen4exp_warmup_variants(_config())
    owners = [kernel for kernel, _cases in variants]
    assert len(owners) == len(set(owners))
    # Grouped RMSNorm, SiLU, the merged down+inject activation, gate mix
    # (plain and row-blocked), combine, final combine (plain and row-pair)
    # and the two combined combine+norm kernels.
    assert len(owners) == 10
    assert all(cases for _kernel, cases in variants)


@requires_triton
def test_launch_arguments_match_the_kernel_signature():
    for kernel, cases in warmup.qwen4exp_warmup_variants(_config()):
        argument_names = set(kernel.kernel.arg_names)
        for case in cases:
            assert set(case) == argument_names


@requires_triton
def test_constexprs_match_the_production_launch_config():
    from vllm_ascend.ops.triton.qwen4_exp.hc import (
        grouped_gemma_rmsnorm_config,
        hc_combine_config,
        hc_combine_final_norm_segmented_config,
        hc_combine_final_rowpair_config,
        hc_combine_norm_config,
        hc_down_silu_inject_config,
        hc_gate_mix_config,
        hc_gate_mix_row_block_config,
        hc_silu_config,
    )

    config = _config()
    dim = config.combine_dim
    expected = {
        warmup._GROUPED_GEMMA_RMSNORM_KERNEL: [
            grouped_gemma_rmsnorm_config(dim, _HC_COUNT, weight_shared, _RMS_NORM_EPS)
            for weight_shared in (True, False)
        ],
        warmup._HC_SILU_KERNEL: [hc_silu_config(_HC_LOWRANK, _HC_COUNT)] * 2,
        warmup._HC_DOWN_SILU_INJECT_KERNEL: [hc_down_silu_inject_config(_HC_LOWRANK, _HC_COUNT)],
        warmup._HC_GATE_MIX_KERNEL: [hc_gate_mix_config(dim, _HC_COUNT)],
        warmup._HC_GATE_MIX_ROW_BLOCK_KERNEL: [hc_gate_mix_row_block_config(dim, _HC_COUNT, False)],
        warmup._HC_COMBINE_KERNEL: [
            hc_combine_config(dim, _HC_COUNT, has_injection, 512) for has_injection in (True, False)
        ],
        warmup._HC_COMBINE_FINAL_KERNEL: [
            hc_combine_config(dim, _HC_COUNT, has_injection, 1024)
            for has_injection in (True, False)
            for _block_rows in _ROW_COUNT_CLASSES
        ],
        warmup._HC_COMBINE_FINAL_ROWPAIR_KERNEL: [
            hc_combine_final_rowpair_config(dim, _HC_COUNT, has_injection)
            for has_injection in (True, False)
            for _rows in _ROW_COUNT_CLASSES
        ],
        warmup._HC_COMBINE_NORM_KERNEL: [
            hc_combine_norm_config(
                dim,
                _HC_COUNT,
                has_injection,
                weight_shared,
                _RMS_NORM_EPS,
                streams_per_program,
                False,
                final_injection,
            )
            for has_injection in (True, False)
            for weight_shared, streams_per_program in (
                (True, 1),
                (False, 1),
                (False, _HC_COUNT),
            )
            for final_injection in (True, False)
        ],
        warmup._HC_COMBINE_FINAL_NORM_SEGMENTED_KERNEL: [
            hc_combine_final_norm_segmented_config(
                dim,
                _HC_COUNT,
                has_injection,
                weight_shared,
                _RMS_NORM_EPS,
                2,
                False,
            )
            for has_injection in (True, False)
            for weight_shared in (True, False)
        ],
    }
    for kernel, cases in warmup.qwen4exp_warmup_variants(config):
        constexpr_names = kernel.constexpr_arg_names
        wanted = expected[kernel]
        assert len(cases) == len(wanted)
        for case, reference in zip(cases, wanted):
            for name, value in reference.items():
                assert case[name] == value
            assert {name: case[name] for name in constexpr_names} == reference


@requires_triton
def test_constexpr_values_stay_exact_in_the_compile_key():
    """A constexpr is part of the key by value, so the key must never replace
    it with the representative of a runtime specialization class."""
    for kernel, cases in warmup.qwen4exp_warmup_variants(_config()):
        assert kernel.constexpr_arg_names
        for case in cases:
            inputs = dict(kernel.key_from_launch(**case).inputs)
            for name in kernel.constexpr_arg_names:
                assert inputs[name] == case[name]


def test_constexprs_come_from_the_kernel_declaration():
    """The key reads the constexpr declaration of the kernel, not the spelling
    of the argument names."""
    kernel = SimpleNamespace(arg_names=("x_ptr", "ROWS", "block"), constexprs=(2,))
    owner = warmup.Qwen4ExpJitKernel(kernel)
    key = owner.key_from_launch(
        x_ptr=TritonWarmupTensor(torch.bfloat16),
        # An uppercase runtime scalar still takes its specialization class.
        ROWS=24,
        # A lowercase constexpr stays exact.
        block=24,
    )

    assert owner.constexpr_arg_names == frozenset({"block"})
    inputs = dict(key.inputs)
    assert inputs["block"] == 24
    assert inputs["ROWS"] == triton_scalar_specialization_rep(24) == 2


def test_a_kernel_without_a_constexpr_declaration_is_reported():
    """Guessing would hide a kernel the owner cannot read."""
    owner = warmup.Qwen4ExpJitKernel(SimpleNamespace(arg_names=("x_ptr", "rows")))

    with pytest.raises(TypeError):
        owner.key_from_launch(x_ptr=TritonWarmupTensor(torch.bfloat16), rows=24)


@requires_triton
def test_runtime_scalars_use_their_specialization_class():
    """The row-blocked gate mix keeps its capacity out of the value class."""
    config = _config()
    (case,) = warmup._hc_gate_mix_row_block_cases(config)
    key = warmup._HC_GATE_MIX_ROW_BLOCK_KERNEL.key_from_launch(**case)
    inputs = dict(key.inputs)
    # do_not_specialize keeps the integer type only.
    assert inputs["rows"] == 2
    # A divisible row stride stays in the divisibility class.
    assert inputs["stride_x_row"] == 16


@requires_triton
def test_the_row_count_of_the_final_combine_covers_every_value_class():
    """The final combine takes the row count as a launch argument, so Triton
    specializes it: exact one, divisible by 16 and the generic class all
    occur at runtime."""
    for kernel in (warmup._HC_COMBINE_FINAL_KERNEL, warmup._HC_COMBINE_FINAL_ROWPAIR_KERNEL):
        cases = _cases(kernel)
        row_name = "block_rows" if kernel is warmup._HC_COMBINE_FINAL_KERNEL else "rows"
        classes = {triton_scalar_specialization_rep(case[row_name]) for case in cases}
        assert classes == {1, 16, 2}
        assert len(cases) == 2 * len(_ROW_COUNT_CLASSES)


def test_injection_stride_follows_the_merged_projection():
    """The injection is a column slice of the merged down+inject projection,
    so its row stride is the 16-padded merged width, not the stream count."""
    config = _config()
    merged_width = config.merged_width
    assert merged_width % 16 == 0

    for kernel in (warmup._HC_COMBINE_KERNEL,):
        for case in _cases(kernel):
            expected = merged_width if case["HAS_INJECTION"] else 0
            assert case["stride_injection_row"] == expected

    # The final combine and the segmented final norm read the contiguous
    # injection of the fused TextGatedResidual path instead.
    for kernel in (
        warmup._HC_COMBINE_FINAL_KERNEL,
        warmup._HC_COMBINE_FINAL_ROWPAIR_KERNEL,
        warmup._HC_COMBINE_FINAL_NORM_SEGMENTED_KERNEL,
    ):
        for case in _cases(kernel):
            expected = _HC_COUNT if case["HAS_INJECTION"] else 0
            assert case["stride_injection_row"] == expected

    # The plain norm reads the column slice, the fused final norm the
    # contiguous injection.
    for case in _cases(warmup._HC_COMBINE_NORM_KERNEL):
        if not case["HAS_INJECTION"]:
            assert case["stride_injection_row"] == 0
        elif case["FINAL_INJECTION"]:
            assert case["stride_injection_row"] == _HC_COUNT
        else:
            assert case["stride_injection_row"] == merged_width


def test_warmed_strides_match_the_runtime_layout():
    """A warmup key only matches the production launch when the stride lands
    in the same Triton specialization class as the runtime stride."""
    config = _config()
    # The merged down+inject projection, as the HC data flow builds it.
    merged = torch.zeros(2, config.merged_width, dtype=torch.bfloat16)
    lowrank = merged[:, : config.hc_lowrank]
    injection = merged[:, config.hc_lowrank : config.hc_lowrank + config.hc_count]
    # The contiguous down projection of the final mixer.
    down = torch.zeros(2, config.hc_lowrank, dtype=torch.bfloat16)
    # The contiguous injection of the fused TextGatedResidual path.
    fused_injection = torch.zeros(2, _HC_COUNT, dtype=torch.bfloat16)

    assert {triton_scalar_specialization_rep(case["stride_x_row"]) for case in _cases(warmup._HC_SILU_KERNEL)} == {
        triton_scalar_specialization_rep(lowrank.stride(0)),
        triton_scalar_specialization_rep(down.stride(0)),
    }

    for kernel, runtime_stride in (
        (warmup._HC_COMBINE_KERNEL, injection.stride(0)),
        (warmup._HC_COMBINE_FINAL_KERNEL, fused_injection.stride(0)),
        (warmup._HC_COMBINE_FINAL_ROWPAIR_KERNEL, fused_injection.stride(0)),
        (warmup._HC_COMBINE_FINAL_NORM_SEGMENTED_KERNEL, fused_injection.stride(0)),
    ):
        runtime_class = triton_scalar_specialization_rep(runtime_stride)
        for case in _cases(kernel):
            if "HAS_INJECTION" in case and not case["HAS_INJECTION"]:
                # Without an injection the runtime passes a zero stride.
                assert case["stride_injection_row"] == 0
                continue
            assert triton_scalar_specialization_rep(case["stride_injection_row"]) == runtime_class


def test_the_merged_activation_reads_the_physical_strides():
    """The merged down+inject activation reads the projection with its
    physical row stride and its unit column stride."""
    config = _config()
    (case,) = warmup._hc_down_silu_inject_cases(config)
    assert case["row_stride"] == config.merged_width
    assert case["column_stride"] == 1


@requires_triton
def test_registration_requires_an_active_window():
    registry = make_registry(None)

    with registry.activate():
        registered = warmup.register_qwen4exp_warmup(_config())
    # 37 cases, 36 compiled variants: the two SiLU strides (the merged
    # projection and the contiguous low-rank projection) are both divisible by
    # 16, so they share one Triton specialization class.
    assert registered == 36
    assert len(registry) == 10

    # Outside a window: the variants are counted but nothing is registered.
    assert warmup.register_qwen4exp_warmup(_config()) == 36
    assert len(registry) == 10


def _qwen4exp_worker():
    config = make_mock_vllm_config()
    config.model_config.architecture = "Qwen4ExpForCausalLM"
    config.model_config.dtype = torch.bfloat16
    config.model_config.hf_text_config = SimpleNamespace(
        index_head_dim=128,
        hc_count=_HC_COUNT,
        hc_lowrank=_HC_LOWRANK,
        hidden_size=_HIDDEN_SIZE,
        rms_norm_eps=_RMS_NORM_EPS,
    )
    registry = make_registry(config)
    worker = SimpleNamespace(
        vllm_config=config,
        model_runner=SimpleNamespace(
            vllm_config=config,
            jit_warmup_registry=registry,
            drafter=None,
            input_batch=None,
        ),
    )
    return worker, registry


@requires_triton
def test_kernel_warmup_registers_qwen4exp_variants():
    kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")

    worker, registry = _qwen4exp_worker()
    registry.warmup = MagicMock()
    with patch.object(kw, "HAS_TRITON", True):
        kw.kernel_warmup(worker)
    registry.warmup.assert_called_once()
    assert len(registry) == 10


@requires_triton
def test_kernel_warmup_skips_other_models():
    kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")

    worker, registry = _qwen4exp_worker()
    worker.vllm_config.model_config.architecture = "DeepseekV41ForCausalLM"
    registry.warmup = MagicMock()
    with patch.object(kw, "HAS_TRITON", True):
        kw.kernel_warmup(worker)
    assert len(registry) == 0


def test_hook_lookup_skips_an_architecture_without_a_hook():
    from vllm_ascend import models

    assert models.get_model_warmup_hook("DeepseekV41ForCausalLM") is None


def test_hook_lookup_propagates_an_import_error(monkeypatch):
    """A hook module that cannot be imported is a defect: silently skipping it
    is what leaves the first request paying the compilation."""
    from vllm_ascend import models

    def _import_module(name):
        raise ImportError(f"cannot import {name}")

    monkeypatch.setattr(models, "import_module", _import_module)
    with pytest.raises(ImportError):
        models.get_model_warmup_hook("Qwen4ExpForCausalLM")


def test_hook_lookup_requires_the_hook_attribute(monkeypatch):
    from vllm_ascend import models

    monkeypatch.setattr(models, "import_module", ModuleType)
    with pytest.raises(AttributeError):
        models.get_model_warmup_hook("Qwen4ExpForCausalLM")
