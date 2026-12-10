# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ``ApplyGrammarBitmaskKernel`` startup JIT warmup."""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import (
    make_mock_vllm_config,
    make_registry,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton import apply_grammar_bitmask as grammar_mod
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")


def test_wrapper_uses_ascend_base_class():
    wrapper = grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL
    assert isinstance(wrapper, AscendTritonJitKernel)
    assert wrapper.kernel is grammar_mod._apply_grammar_bitmask_kernel_impl
    assert wrapper.bind_launch_inputs is False


def test_compile_key_deduplicates_by_scalar_specialization():
    wrapper = grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL
    # Two div-16 logits_strides collapse to the same CompileKey.
    k_div16_a = wrapper.get_warmup_keys(
        logits_dtype=torch.bfloat16,
        logits_stride=151680,
        bitmask_stride=4739,
        vocab_size=151643,
        mask_stride=4,
    )
    k_div16_b = wrapper.get_warmup_keys(
        logits_dtype=torch.bfloat16,
        logits_stride=152064,
        bitmask_stride=4739,
        vocab_size=151643,
        mask_stride=4,
    )
    assert len(k_div16_a) == 1
    assert k_div16_a == k_div16_b
    assert k_div16_a[0].logits_stride_rep == 16
    assert k_div16_a[0].vocab_size_rep == 2
    assert k_div16_a[0].num_vocab_blocks == 19

    # Generic (non-div-16) stride produces a distinct key.
    k_generic = wrapper.get_warmup_keys(
        logits_dtype=torch.bfloat16,
        logits_stride=151643,
        bitmask_stride=4739,
        vocab_size=151643,
        mask_stride=4,
    )
    assert k_generic[0].logits_stride_rep == 2
    assert k_generic != k_div16_a

    # Distinct head_dtype or mask_stride yields distinct keys.
    k_fp32 = wrapper.get_warmup_keys(
        logits_dtype=torch.float32,
        logits_stride=151680,
        bitmask_stride=4739,
        vocab_size=151643,
        mask_stride=4,
    )
    k_ms1 = wrapper.get_warmup_keys(
        logits_dtype=torch.bfloat16,
        logits_stride=151680,
        bitmask_stride=4739,
        vocab_size=151643,
        mask_stride=1,
    )
    assert k_fp32 != k_div16_a
    assert k_ms1 != k_div16_a

    # Invalid / non-positive dims yield no keys.
    for bad_kwargs in (
        {"vocab_size": 0},
        {"vocab_size": -1},
        {"logits_stride": 0},
        {"bitmask_stride": 0},
        {"mask_stride": 0},
        {"block_size": 0},
    ):
        params = dict(
            logits_dtype=torch.bfloat16,
            logits_stride=151680,
            bitmask_stride=4739,
            vocab_size=151643,
            mask_stride=1,
            block_size=8192,
        )
        params.update(bad_kwargs)
        assert wrapper.get_warmup_keys(**params) == []


def test_warmup_inputs_bind_exact_kernel_kwargs(monkeypatch):
    wrapper = grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL
    captured: list[dict] = []

    class _FakeKernel:
        arg_names = grammar_mod._apply_grammar_bitmask_kernel_impl.arg_names

        def warmup(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr(wrapper, "kernel", _FakeKernel())
    [key] = wrapper.get_warmup_keys(
        logits_dtype=torch.float32,
        logits_stride=151680,
        bitmask_stride=4739,
        vocab_size=151643,
        mask_stride=5,
        block_size=8192,
    )
    wrapper.compile(key)

    assert len(captured) == 1
    kw_args = captured[0]
    assert kw_args["grid"] == (1,)
    assert kw_args["logits_stride"] == 16
    assert kw_args["bitmask_stride"] == 2
    assert kw_args["vocab_size"] == 2
    assert kw_args["total_tasks"] == 1
    assert kw_args["NUM_VOCAB_BLOCKS"] == 19
    assert kw_args["MASK_STRIDE"] == 5
    assert kw_args["BLOCK_SIZE"] == 8192
    assert kw_args["multibuffer"] is False
    assert "NUM_PROGRAMS" not in kw_args


def test_registration_only_collects_inside_active_window():
    config = make_mock_vllm_config()
    registry = make_registry(config)

    # Outside a window: no-op.
    grammar_mod.register_apply_grammar_bitmask_warmup(
        logits_dtype=torch.bfloat16,
        logits_stride=151936,
        bitmask_stride=4748,
        vocab_size=151936,
        mask_stride=1,
    )
    assert len(registry) == 0

    with registry.activate():
        grammar_mod.register_apply_grammar_bitmask_warmup(
            logits_dtype=torch.bfloat16,
            logits_stride=151936,
            bitmask_stride=4748,
            vocab_size=151936,
            mask_stride=1,
        )
    assert len(registry) == 1
    assert grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL in registry._registrations


def test_resolve_grammar_bitmask_logits_stride_paths():
    causal = SimpleNamespace(lm_head=SimpleNamespace(num_embeddings_padded=151680))
    assert kw._resolve_grammar_bitmask_logits_stride(causal, 151643) == 151680

    vlm = SimpleNamespace(language_model=SimpleNamespace(lm_head=SimpleNamespace(num_embeddings_padded=152064)))
    assert kw._resolve_grammar_bitmask_logits_stride(vlm, 151936) == 152064

    lp_only = SimpleNamespace(logits_processor=SimpleNamespace(vocab_size=151680))
    assert kw._resolve_grammar_bitmask_logits_stride(lp_only, 151643) == 151680

    undersized = SimpleNamespace(lm_head=SimpleNamespace(num_embeddings_padded=100))
    assert kw._resolve_grammar_bitmask_logits_stride(undersized, 151643) == 151643

    plain = SimpleNamespace()
    assert kw._resolve_grammar_bitmask_logits_stride(plain, 151643) == 151643


def _make_grammar_worker(
    *,
    enable_jit_warmup: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    head_dtype: torch.dtype | None = None,
    vocab_size: int = 151643,
    padded_vocab: int | None = 151680,
    mask_stride: int = 4,
    has_so_worker: bool = True,
    vlm_nested: bool = False,
):
    config = make_mock_vllm_config(enable_jit_warmup=enable_jit_warmup, dtype=dtype)
    config.model_config.get_vocab_size = lambda: vocab_size
    if head_dtype is not None:
        config.model_config.head_dtype = head_dtype
    registry = make_registry(config)

    bitmask_words = (vocab_size + 31) // 32
    so_worker = (
        SimpleNamespace(
            mask_stride=mask_stride,
            grammar_bitmask=torch.zeros((8, bitmask_words), dtype=torch.int32),
        )
        if has_so_worker
        else None
    )
    if padded_vocab is not None:
        holder = SimpleNamespace(lm_head=SimpleNamespace(num_embeddings_padded=padded_vocab))
        model = SimpleNamespace(language_model=holder) if vlm_nested else holder
    else:
        model = SimpleNamespace()

    worker = SimpleNamespace(
        vllm_config=config,
        model_runner=SimpleNamespace(
            vllm_config=config,
            jit_warmup_registry=registry,
            structured_outputs_worker=so_worker,
            vocab_size=vocab_size,
            model=model,
            drafter=None,
            input_batch=None,
        ),
    )
    return worker, registry


@pytest.mark.parametrize(
    ("head_dtype", "expected_dtype", "padded_vocab", "expected_stride_rep", "vlm_nested"),
    [
        (None, torch.bfloat16, 151680, 16, False),
        (torch.float32, torch.float32, 151680, 16, False),
        (None, torch.bfloat16, 151680, 16, True),
        (None, torch.bfloat16, None, 2, False),
    ],
)
@patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A5)
def test_register_grammar_bitmask_warmup_derives_exact_key(
    _mock_dev,
    head_dtype,
    expected_dtype,
    padded_vocab,
    expected_stride_rep,
    vlm_nested,
):
    worker, registry = _make_grammar_worker(
        head_dtype=head_dtype,
        padded_vocab=padded_vocab,
        mask_stride=5,
        vlm_nested=vlm_nested,
    )
    assert kw._register_grammar_bitmask_warmup(worker) is True
    assert grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL in registry._registrations
    entries = registry._registrations[grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL]
    assert len(entries) == 1
    args, kwargs = entries[0]
    [key] = grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL.get_warmup_keys(*args, **kwargs)
    assert key.logits_dtype == expected_dtype
    assert key.logits_stride_rep == expected_stride_rep
    assert key.bitmask_stride_rep == 2
    assert key.vocab_size_rep == 2
    assert key.mask_stride == 5
    assert key.num_vocab_blocks == 19
    assert key.block_size == 8192


@patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A5)
def test_warmup_and_runtime_produce_identical_specialization_key(_mock_dev, monkeypatch):
    """End-to-end check that warmup registration matches runtime apply_grammar_bitmask_npu."""
    from vllm.model_executor.warmup.jit_warmup_triton_helper import triton_scalar_specialization_rep

    worker, registry = _make_grammar_worker(
        head_dtype=torch.float32,
        vocab_size=151643,
        padded_vocab=151680,
        mask_stride=4,
    )
    del worker.model_runner.vocab_size  # also verify fallback to model_config.get_vocab_size()
    assert kw._register_grammar_bitmask_warmup(worker) is True

    wrapper = grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL
    warmup_calls: list[dict] = []
    runtime_calls: list[dict] = []

    class _RecordingKernel:
        arg_names = grammar_mod._apply_grammar_bitmask_kernel_impl.arg_names

        def warmup(self, **kwargs):
            warmup_calls.append(kwargs)

        def __getitem__(self, grid):
            def _launch(**kwargs):
                runtime_calls.append(kwargs)

            return _launch

    monkeypatch.setattr(wrapper, "kernel", _RecordingKernel())
    monkeypatch.setattr(grammar_mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(grammar_mod, "get_vectorcore_num", lambda: 56)

    args, kwargs = registry._registrations[wrapper][0]
    [warmup_key] = wrapper.get_warmup_keys(*args, **kwargs)
    wrapper.compile(warmup_key)

    full_logits = torch.zeros((8, 151680), dtype=torch.float32)
    logits = full_logits[:, :151643]
    bitmask = torch.full((3, 4739), -1, dtype=torch.int32)
    grammar_mod.apply_grammar_bitmask_npu(
        logits,
        logits.stride(0),
        torch.arange(3, dtype=torch.int32),
        torch.arange(9, dtype=torch.int32),
        bitmask,
        bitmask.stride(0),
        151643,
        MASK_STRIDE=4,
    )

    assert len(warmup_calls) == 1 and len(runtime_calls) == 1
    w, r = warmup_calls[0], runtime_calls[0]
    assert w["logits_ptr"].dtype == r["logits_ptr"].dtype == torch.float32
    assert w["logits_stride"] == triton_scalar_specialization_rep(r["logits_stride"])
    assert w["bitmask_stride"] == triton_scalar_specialization_rep(r["bitmask_stride"])
    assert w["vocab_size"] == triton_scalar_specialization_rep(r["vocab_size"])
    assert w["NUM_VOCAB_BLOCKS"] == r["NUM_VOCAB_BLOCKS"]
    assert w["MASK_STRIDE"] == r["MASK_STRIDE"]
    assert w["BLOCK_SIZE"] == r["BLOCK_SIZE"]
    assert w["multibuffer"] is r["multibuffer"] is False


@patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A5)
def test_register_grammar_bitmask_warmup_skips_without_worker(_mock_dev):
    worker, registry = _make_grammar_worker(has_so_worker=False)
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0


@patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A5)
def test_register_grammar_bitmask_warmup_skips_missing_registry_and_invalid_dims(_mock_dev):
    # Missing jit_warmup_registry on model_runner.
    worker, _ = _make_grammar_worker()
    del worker.model_runner.jit_warmup_registry
    assert kw._register_grammar_bitmask_warmup(worker) is False

    # Non-positive vocab_size.
    worker, registry = _make_grammar_worker(vocab_size=151643)
    worker.model_runner.vocab_size = 0
    worker.vllm_config.model_config.get_vocab_size = lambda: 0
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0

    # Non-positive mask_stride.
    worker, registry = _make_grammar_worker(mask_stride=0)
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0

    # Missing grammar_bitmask buffer.
    worker, registry = _make_grammar_worker()
    worker.model_runner.structured_outputs_worker.grammar_bitmask = None
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0

    # Zero-width or zero-stride bitmask buffer.
    worker, registry = _make_grammar_worker()
    worker.model_runner.structured_outputs_worker.grammar_bitmask = torch.empty((8, 0), dtype=torch.int32)
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0

    worker, registry = _make_grammar_worker()
    worker.model_runner.structured_outputs_worker.grammar_bitmask = torch.zeros((1, 4), dtype=torch.int32).expand(8, 4)
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0


@patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType._310P)
def test_register_grammar_bitmask_warmup_skips_on_310p(_mock_dev):
    worker, registry = _make_grammar_worker(has_so_worker=True)
    assert kw._register_grammar_bitmask_warmup(worker) is False
    assert len(registry) == 0


@pytest.mark.parametrize("enabled", [False, True])
@patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=AscendDeviceType.A5)
@patch.object(kw, "HAS_TRITON", True)
def test_kernel_warmup_respects_enable_jit_warmup_gate(_mock_dev, enabled):
    worker, registry = _make_grammar_worker(enable_jit_warmup=enabled)
    registry.warmup = MagicMock(
        side_effect=lambda: (
            grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL in registry._registrations
            or pytest.fail("grammar bitmask kernel not registered before registry.warmup()")
        )
    )
    with patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0):
        kw.kernel_warmup(worker)
    assert registry.warmup.call_count == int(enabled)
    assert (grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL in registry._registrations) is enabled
