# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.apply_grammar_bitmask import (
    _apply_grammar_bitmask_kernel_impl,
    apply_grammar_bitmask_npu,
)

ROWS = 64
NUM_REQS = 16
LOGITS_PER_REQ = 4
VOCAB_SIZE = 151936
BLOCK_SIZE = 8192
BITMASK_WORDS = (VOCAB_SIZE + 31) // 32
# Must exceed the largest position packed into the mapping.
MASK_STRIDE = 8


def _build_reference(
    logits: torch.Tensor,
    logit_rows: torch.Tensor,
    active: torch.Tensor,
    bitmask: torch.Tensor,
) -> torch.Tensor:
    num_masks = bitmask.shape[0]
    vocab_size = logits.shape[-1]
    bit_values = torch.ones(32, dtype=torch.int64) << torch.arange(32, dtype=torch.int64)
    blocked = (bitmask.to(torch.int64)[:, :, None] & bit_values[None, None, :]) == 0
    blocked = blocked.reshape(num_masks, -1)[:, :vocab_size]
    # Inactive mapping entries must not touch the logits.
    blocked &= active[:, None]

    expected = logits.clone()
    indices = logit_rows.to(torch.int64)
    mapped = expected.index_select(0, indices)
    mapped.masked_fill_(blocked, -float("inf"))
    expected.index_copy_(0, indices, mapped)
    return expected


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_apply_grammar_bitmask_business_shape():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)

    logits = torch.randn(
        (ROWS, VOCAB_SIZE),
        dtype=torch.float32,
        generator=generator,
    ).to(torch.bfloat16)

    # cu_num_logits: cumulative logit rows per request (NUM_REQS + 1 entries).
    cu_num_logits = torch.arange(
        0,
        (NUM_REQS + 1) * LOGITS_PER_REQ,
        LOGITS_PER_REQ,
        dtype=torch.int32,
    )

    # Mapping packs (req_idx, position) as req_idx * MASK_STRIDE + position.
    # Mask rows 0..59 use positions 0..3 of requests 0..14 (all active); the
    # last 4 rows point at out-of-range positions of request 15, which must be
    # skipped (position_is_active=False).
    req_idx = torch.arange(ROWS) // LOGITS_PER_REQ
    position = torch.arange(ROWS) % LOGITS_PER_REQ
    position[60:] += LOGITS_PER_REQ  # positions 4..7 -> inactive
    mapping = req_idx * MASK_STRIDE + position
    logit_rows = req_idx * LOGITS_PER_REQ + torch.clamp(position, max=LOGITS_PER_REQ - 1)
    active = position < LOGITS_PER_REQ
    mapping = mapping.to(torch.int32)

    bitmask = torch.randint(
        -(2**31),
        2**31 - 1,
        (ROWS, BITMASK_WORDS),
        dtype=torch.int32,
        generator=generator,
    )

    # Explicitly cover fully allowed, fully blocked and alternating packed
    # words while keeping the real business shape.
    bitmask[:, 0] = -1
    bitmask[:, 1] = 0
    bitmask[:, 2] = 0x55555555
    bitmask[:, 3] = -1431655766  # int32 representation of 0xAAAAAAAA

    expected = _build_reference(
        logits,
        logit_rows,
        active,
        bitmask,
    )

    device = torch.device("npu:0")
    actual = logits.to(device)
    mapping_npu = mapping.to(device)
    cu_num_logits_npu = cu_num_logits.to(device)
    bitmask_npu = bitmask.to(device)

    apply_grammar_bitmask_npu(
        actual,
        actual.stride(0),
        mapping_npu,
        cu_num_logits_npu,
        bitmask_npu,
        bitmask_npu.stride(0),
        VOCAB_SIZE,
        MASK_STRIDE=MASK_STRIDE,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    torch.npu.synchronize()

    assert torch.equal(actual.cpu(), expected)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("num_masks", [1, 2, 3, 16, 17, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("vocab_size", "padded_vocab", "mask_stride"),
    [
        (151643, 151680, 1),  # non-multiple of BLOCK_SIZE & 32, padded LM-head pitch
        (151643, 151680, 8),
        (8192, 8192, 1),  # exact BLOCK_SIZE multiple; total_tasks == 1 when num_masks == 1
    ],
)
def test_apply_grammar_bitmask_shapes_and_padded_stride(num_masks, dtype, vocab_size, padded_vocab, mask_stride):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(42 + num_masks + vocab_size)

    bitmask_words = (vocab_size + 31) // 32
    num_reqs = num_masks + 2
    logits_per_req = 1 if mask_stride == 1 else 4
    total_rows = num_reqs * logits_per_req

    full_logits = torch.randn((total_rows, padded_vocab), dtype=torch.float32, generator=generator).to(dtype)
    logits_view = full_logits[:, :vocab_size]
    sentinel_pad = full_logits[:, vocab_size:].clone()

    cu_num_logits = torch.arange(0, (num_reqs + 1) * logits_per_req, logits_per_req, dtype=torch.int32)
    req_idx = torch.flip(torch.arange(num_masks, dtype=torch.int32), dims=[0])
    position = torch.zeros(num_masks, dtype=torch.int32)
    if mask_stride > 1 and num_masks >= 2:
        position[-1] = logits_per_req  # inactive position
    mapping = req_idx * mask_stride + position
    logit_rows = req_idx * logits_per_req + torch.clamp(position, max=logits_per_req - 1)
    active = position < logits_per_req

    bitmask = torch.randint(-(2**31), 2**31 - 1, (num_masks, bitmask_words), dtype=torch.int32, generator=generator)
    expected = _build_reference(logits_view, logit_rows, active, bitmask)

    device = torch.device("npu:0")
    full_npu = full_logits.to(device)
    logits_npu = full_npu[:, :vocab_size]
    apply_grammar_bitmask_npu(
        logits_npu,
        logits_npu.stride(0),
        mapping.to(device),
        cu_num_logits.to(device),
        bitmask.to(device),
        bitmask.stride(0),
        vocab_size,
        MASK_STRIDE=mask_stride,
    )
    torch.npu.synchronize()

    assert torch.equal(logits_npu.cpu(), expected)
    assert torch.equal(full_npu[:, vocab_size:].cpu(), sentinel_pad)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_apply_grammar_bitmask_no_recompile_across_num_masks(monkeypatch):
    import triton
    import triton.compiler

    device = torch.device("npu:0")
    # Use vocab_size == BLOCK_SIZE so num_vocab_blocks == 1 and the sweep
    # crosses total_tasks == 1 -> 2 (the integer specialization boundary in
    # Triton-Ascend when do_not_specialize is absent). Use a fresh MASK_STRIDE
    # not warmed by earlier tests in this module.
    vocab_size = BLOCK_SIZE
    mask_stride = 16
    bitmask_words = (vocab_size + 31) // 32
    logits = torch.randn((64, vocab_size), dtype=torch.bfloat16, device=device)
    cu_num_logits = torch.arange(0, 65, dtype=torch.int32, device=device)

    compile_calls = 0
    orig_compile = triton.compiler.compile

    def _counting_compile(*args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(*args, **kwargs)

    # Warm the single specialization with num_masks=1 (total_tasks=1).
    mapping_1 = torch.zeros((1,), dtype=torch.int32, device=device)
    bitmask_1 = torch.full((1, bitmask_words), -1, dtype=torch.int32, device=device)
    apply_grammar_bitmask_npu(
        logits,
        logits.stride(0),
        mapping_1,
        cu_num_logits,
        bitmask_1,
        bitmask_1.stride(0),
        vocab_size,
        MASK_STRIDE=mask_stride,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    torch.npu.synchronize()

    # Patch the warmed JITFunction's cached compile callable (Triton binds
    # ``self.compile`` during the first call's binder init) to avoid
    # leaking the spy into unrelated kernels; fall back to module aliases
    # only if the instance attribute is absent.
    orig_kernel_compile = getattr(_apply_grammar_bitmask_kernel_impl, "compile", None)
    if callable(orig_kernel_compile):
        if orig_kernel_compile is orig_compile:
            monkeypatch.setattr(_apply_grammar_bitmask_kernel_impl, "compile", _counting_compile)
        else:

            def _counting_kernel_compile(*args, **kwargs):
                nonlocal compile_calls
                compile_calls += 1
                return orig_kernel_compile(*args, **kwargs)

            monkeypatch.setattr(_apply_grammar_bitmask_kernel_impl, "compile", _counting_kernel_compile)
    else:
        monkeypatch.setattr(triton.compiler, "compile", _counting_compile)
        if getattr(triton, "compile", None) is orig_compile:
            monkeypatch.setattr(triton, "compile", _counting_compile)

    for num_masks in (2, 3, 4, 16, 17, 64, 1):
        mapping = torch.arange(num_masks, dtype=torch.int32, device=device) * mask_stride
        bitmask = torch.full((num_masks, bitmask_words), -1, dtype=torch.int32, device=device)
        apply_grammar_bitmask_npu(
            logits,
            logits.stride(0),
            mapping,
            cu_num_logits,
            bitmask,
            bitmask.stride(0),
            vocab_size,
            MASK_STRIDE=mask_stride,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    torch.npu.synchronize()

    assert compile_calls == 0

    # Positive control: changing MASK_STRIDE to a fresh constexpr must trigger
    # exactly 1 compile entry call (guards against false-green patching).
    apply_grammar_bitmask_npu(
        logits,
        logits.stride(0),
        mapping_1,
        cu_num_logits,
        bitmask_1,
        bitmask_1.stride(0),
        vocab_size,
        MASK_STRIDE=mask_stride + 1,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    torch.npu.synchronize()
    assert compile_calls == 1
