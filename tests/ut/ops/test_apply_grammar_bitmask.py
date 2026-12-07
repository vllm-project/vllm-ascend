# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest
import torch

import vllm_ascend.ops.triton.apply_grammar_bitmask as grammar_mod


def test_apply_grammar_bitmask_kernel_avoids_shape_specialization():
    kernel = grammar_mod._apply_grammar_bitmask_kernel_impl
    do_not_specialize = tuple(getattr(kernel, "do_not_specialize", ()))
    assert do_not_specialize == ("total_tasks",)

    arg_names = tuple(getattr(kernel, "arg_names", ()))
    assert "NUM_PROGRAMS" not in arg_names
    assert "total_tasks" in arg_names

    constexprs = getattr(kernel, "constexprs", ())
    constexpr_names = tuple(arg_names[i] if isinstance(i, int) else i for i in constexprs)
    assert "NUM_PROGRAMS" not in constexpr_names
    assert "total_tasks" not in constexpr_names
    assert {"NUM_VOCAB_BLOCKS", "MASK_STRIDE", "BLOCK_SIZE"}.issubset(set(constexpr_names))


@pytest.mark.parametrize("vectorcore_num", [40, 48, 56, 64, 72])
def test_apply_grammar_bitmask_launch_invariance_across_num_masks(vectorcore_num, monkeypatch):
    launches: list[tuple[tuple[int, ...], tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        arg_names = grammar_mod._apply_grammar_bitmask_kernel_impl.arg_names

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launches.append((grid, args, kwargs))
                return None

            return _launch

    monkeypatch.setattr(grammar_mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(grammar_mod, "get_vectorcore_num", lambda: vectorcore_num)
    monkeypatch.setattr(grammar_mod._APPLY_GRAMMAR_BITMASK_KERNEL, "kernel", _FakeKernel())

    vocab_size = 151936
    padded_vocab = 152000  # distinct from vocab_size to verify logits_stride forwarding
    block_size = 8192
    num_vocab_blocks = (vocab_size + block_size - 1) // block_size
    bitmask_words = (vocab_size + 31) // 32
    full_logits = torch.zeros((64, padded_vocab), dtype=torch.bfloat16)
    logits = full_logits[:, :vocab_size]
    cu_num_logits = torch.arange(0, 65, dtype=torch.int32)

    for num_masks in (1, 2, 3, 16, 17, 64):
        logits_indices = torch.arange(num_masks, dtype=torch.int32)
        bitmask = torch.full((num_masks, bitmask_words), -1, dtype=torch.int32)
        grammar_mod.apply_grammar_bitmask_npu(
            logits,
            logits.stride(0),
            logits_indices,
            cu_num_logits,
            bitmask,
            bitmask.stride(0),
            vocab_size,
            MASK_STRIDE=4,
        )

    assert len(launches) == 6
    expected_constexpr_kwargs = {
        "NUM_VOCAB_BLOCKS": num_vocab_blocks,
        "MASK_STRIDE": 4,
        "BLOCK_SIZE": block_size,
        "multibuffer": False,
    }
    for num_masks, (grid, args, kwargs) in zip((1, 2, 3, 16, 17, 64), launches):
        total_tasks = num_masks * num_vocab_blocks
        assert args == ()
        assert grid == (min(vectorcore_num, total_tasks),)
        assert kwargs["logits_stride"] == padded_vocab
        assert kwargs["bitmask_stride"] == bitmask_words
        assert kwargs["vocab_size"] == vocab_size
        assert kwargs["total_tasks"] == total_tasks
        assert "NUM_PROGRAMS" not in kwargs
        for k, v in expected_constexpr_kwargs.items():
            assert kwargs[k] == v


def test_apply_grammar_bitmask_empty_guards_skip_launch(monkeypatch):
    called = False

    def _fail_init():
        nonlocal called
        called = True
        raise AssertionError("Should not initialize or launch for empty input")

    monkeypatch.setattr(grammar_mod, "init_device_properties_triton", _fail_init)

    logits = torch.zeros((1, 64), dtype=torch.bfloat16)
    indices = torch.zeros((0,), dtype=torch.int32)
    cu_num_logits = torch.tensor([0, 1], dtype=torch.int32)
    empty_bitmask = torch.empty((0, 2), dtype=torch.int32)
    assert (
        grammar_mod.apply_grammar_bitmask_npu(
            logits,
            logits.stride(0),
            indices,
            cu_num_logits,
            empty_bitmask,
            empty_bitmask.stride(0),
            64,
            MASK_STRIDE=1,
        )
        is None
    )
    assert not called

    non_empty_bitmask = torch.empty((1, 0), dtype=torch.int32)
    assert (
        grammar_mod.apply_grammar_bitmask_npu(
            logits[:, :0],
            0,
            torch.zeros((1,), dtype=torch.int32),
            cu_num_logits,
            non_empty_bitmask,
            0,
            0,
            MASK_STRIDE=1,
        )
        is None
    )
    assert not called


@pytest.mark.parametrize("vectorcore_num", [1, 8, 24, 40, 48, 56, 64, 72])
def test_task_partition_covers_every_task_once(vectorcore_num):
    """Pure-Python specification check of the dynamic-grid task partition (does not execute Triton)."""
    test_totals = sorted(
        {
            1,
            2,
            16,
            17,
            max(1, vectorcore_num - 1),
            vectorcore_num,
            vectorcore_num + 1,
            2 * vectorcore_num + 3,
        }
    )
    for total_tasks in test_totals:
        num_programs = min(vectorcore_num, total_tasks)
        assigned: list[int] = []
        counts: list[int] = []
        for pid in range(num_programs):
            tasks_per_program = total_tasks // num_programs
            remainder = total_tasks % num_programs
            task_start = pid * tasks_per_program + min(pid, remainder)
            task_end = task_start + tasks_per_program + (1 if pid < remainder else 0)
            counts.append(task_end - task_start)
            assigned.extend(range(task_start, task_end))
        assert assigned == list(range(total_tasks))
        assert max(counts) - min(counts) <= 1
        assert min(counts) >= 1
