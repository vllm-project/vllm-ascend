# SPDX-License-Identifier: Apache-2.0
"""Check DFlash registration against the arguments used by the v2 drafter."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from tests.ut.model_executor.warmup.helpers import make_mock_worker
from vllm_ascend.model_executor.warmup.kernel_warmup import _register_dflash_prepare_inputs_warmup
from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import (
    _CONTEXT_TILE_WIDTHS,
    _PREPARE_DFLASH_INPUTS_KERNEL,
)


@pytest.mark.parametrize("speculator", [None, SimpleNamespace(attn_groups=[[object()]])], ids=["missing", "unrelated"])
def test_unrelated_drafters_register_nothing(speculator):
    worker = make_mock_worker()
    runner = worker.model_runner
    # The presence of draft attention groups does not imply a DFlash call.
    runner.speculator = speculator
    assert _register_dflash_prepare_inputs_warmup(worker) == 0
    assert len(runner.jit_warmup_registry) == 0


def _make_drafter(anchor):
    drafter = MagicMock(spec=DSparkSpeculator if anchor else DFlashSpeculator)
    drafter.sample_from_anchor = anchor
    # Crossing the divisibility boundary (16 vs 17) detects a hardcoded +1.
    drafter.num_speculative_steps = 16
    drafter.num_query_per_req = 16 if anchor else 17
    drafter.parallel_drafting_token_id = 0
    drafter.max_num_reqs = 64
    drafter.max_num_tokens = 8192
    drafter.max_model_len = 131072
    drafter.dcp_size = 16
    drafter.block_tables = SimpleNamespace(cp_rank=5, cp_interleave=384, block_sizes=[32, 384, 128, 128])
    # Group 0 is target-only. Groups 2 and 3 share the same draft layout.
    drafter.draft_kv_cache_group_ids = [1, 2, 3]
    contiguous = SimpleNamespace(kernel_block_stride=None)
    padded = SimpleNamespace(kernel_block_stride=3, kernel_block_size=128)
    drafter.attn_groups = [[], [contiguous], [padded], [padded]]
    return drafter


@pytest.mark.parametrize("anchor", [False, True])
def test_registered_layouts_cover_live_draft_groups(anchor):
    worker = make_mock_worker()
    runner = worker.model_runner
    registry = runner.jit_warmup_registry
    runner.speculator = _make_drafter(anchor)
    kernel = _PREPARE_DFLASH_INPUTS_KERNEL
    assert _register_dflash_prepare_inputs_warmup(worker) == 2
    assert _register_dflash_prepare_inputs_warmup(worker) == 0

    assert len(registry) == 2
    layouts = [kwargs for _, kwargs in registry._registrations[kernel]]
    # Check the raw stride too. 128 and 384 share a Triton scalar class.
    expected = {(384, 384), (128, 384)}
    assert {(layout["block_size"], layout["block_stride"]) for layout in layouts} == expected
    keys = {key for layout in layouts for key in kernel.get_warmup_keys(**layout)}
    assert len(keys) == len(_CONTEXT_TILE_WIDTHS)
    for block_size, block_stride in expected:
        for width in _CONTEXT_TILE_WIDTHS:
            live = kernel.dispatch(
                block_size=block_size,
                block_stride=block_stride,
                cp_rank=5,
                cp_size=16,
                cp_interleave=384,
                parallel_drafting_token_id=0,
                num_query_per_req=16 if anchor else 17,
                num_speculative_steps=16,
                max_num_reqs=64,
                max_num_tokens=8192,
                max_model_len=131072,
                sample_from_anchor=anchor,
                block_size_kernel=width,
            )
            assert live in keys

    # The hook must close the registration window even after duplicate groups.
    kernel.register_warmup(**dict(layouts[0], cp_rank=1))
    assert len(registry) == 2


def test_compile_inputs_bind_live_pointer_types():
    worker = make_mock_worker()
    runner = worker.model_runner
    runner.speculator = _make_drafter(True)
    _register_dflash_prepare_inputs_warmup(worker)
    kernel = _PREPARE_DFLASH_INPUTS_KERNEL
    _, layout = runner.jit_warmup_registry._registrations[kernel][0]
    key = kernel.get_warmup_keys(**layout)[0]
    with patch.object(kernel, "launch") as launch:
        kernel(**kernel.warmup_inputs(key))
    _, args = launch.call_args.args[0]
    assert args["idx_mapping_ptr"].dtype == torch.int64
    assert args["out_sample_idx_mapping_ptr"].dtype == torch.int64
    assert args["out_query_slot_mapping_ptr"].dtype == torch.int32
    assert args["out_context_slot_mapping_ptr"].dtype == torch.int32
    assert args["SAMPLE_FROM_ANCHOR"] is True
    assert (args["CP_SIZE"], args["CP_INTERLEAVE"]) == (16, 384)
