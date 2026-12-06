# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_ascend.worker.v2.spec_decode.standalone_ar import speculator as module


@pytest.mark.parametrize("step", [0, 1, 2])
@pytest.mark.parametrize("target_bounds", [[7, 31], [63, 64]])
def test_correction_token_is_counted_once_in_standalone_attention(step, target_bounds):
    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    speculator.expanded_positions = torch.arange(8)
    speculator.input_buffers = SimpleNamespace(positions=torch.arange(2))
    speculator.draft_is_prefilling = torch.tensor([True, False])
    speculator.vllm_config = SimpleNamespace(parallel_config=object(), model_config=SimpleNamespace(max_model_len=64))
    target = torch.tensor(target_bounds, dtype=torch.int32)
    # #60989's main propose includes the correction before builder dispatch.
    incoming = target + 1
    original = incoming.clone()
    qsl = np.array([0, 3, 8], dtype=np.int32)
    desc, slots, metadata = object(), torch.arange(8), {"draft": object()}

    with (
        patch.object(module, "build_attn_metadata_wrapper", return_value=nullcontext()),
        patch.object(module, "build_attn_metadata_factory", return_value=nullcontext()) as factory,
        patch.object(module.StandaloneARSpeculator, "_build_attn_metadata", return_value=metadata) as parent,
    ):
        actual = speculator._build_attn_metadata(2, desc, qsl, incoming, step, slot_mappings=slots)

    expected = incoming
    assert actual is metadata
    torch.testing.assert_close(parent.call_args.args[3], expected)
    torch.testing.assert_close(incoming, original)
    torch.testing.assert_close(target, torch.tensor(target_bounds, dtype=torch.int32))
    assert parent.call_args.args[0] == 2
    assert parent.call_args.args[1] is desc
    assert parent.call_args.args[2] is qsl
    assert parent.call_args.args[4] == step
    assert parent.call_args.args[7] is slots
    expected_positions = speculator.expanded_positions if step == 0 else speculator.input_buffers.positions
    assert factory.call_args.args[0] is expected_positions
    assert factory.call_args.args[1] == 8


def test_init_cudagraph_manager_attaches_speculator_and_respects_enforce_eager():
    from vllm.config.compilation import CUDAGraphMode

    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    speculator.speculative_config = SimpleNamespace(enforce_eager=True)
    speculator.update_stream = object()
    prefill_mgr = SimpleNamespace(speculator=None, update_stream=None)
    decode_mgr = SimpleNamespace(speculator=None, update_stream=None)
    speculator.prefill_cudagraph_manager = prefill_mgr
    speculator.decode_cudagraph_manager = decode_mgr

    with patch.object(module.StandaloneARSpeculator, "init_cudagraph_manager") as parent_init:
        speculator.init_cudagraph_manager(CUDAGraphMode.FULL_AND_PIECEWISE)

    parent_init.assert_called_once_with(CUDAGraphMode.NONE)
    assert prefill_mgr.speculator is speculator
    assert decode_mgr.speculator is speculator
    assert prefill_mgr.update_stream is speculator.update_stream
    assert decode_mgr.update_stream is speculator.update_stream


def test_capture_passes_expanded_slot_mappings_and_multi_step_decode():
    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    speculator.last_token_indices = torch.ones(2, dtype=torch.int64)
    speculator.idx_mapping = torch.ones(2, dtype=torch.int64)
    speculator.current_draft_step = torch.tensor(1, dtype=torch.int64)
    speculator.max_num_reqs = 2
    speculator.num_speculative_steps = 3
    speculator.model = object()
    speculator.model_state = object()
    speculator.input_buffers = object()
    speculator.block_tables = object()
    speculator.attn_groups = object()
    speculator.kv_cache_config = object()
    expanded_slots = torch.arange(4)

    from typing import Any

    prefill_calls: list[Any] = []
    decode_calls: list[Any] = []
    speculator.prefill_cudagraph_manager = SimpleNamespace(
        use_breakable_cg=True,
        init_breakable_cg_runner=lambda model: prefill_calls.append(("init_breakable", model)),
        capture=lambda *args, **kwargs: prefill_calls.append(("capture", args, kwargs)),
    )
    speculator.decode_cudagraph_manager = SimpleNamespace(
        capture=lambda *args, **kwargs: decode_calls.append(("capture", args, kwargs)),
    )
    speculator._prefill_capture_inputs = lambda: (speculator.input_buffers, speculator.attn_groups)
    speculator._prefill_capture_slot_mappings = lambda: expanded_slots
    speculator.on_prefill_begin = lambda n: None
    speculator.on_prefill_end = lambda n: None
    speculator.on_multi_step_decode_begin = lambda n: None
    speculator.on_multi_step_decode_end = lambda n: None

    with patch.object(module, "build_attn_metadata_wrapper", return_value=nullcontext()):
        speculator.capture(specialize_spec_tokens=True)

    assert torch.all(speculator.last_token_indices == 0)
    assert torch.all(speculator.idx_mapping == 0)
    assert speculator.current_draft_step.item() == 0
    assert prefill_calls[0] == ("init_breakable", speculator.model)
    assert prefill_calls[1][2]["slot_mappings_buffer"] is expanded_slots
    assert prefill_calls[1][2]["specialize_spec_tokens"] is True
    assert decode_calls[0][1][0] == speculator._multi_step_decode
    assert decode_calls[0][2]["specialize_spec_tokens"] is True


def test_build_draft_attn_metadatas_and_fia_params_include_correction_offset():
    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    prefill_md = {"draft.attn.0": SimpleNamespace(block_tables=torch.zeros((2, 4), dtype=torch.int32))}
    speculator._prefill_attn_metadata = prefill_md
    assert speculator.build_draft_attn_metadatas(2, 4, is_draft_model_prefill=True) == [prefill_md]

    speculator.use_dcp = False
    speculator.attn_architecture = "GQA"
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=64))
    speculator.draft_attn_layer_names = {"draft.attn.0"}
    speculator.input_batch = SimpleNamespace(num_reqs=1, seq_lens_np=np.array([10], dtype=np.int32))
    params = speculator.build_fia_params(2, prefill_md, is_draft_model_prefill=False)
    # Step 1 -> 10 + 1 + 1 = 12; Step 2 -> 10 + 1 + 2 = 13.
    assert [p["actual_seq_kvlen"] for p in params] == [[12, 0], [13, 0]]


def test_multi_step_decode_runs_fullgraph_when_full_mode():
    from vllm.config.compilation import CUDAGraphMode

    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    called = []
    speculator.decode_cudagraph_manager = SimpleNamespace(run_fullgraph=lambda desc: called.append(desc))
    batch_desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL)
    speculator._multi_step_decode(1, False, batch_desc, None)
    assert called == [batch_desc]


def test_init_decode_draft_attn_metadatas_returns_empty_list_on_none():
    speculator = object.__new__(module.AscendStandaloneARSpeculator)
    assert speculator._init_decode_draft_attn_metadatas(None, 2) == []

    speculator.attn_architecture = "GQA"
    speculator.input_batch = SimpleNamespace(seq_lens_cpu_upper_bound=torch.tensor([4]), num_reqs=1)
    speculator._build_uniform_attn_metadata = lambda **kwargs: None
    assert speculator._init_decode_draft_attn_metadatas({"draft.attn.0": object()}, 2) == []
