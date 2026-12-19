# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU graph-replay test for the fused PLE pure-spec decode metadata refresh."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp import ple

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
    pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    ),
]


def _make_builder(
    device: torch.device, *, block_size: int, num_spec: int, capacity: int
) -> PleShortConvAttentionMetadataBuilder:
    builder = object.__new__(PleShortConvAttentionMetadataBuilder)
    builder.use_spec_decode = True
    builder.num_spec = num_spec
    builder.num_speculative_blocks = num_spec
    builder.use_full_cuda_graph = True
    builder.decode_cudagraph_max_bs = capacity
    builder.decode_cudagraph_max_tokens = capacity * (num_spec + 1)
    kv_cache_spec_kwargs: dict[str, object] = {
        "block_size": block_size,
        "shapes": ((32,),),
        "dtypes": (torch.float16,),
    }
    # vLLM main keeps the speculative block count on the spec; v0.35.0 passes
    # the builder's count instead.
    if "num_speculative_blocks" in MambaSpec.__dataclass_fields__:
        kv_cache_spec_kwargs["num_speculative_blocks"] = num_spec
    builder.kv_cache_spec = MambaSpec(**kv_cache_spec_kwargs)  # type: ignore[arg-type]
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, mamba_cache_mode="align")
    )
    builder.spec_state_indices_tensor = torch.empty(capacity, dtype=torch.int32, device=device)
    builder.spec_sequence_masks = torch.empty(capacity, dtype=torch.bool, device=device)
    builder.spec_query_start_loc = torch.empty(capacity + 1, dtype=torch.int32, device=device)
    builder.num_accepted_tokens = torch.empty(capacity, dtype=torch.int32, device=device)
    return builder


@torch.inference_mode()
def test_pure_spec_align_metadata_matches_original_builder_on_graph_replay() -> None:
    device = torch.device("npu")
    block_size, num_spec, num_reqs, capacity, block_cols = 64, 2, 3, 4, 8
    spec_len = num_spec + 1

    saved_build = PleShortConvAttentionMetadataBuilder.build
    ple.patch_upstream_ple_short_conv()
    patched_build = PleShortConvAttentionMetadataBuilder.build
    original_build = getattr(patched_build, "__wrapped__", saved_build)

    builder = _make_builder(device, block_size=block_size, num_spec=num_spec, capacity=capacity)
    reference_builder = _make_builder(device, block_size=block_size, num_spec=num_spec, capacity=capacity)

    block_table = (
        torch.arange(num_reqs * block_cols, dtype=torch.int32, device=device).reshape(num_reqs, block_cols) + 101
    )
    seq_lens = torch.full((num_reqs,), block_size, dtype=torch.int32, device=device)
    accepted = torch.full((num_reqs,), spec_len, dtype=torch.int32, device=device)
    query_start_loc = torch.arange(num_reqs + 1, dtype=torch.int32, device=device) * spec_len
    drafts = torch.full((num_reqs,), num_spec, dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_reqs * spec_len,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        block_table_tensor=block_table,
        seq_lens=seq_lens,
        pcp_context=None,
    )

    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=drafts,
    )
    assert isinstance(metadata, PleShortConvAttentionMetadata)
    torch.npu.synchronize()
    assert "_ascend_ple_fast_state" in builder.__dict__

    output_pointers = (
        builder.spec_state_indices_tensor.data_ptr(),
        builder.spec_sequence_masks.data_ptr(),
        builder.spec_query_start_loc.data_ptr(),
        builder.num_accepted_tokens.data_ptr(),
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = builder.build(
            0,
            common,
            num_accepted_tokens=accepted,
            num_decode_draft_tokens_cpu=drafts,
        )
    torch.npu.synchronize()

    assert isinstance(captured, PleShortConvAttentionMetadata)
    assert captured.spec_state_indices_tensor.data_ptr() == output_pointers[0]
    assert captured.spec_sequence_masks.data_ptr() == output_pointers[1]
    assert captured.spec_query_start_loc.data_ptr() == output_pointers[2]
    assert captured.num_accepted_tokens.data_ptr() == output_pointers[3]
    block_table_cpu = block_table.cpu()

    replay_cases = [
        ([block_size, 2 * block_size + 1, 1], [spec_len, 1, 2]),
        ([block_size + 1, 3 * block_size + 7, block_size - 1], [1, spec_len, 1]),
    ]
    for step, (seq_values, accepted_values) in enumerate(replay_cases):
        seq_lens.copy_(torch.tensor(seq_values, dtype=torch.int32, device=device))
        accepted.copy_(torch.tensor(accepted_values, dtype=torch.int32, device=device))
        graph.replay()
        expected = original_build(
            reference_builder,
            0,
            common,
            num_accepted_tokens=accepted,
            num_decode_draft_tokens_cpu=drafts,
        )
        torch.npu.synchronize()

        fast_state = captured.spec_state_indices_tensor.cpu()
        fast_accepted = captured.num_accepted_tokens.cpu()
        fast_mask = captured.spec_sequence_masks.cpu()
        torch.testing.assert_close(fast_state, expected.spec_state_indices_tensor.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(fast_accepted, expected.num_accepted_tokens.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(fast_mask, expected.spec_sequence_masks.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            captured.spec_query_start_loc.cpu(),
            expected.spec_query_start_loc.cpu(),
            rtol=0,
            atol=0,
        )

        selected = [
            int(block_table_cpu[row, max((seq_len - 1) // block_size, 0)].item())
            for row, seq_len in enumerate(seq_values)
        ]
        assert fast_state.tolist() == selected
        assert fast_accepted.tolist() == accepted_values
        assert fast_mask.tolist() == [True] * num_reqs
        if step == 0:
            assert fast_state[0].item() == int(block_table_cpu[0, 0].item())
        else:
            assert fast_state[0].item() == int(block_table_cpu[0, 1].item())
        assert (
            builder.spec_state_indices_tensor.data_ptr(),
            builder.spec_sequence_masks.data_ptr(),
            builder.spec_query_start_loc.data_ptr(),
            builder.num_accepted_tokens.data_ptr(),
        ) == output_pointers
