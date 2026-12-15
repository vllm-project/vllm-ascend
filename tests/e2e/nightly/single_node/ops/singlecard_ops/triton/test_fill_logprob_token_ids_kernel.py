# SPDX-License-Identifier: Apache-2.0
# Kernel source: vllm_ascend/ops/triton/sample/fill_logprob_token_idx.py
# Coverage: _fill_logprob_token_ids_kernel
"""
Precision test for _fill_logprob_token_ids_kernel.

Kernel signature:
    _fill_logprob_token_ids_kernel(
        out_token_ids_ptr,           # [batch_size, 1 + num_cols] output token IDs
        out_token_ids_stride,        # stride(0) of out_token_ids
        out_valid_mask_ptr,          # [batch_size, 1 + num_cols] validity mask
        out_valid_mask_stride,       # stride(0) of valid_mask
        sampled_token_ids_ptr,       # [batch_size] sampled token IDs
        topk_indices_ptr,            # int32 [batch_size, NUM_TOPK] top-k indices
        topk_indices_stride,         # stride(0) of topk_indices
        expanded_idx_mapping_ptr,    # [batch_size] -> req_state_idx
        num_per_req_token_ids_ptr,   # [max_num_reqs] count of custom tokens
        per_req_token_ids_ptr,       # [max_num_reqs, MAX_LOGPROB_TOKEN_IDS]
        per_req_token_ids_stride,    # stride(0) of per_req_token_ids
        NUM_TOPK: tl.constexpr,
        PADDED_COLS: tl.constexpr,
    )

Fills logprob token IDs matrix:
- Column 0: always the sampled token (always valid).
- Remaining columns: per-request custom token IDs if num_custom > 0,
  otherwise top-k indices.
"""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.fill_logprob_token_idx import (
    _fill_logprob_token_ids_kernel,
    fill_logprob_token_ids,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

MAX_LOGPROB_TOKEN_IDS = 128


def _fill_logprob_token_ids_ref(
    batch_size,
    sampled_token_ids,
    topk_indices,
    expanded_idx_mapping,
    num_per_req_token_ids,
    per_req_token_ids,
    NUM_TOPK,
    PADDED_COLS,
    output_cols=None,
):
    """CPU reference for _fill_logprob_token_ids_kernel."""
    num_cols = PADDED_COLS if output_cols is None else output_cols
    out_token_ids = torch.zeros(batch_size, 1 + num_cols, dtype=torch.int64)
    out_valid_mask = torch.zeros(batch_size, 1 + num_cols, dtype=torch.bool)

    out_token_ids[:, 0] = sampled_token_ids
    out_valid_mask[:, 0] = True

    for b in range(batch_size):
        req_state_idx = expanded_idx_mapping[b].item()
        num_custom = num_per_req_token_ids[req_state_idx].item()

        if num_custom > 0:
            # Override topk with per-request custom tokens
            count = min(num_custom, PADDED_COLS, num_cols)
            out_token_ids[b, 1 : 1 + count] = per_req_token_ids[req_state_idx, :count].to(torch.int64)
            out_valid_mask[b, 1 : 1 + count] = True
        elif NUM_TOPK > 0:
            # Fill with topk indices
            count = min(NUM_TOPK, PADDED_COLS, num_cols)
            out_token_ids[b, 1 : 1 + count] = topk_indices[b, :count].to(torch.int64)
            out_valid_mask[b, 1 : 1 + count] = True

    return out_token_ids, out_valid_mask


class TestFillLogprobTokenIdsKernel:
    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    @pytest.mark.parametrize("topk,batch_size", [(0, 1), (0, 8), (3, 4), (5, 8)])
    def test_custom_token_ids(self, batch_size, topk):
        """Test with per-request custom token IDs."""
        init_device_properties_triton()
        torch.manual_seed(42)
        device = "npu"

        num_reqs = 4
        PADDED_COLS = 16
        NUM_TOPK = topk

        sampled_token_ids = torch.randint(0, 1000, (batch_size,), dtype=torch.int64, device=device)
        # Production converts top-k IDs to int32 before launching this kernel.
        topk_indices = torch.randint(
            0,
            1000,
            (batch_size, max(NUM_TOPK, 1)),
            dtype=torch.int32,
            device=device,
        )
        # Deterministically include request 0, which owns the custom token IDs.
        expanded_idx_mapping = torch.arange(batch_size, dtype=torch.int32, device=device) % num_reqs

        # Some requests get custom token IDs, others don't
        num_per_req_token_ids = torch.zeros(num_reqs, dtype=torch.int32, device=device)
        per_req_token_ids = torch.zeros(num_reqs, MAX_LOGPROB_TOKEN_IDS, dtype=torch.int32, device=device)
        # Request 0 has custom tokens
        num_per_req_token_ids[0] = 3
        per_req_token_ids[0, 0] = 100
        per_req_token_ids[0, 1] = 200
        per_req_token_ids[0, 2] = 300

        out_token_ids = torch.zeros(batch_size, 1 + PADDED_COLS, dtype=torch.int64, device=device)
        out_valid_mask = torch.zeros(batch_size, 1 + PADDED_COLS, dtype=torch.bool, device=device)

        _fill_logprob_token_ids_kernel[(batch_size,)](
            out_token_ids,
            out_token_ids.stride(0),
            out_valid_mask,
            out_valid_mask.stride(0),
            sampled_token_ids,
            topk_indices,
            topk_indices.stride(0),
            expanded_idx_mapping,
            num_per_req_token_ids,
            per_req_token_ids,
            per_req_token_ids.stride(0),
            NUM_TOPK=NUM_TOPK,
            PADDED_COLS=PADDED_COLS,
        )
        torch.npu.synchronize()

        expected_ids, expected_mask = _fill_logprob_token_ids_ref(
            batch_size,
            sampled_token_ids.cpu(),
            topk_indices.cpu(),
            expanded_idx_mapping.cpu(),
            num_per_req_token_ids.cpu(),
            per_req_token_ids.cpu(),
            NUM_TOPK,
            PADDED_COLS,
        )

        assert torch.equal(out_token_ids.cpu(), expected_ids), (
            f"Token IDs do not match for batch_size={batch_size}, topk={topk}."
        )
        assert torch.equal(out_valid_mask.cpu(), expected_mask), (
            f"Valid mask do not match for batch_size={batch_size}, topk={topk}."
        )

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_no_custom_no_topk(self):
        """When both custom and topk are empty, only sampled token is written."""
        init_device_properties_triton()
        torch.manual_seed(42)
        device = "npu"

        batch_size = 2
        NUM_TOPK = 0
        PADDED_COLS = 8
        sampled_token_ids = torch.tensor([42, 77], dtype=torch.int64, device=device)
        topk_indices = torch.zeros(batch_size, 1, dtype=torch.int32, device=device)
        expanded_idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
        num_per_req_token_ids = torch.zeros(2, dtype=torch.int32, device=device)
        per_req_token_ids = torch.zeros(2, MAX_LOGPROB_TOKEN_IDS, dtype=torch.int32, device=device)

        out_token_ids = torch.zeros(batch_size, 1 + PADDED_COLS, dtype=torch.int64, device=device)
        out_valid_mask = torch.zeros(batch_size, 1 + PADDED_COLS, dtype=torch.bool, device=device)

        _fill_logprob_token_ids_kernel[(batch_size,)](
            out_token_ids,
            out_token_ids.stride(0),
            out_valid_mask,
            out_valid_mask.stride(0),
            sampled_token_ids,
            topk_indices,
            topk_indices.stride(0),
            expanded_idx_mapping,
            num_per_req_token_ids,
            per_req_token_ids,
            per_req_token_ids.stride(0),
            NUM_TOPK=NUM_TOPK,
            PADDED_COLS=PADDED_COLS,
        )
        torch.npu.synchronize()

        expected_ids, expected_mask = _fill_logprob_token_ids_ref(
            batch_size,
            sampled_token_ids.cpu(),
            topk_indices.cpu(),
            expanded_idx_mapping.cpu(),
            num_per_req_token_ids.cpu(),
            per_req_token_ids.cpu(),
            NUM_TOPK,
            PADDED_COLS,
        )

        torch.testing.assert_close(out_token_ids.cpu(), expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(out_valid_mask.cpu(), expected_mask, rtol=0, atol=0)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    @pytest.mark.parametrize(
        "batch_size,num_topk,max_custom",
        [
            (4, 0, 1),
            (4, 3, 3),
            (4, 5, 3),
            (2, 4097, 3),
            (2, 152064, 3),
        ],
    )
    def test_wrapper_unaligned_num_cols(self, batch_size, num_topk, max_custom):
        """Verify exact [batch_size, 1 + num_cols] outputs for non-power-of-2 widths."""
        init_device_properties_triton()
        torch.manual_seed(42)
        device = "npu"

        num_reqs = 2
        sampled_token_ids = torch.randint(0, 1000, (batch_size,), dtype=torch.int64, device=device)
        topk_indices = (
            torch.randint(0, 1000, (batch_size, num_topk), dtype=torch.int32, device=device) if num_topk > 0 else None
        )
        # Row 0 uses custom tokens; row 1 uses default top-k candidates.
        expanded_idx_mapping = torch.tensor(
            [1 if i % 2 == 0 else 0 for i in range(batch_size)], dtype=torch.int32, device=device
        )
        num_per_req_token_ids = torch.tensor([0, max_custom], dtype=torch.int32, device=device)
        per_req_token_ids = torch.zeros(num_reqs, max(max_custom, 1), dtype=torch.int32, device=device)
        per_req_token_ids[1, :max_custom] = torch.arange(100, 100 + max_custom, dtype=torch.int32, device=device)

        out_token_ids, out_valid_mask = fill_logprob_token_ids(
            sampled_token_ids,
            topk_indices,
            expanded_idx_mapping,
            num_per_req_token_ids,
            per_req_token_ids,
            max_per_req_token_ids=max_custom,
        )
        torch.npu.synchronize()

        num_cols = max(num_topk, max_custom)
        expected_ids, expected_mask = _fill_logprob_token_ids_ref(
            batch_size,
            sampled_token_ids.cpu(),
            None if topk_indices is None else topk_indices.cpu(),
            expanded_idx_mapping.cpu(),
            num_per_req_token_ids.cpu(),
            per_req_token_ids.cpu(),
            num_topk,
            num_cols,
            output_cols=num_cols,
        )

        assert out_token_ids.shape == (batch_size, 1 + num_cols)
        assert out_valid_mask.shape == (batch_size, 1 + num_cols)
        assert torch.equal(out_token_ids.cpu(), expected_ids)
        assert torch.equal(out_valid_mask.cpu(), expected_mask)

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_large_unaligned_near_segment_tail(self):
        """Regression for SMMU fault when out_token_ids sits near the end of a mapped segment.

        With num_topk=152064, next_power_of_2(num_cols)=262144 exceeds num_cols by
        110,080 int64 elements (~860 KiB). Padding allocations place the 2.32 MiB
        out_token_ids buffer near the end of a 20 MiB caching-allocator segment so
        any full-block read-modify-write past num_cols triggers an SMMU fault.
        """
        init_device_properties_triton()
        torch.manual_seed(42)
        device = "npu"

        batch_size = 2
        num_topk = 152064
        max_custom = 3

        sampled_token_ids = torch.tensor([11, 12], dtype=torch.int64, device=device)
        topk_indices = torch.randint(0, num_topk, (batch_size, num_topk), dtype=torch.int32, device=device)
        expanded_idx_mapping = torch.tensor([1, 0], dtype=torch.int32, device=device)
        num_per_req_token_ids = torch.tensor([0, max_custom], dtype=torch.int32, device=device)
        per_req_token_ids = torch.tensor([[0, 0, 0], [5, 6, 7]], dtype=torch.int32, device=device)

        expected_ids, expected_mask = _fill_logprob_token_ids_ref(
            batch_size,
            sampled_token_ids.cpu(),
            topk_indices.cpu(),
            expanded_idx_mapping.cpu(),
            num_per_req_token_ids.cpu(),
            per_req_token_ids.cpu(),
            num_topk,
            num_topk,
            output_cols=num_topk,
        )
        expected_ids_npu = expected_ids.to(device)
        expected_mask_npu = expected_mask.to(device)

        # Probe multiple segment-tail offsets and stacked allocations within a 20 MiB pool.
        pad_sizes = (
            0,
            17 * 1024 * 1024 + 400 * 1024,
            17 * 1024 * 1024 + 512 * 1024,
            17 * 1024 * 1024 + 640 * 1024,
        )
        held: list[torch.Tensor] = []
        try:
            for pad_bytes in pad_sizes:
                held.clear()
                torch.npu.empty_cache()
                if pad_bytes > 0:
                    held.append(torch.empty(pad_bytes, dtype=torch.uint8, device=device))
                out_ids, out_mask = fill_logprob_token_ids(
                    sampled_token_ids,
                    topk_indices,
                    expanded_idx_mapping,
                    num_per_req_token_ids,
                    per_req_token_ids,
                    max_per_req_token_ids=max_custom,
                )
                torch.npu.synchronize()
                assert torch.equal(out_ids, expected_ids_npu)
                assert torch.equal(out_mask, expected_mask_npu)
                held.append(out_ids)
                held.append(out_mask)

            held.clear()
            torch.npu.empty_cache()
            for _ in range(10):
                out_ids, out_mask = fill_logprob_token_ids(
                    sampled_token_ids,
                    topk_indices,
                    expanded_idx_mapping,
                    num_per_req_token_ids,
                    per_req_token_ids,
                    max_per_req_token_ids=max_custom,
                )
                torch.npu.synchronize()
                assert torch.equal(out_ids, expected_ids_npu)
                assert torch.equal(out_mask, expected_mask_npu)
                held.append(out_ids)
                held.append(out_mask)
        finally:
            held.clear()
            torch.npu.empty_cache()

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_direct_kernel_clamps_to_padded_cols(self):
        """Direct kernel launches clamp custom/topk counts to PADDED_COLS without touching tail guards."""
        init_device_properties_triton()
        device = "npu"

        batch_size = 2
        padded_cols = 4
        num_topk = 6
        tail_guard = 16
        sentinel_id = 0x5A5A5A5A

        sampled_token_ids = torch.tensor([10, 20], dtype=torch.int64, device=device)
        topk_indices = torch.arange(batch_size * num_topk, dtype=torch.int32, device=device).view(batch_size, num_topk)
        expanded_idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
        num_per_req_token_ids = torch.tensor([6, 0], dtype=torch.int32, device=device)
        per_req_token_ids = torch.arange(200, 200 + 2 * 8, dtype=torch.int32, device=device).view(2, 8)

        total_elems = batch_size * (1 + padded_cols)
        backing_ids = torch.full((total_elems + tail_guard,), sentinel_id, dtype=torch.int64, device=device)
        backing_mask = torch.ones((total_elems + tail_guard,), dtype=torch.bool, device=device)
        backing_ids[:total_elems].zero_()
        backing_mask[:total_elems].zero_()

        out_token_ids = backing_ids[:total_elems].view(batch_size, 1 + padded_cols)
        out_valid_mask = backing_mask[:total_elems].view(batch_size, 1 + padded_cols)

        _fill_logprob_token_ids_kernel[(batch_size,)](
            out_token_ids,
            out_token_ids.stride(0),
            out_valid_mask,
            out_valid_mask.stride(0),
            sampled_token_ids,
            topk_indices,
            topk_indices.stride(0),
            expanded_idx_mapping,
            num_per_req_token_ids,
            per_req_token_ids,
            per_req_token_ids.stride(0),
            NUM_TOPK=num_topk,
            PADDED_COLS=padded_cols,
        )
        torch.npu.synchronize()

        expected_ids, expected_mask = _fill_logprob_token_ids_ref(
            batch_size,
            sampled_token_ids.cpu(),
            topk_indices.cpu(),
            expanded_idx_mapping.cpu(),
            num_per_req_token_ids.cpu(),
            per_req_token_ids.cpu(),
            num_topk,
            padded_cols,
        )

        assert torch.equal(out_token_ids.cpu(), expected_ids)
        assert torch.equal(out_valid_mask.cpu(), expected_mask)
        assert torch.all(backing_ids[total_elems:].cpu() == sentinel_id)
        assert torch.all(backing_mask[total_elems:].cpu())
