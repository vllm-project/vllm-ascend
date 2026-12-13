# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.compact_draft_c8_rows import compact_draft_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.dual_rms_concat import dual_rms_concat
from vllm_ascend.ops.triton.hy_v4_flash.gated_residual import gated_residual
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_paged_field
from vllm_ascend.ops.triton.hy_v4_flash.prepare_draft_c8_metadata import try_prepare_draft_c8_metadata
from vllm_ascend.ops.triton.hy_v4_flash.rounded_add_rms_norm import rounded_add_rms_norm

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="requires Triton-Ascend on A2/A3/A5",
)


@pytest.mark.parametrize("batch", [1, 8, 16, 32])
@torch.inference_mode()
def test_draft_c8_compaction_stable_order(batch):
    # The five-token draft proposes six query positions including the anchor.
    queries, history = 6, 1024
    candidates = history + queries
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, C8_ROW_BYTES), dtype=torch.uint8, generator=generator)
    selected = torch.arange(candidates).expand(batch, queries, -1).clone()
    selected[:, :, :history:3] = -1
    offsets = torch.arange(queries)
    selected[..., -queries:].masked_fill_(offsets[None, :] > offsets[:, None], -1)
    selected[0] = -1
    rows_npu, selected_npu = rows.to("npu"), selected.to("npu")
    for sharing in (False, True):
        packed, indices, lengths, active = compact_draft_c8_rows(rows_npu, selected_npu, share_history=sharing)
        packed, indices, lengths, active = (x.cpu() for x in (packed, indices, lengths, active))
        torch.testing.assert_close(rows_npu.cpu(), rows, rtol=0, atol=0)
        torch.testing.assert_close(selected_npu.cpu(), selected, rtol=0, atol=0)
        for request in range(batch):
            for query in range(queries):
                output = request * queries + query
                valid = selected[request, query] >= 0
                count = int(valid.sum())
                assert lengths[output] == max(count, 1)
                assert active[output] == (count > 0)
                expected_indices = torch.arange(candidates, dtype=torch.int32)
                expected_indices[max(count, 1) :] = -1
                torch.testing.assert_close(indices[output, 0, 0], expected_indices, rtol=0, atol=0)
                if count:
                    actual_rows = packed[request if sharing else output, :count]
                    torch.testing.assert_close(actual_rows, rows[request, valid], rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch,dtype,strided",
    [
        (1, torch.bfloat16, False),
        (32, torch.bfloat16, True),
        (1, torch.float16, False),
        (1, torch.float32, False),
    ],
)
@torch.inference_mode()
def test_draft_norm_fusions_preserve_rounding_and_inputs(batch, dtype, strided):
    torch.manual_seed(1024)
    hidden = torch.randn(batch * 6, 8192 if strided else 4096, dtype=dtype, device="npu")
    residual = torch.randn_like(hidden)
    if strided:
        hidden, residual = hidden[:, ::2], residual[:, ::2]
    weight = torch.randn(4096, dtype=dtype, device="npu")
    gate = torch.randn_like(weight)
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    h, r, w, g = (tensor.cpu() for tensor in (hidden, residual, weight, gate))
    expected_residual = (h.float() + r.float()).to(h.dtype)

    def reference(values):
        values = values.float()
        return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6) * w.float()).to(dtype)

    rtol, atol, max_error = {
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float16: (2**-9, 2**-9, 0.1),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[dtype]
    normalized, updated = rounded_add_rms_norm(hidden, residual, norm)
    torch.testing.assert_close(updated.cpu(), expected_residual, rtol=0, atol=0)
    for actual, expected in (
        (normalized, reference(expected_residual)),
        (dual_rms_concat(hidden, residual, norm, norm), torch.cat((reference(h), reference(r)), -1)),
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
        assert (actual.cpu().float() - expected.float()).abs().max() <= max_error
    expected_gate = (h.float() + (r.float() * g.float()).to(dtype).float()).to(dtype)
    torch.testing.assert_close(gated_residual(hidden, residual, gate).cpu(), expected_gate, rtol=0, atol=0)
    for actual, original in zip((hidden, residual, weight, gate), (h, r, w, g)):
        torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)


@pytest.mark.parametrize("shared_table", [False, True])
@torch.inference_mode()
def test_paged_fields_match_exact_bytes_across_updates(shared_table):
    cache = torch.randint(
        256, (16 * 64, C8_ROW_BYTES), dtype=torch.uint8, generator=torch.Generator().manual_seed(1024)
    )
    table = torch.tensor([[0, 7, 3, 9], [15, 4, 12, 2], [8, 1, 5, 6]], dtype=torch.int32)
    if shared_table:
        table = table[0]
    positions = torch.tensor([[0, 63, 64, 191], [255, 65, 128, 63], [64, 192, 0, 255]])
    cache_npu = cache.npu()
    # Gather supports strided request rows, while page columns remain dense.
    table_npu = table.npu()
    if not shared_table:
        table_npu = table_npu.repeat_interleave(2, dim=0)[::2]
    for step in range(2):
        current = positions.roll(step, dims=-1)
        blocks = table[current // 64] if shared_table else table.gather(1, current // 64)
        slots = blocks.long() * 64 + current % 64
        for start, end in ((0, 512), (512, 640), (640, C8_ROW_BYTES)):
            actual = gather_paged_field(cache_npu, table_npu, current.npu(), 64, start, end)
            torch.testing.assert_close(actual.cpu(), cache[slots, start:end], rtol=0, atol=0)
        torch.testing.assert_close(cache_npu.cpu(), cache, rtol=0, atol=0)
        cache.bitwise_xor_(17)
        cache_npu.copy_(cache)


@pytest.mark.parametrize("batch,padded,window", [(1, 8, 0), (8, 8, 128), (16, 16, 128), (32, 32, 128)])
@torch.inference_mode()
def test_target_reuse_metadata_updates_and_clears_padding(batch, padded, window):
    width, topk, columns = 6, 1024, 17
    snapshot = torch.arange(batch * 2 * topk * 2).reshape(batch * 2, -1)[:, ::2] % 257 - 1
    current = torch.arange(batch * columns * 2).reshape(batch, -1)[:, ::2]
    table = torch.full((padded, columns), -77, dtype=torch.int32, device="npu")
    indices = torch.full((padded, width, topk + window + width), -77, dtype=torch.int64, device="npu")
    device_snapshot = snapshot.contiguous().npu().repeat_interleave(2, dim=1)[:, ::2]
    device_current = current.contiguous().npu().repeat_interleave(2, dim=1)[:, ::2]
    for step in range(2):
        active = torch.arange(padded) < batch
        active[step::3] = False
        sources = torch.arange(padded).clamp_max(batch - 1) * 2
        anchors = torch.arange(padded) * 7 + 5 + step * 257
        assert try_prepare_draft_c8_metadata(
            device_snapshot,
            device_current,
            table,
            indices,
            active.npu(),
            sources.npu(),
            anchors.npu(),
            batch,
            padded,
            window,
        )
        expected = torch.full(indices.shape, -1, dtype=torch.int64)
        for request in range(batch):
            if not active[request]:
                continue
            start = int(anchors[request]) - window
            history = snapshot[sources[request]]
            history = history.masked_fill((history < 0) | (history >= start), -1)
            for query in range(width):
                expected[request, query, :topk] = history
                expected[request, query, topk : topk + window] = torch.arange(start, start + window).clamp_min(-1)
                expected[request, query, topk + window : topk + window + query + 1] = anchors[request] + torch.arange(
                    query + 1
                )
        torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(table[:batch].cpu(), current.int(), rtol=0, atol=0)
        assert table[batch:].eq(0).all()
    torch.testing.assert_close(device_snapshot.cpu(), snapshot, rtol=0, atol=0)
    torch.testing.assert_close(device_current.cpu(), current, rtol=0, atol=0)
