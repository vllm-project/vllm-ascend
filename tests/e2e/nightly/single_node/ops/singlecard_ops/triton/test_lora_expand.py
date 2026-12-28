# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch
import vllm.envs as envs

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.lora import triton_ops


@pytest.mark.parametrize(
    "rows,rank,width,out_dtype,add",
    [
        (4, 32, 16, torch.float16, False),  # TP-local slice below rank
        (8, 8, 8, torch.bfloat16, True),  # GLM narrow projection
        (32, 8, 12, torch.float32, True),  # partial reduction
        (128, 16, 257, torch.float32, True),  # partial dot tile
        (512, 8, 256, torch.bfloat16, False),  # full 64 x 256 SGMV tile
        (128, 32, 257, torch.bfloat16, True),  # masked addition with low-precision output
        (128, 64, 256, torch.float16, False),
    ],
)
@pytest.mark.parametrize("segmented", [False, True])
def test_expand_eager_and_replay(rows, rank, width, out_dtype, add, segmented):
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    gen = torch.Generator().manual_seed(23427)
    z = torch.randint(-4, 5, (rows, rank), generator=gen).float() / 64
    b = torch.randint(-8, 9, (2, width, rank), generator=gen).bfloat16() / 32
    if out_dtype == torch.float32:
        # 512.125 * 128 = 65552. Casting the input to half loses 16 and
        # casting the product to half overflows before the FP32 addition.
        b = b.half()
        b[:, 0].zero_()
        b[:, 0, 0] = 128
        z[:, 0] = 512.125
    z_npu, b_npu = z.npu(), b.npu().unsqueeze(1)
    y = torch.full((rows, width + 5), 0.25, dtype=out_dtype, device="npu")
    ids = torch.zeros(4 if segmented else rows, dtype=torch.long, device="npu")
    lengths = torch.full_like(ids, rows // 4)
    starts = lengths.cumsum(0) - lengths

    def run():
        if segmented:
            triton_ops.sgmv_expand_slice(z_npu, b_npu, y, starts, lengths, ids, 4, rows // 4, rows, 2, width, add)
        else:
            triton_ops.bgmv_expand_slice(z_npu, b_npu, y, ids, 2, width, add)

    def check(route):
        expected = torch.full((rows, width + 5), 0.25, dtype=out_dtype)
        for slot in (0, 1):
            mask = route == slot
            delta = z[mask] @ b[slot].float().T
            expected[mask, 2 : 2 + width] = (delta + (0.25 if add else 0.0)).to(out_dtype)
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)

    with patch.object(triton_ops, "_torch_project", side_effect=AssertionError("unexpected Torch fallback")):
        run()
        check(torch.zeros(rows, dtype=torch.long))
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        # Grow an active segment past the launch hint, then switch all slots.
        if segmented:
            sizes = torch.tensor([1, 0, rows - 2, 1])
            lengths.copy_(sizes)
            # Leave starts stale. Direct replay must use the new lengths.
        route = torch.arange(ids.numel()) % 3 - 1
        # A5 can intermittently lose the old FP32 output on later segment tiles.
        replays = 8 if segmented and out_dtype == torch.float32 else 1
        for current in (route, torch.ones_like(route)):
            ids.copy_(current)
            for _ in range(replays):
                y.fill_(0.25)
                graph.replay()
                check(current.repeat_interleave(sizes) if segmented else current)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_small_bgmv_linear_slices(dtype):
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    from vllm_ascend.ops.triton.lora_expand import try_bgmv_linear

    gen = torch.Generator().manual_seed(26184)
    widths = (16, 513)
    x = torch.randint(-2, 3, (4, 2560), generator=gen).to(dtype) / 64
    a = [torch.randint(-2, 3, (2, 1, 8, x.size(1)), generator=gen).to(dtype) / 64 for _ in widths]
    b = [torch.randint(-2, 3, (2, 1, w, 8), generator=gen).to(dtype) / 32 for w in widths]
    y = torch.full((4, sum(widths) + 5), 0.125, dtype=dtype, device="npu")
    for sign in (1, -1):
        ids = torch.tensor([0, 1, -1, 2]) if sign == 1 else torch.tensor([1, -1, 0, 0])
        expected = torch.full_like(y, 0.125, device="cpu")
        for row, slot in enumerate(ids.tolist()):
            if 0 <= slot < 2:
                delta = torch.cat(
                    [(x[row].float() @ av[slot, 0].float().T) @ bv[slot, 0].float().T for av, bv in zip(a, b)]
                )
                expected[row, : sum(widths)] = (0.125 + sign * 0.5 * delta).to(dtype)
        aa = [v.npu() for v in a]
        bb = [(sign * v).npu() for v in b]
        for invariant in (False, True):
            y.fill_(0.125)
            with patch.object(envs, "VLLM_BATCH_INVARIANT", invariant):
                assert try_bgmv_linear(x.npu(), aa, bb, y, ids.npu(), 0.5, widths)
            torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)
        # An invalid last slice must reject the entire call before the first write.
        assert not try_bgmv_linear(x.npu(), aa, [bb[0], bb[1].float()], y, ids.npu(), 0.5, widths)
        torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)


def test_small_linear_replays_updated_adapter_ids():
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU

    # Qwen3.5-27B up_proj at TP4. Both factors differ between adapters.
    gen = torch.Generator().manual_seed(26184)
    x = torch.randint(-2, 3, (4, 5120), generator=gen).bfloat16() / 64
    a = torch.randint(-2, 3, (2, 1, 8, 5120), generator=gen).bfloat16() / 64
    b = torch.randint(-2, 3, (2, 1, 4352, 8), generator=gen).bfloat16() / 32
    x_npu, a_npu, b_npu = x.npu(), a.npu(), b.npu()
    y = x_npu.new_zeros(4, b.size(2))
    wrapper = PunicaWrapperNPU(4, 4, y.device)
    wrapper.no_lora = False
    wrapper.is_prefill = False
    ids = wrapper._token_lora_indices[:4]
    initial = [0, 1, 0, 1]
    ids.copy_(torch.tensor(initial))

    def run():
        wrapper.add_lora_linear(y, x_npu, (a_npu,), (b_npu,), 0.5, (b.size(2),))

    def check(route):
        expected = torch.zeros_like(y, device="cpu")
        for row, slot in enumerate(route):
            if slot >= 0:
                z = x[row].float() @ a[slot, 0].float().T
                expected[row] = (0.5 * z) @ b[slot, 0].float().T
        torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)

    with patch.object(triton_ops, "_torch_project", side_effect=AssertionError("unexpected Torch fallback")):
        run()
        check(initial)
        graph = torch.npu.NPUGraph()
        with (
            patch.object(triton_ops.lora_expand, "try_bgmv_linear", side_effect=AssertionError("Eager-only fusion")),
            torch.npu.graph(graph),
        ):
            run()
        for route in ([1, -1, 0, 1], [-1, 0, 1, -1]):
            ids.copy_(torch.tensor(route))
            y.zero_()
            graph.replay()
            check(route)


def test_single_segment_uses_live_length():
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    x = torch.ones(128, 128, dtype=torch.bfloat16, device="npu")
    a = torch.ones(1, 1, 8, 128, dtype=x.dtype, device=x.device)
    b = torch.ones(1, 1, 256, 8, dtype=x.dtype, device=x.device)
    z = torch.zeros(128, 8, dtype=torch.float32, device=x.device)
    y = torch.zeros(128, 256, dtype=x.dtype, device=x.device)
    ids = torch.zeros(1, device=x.device, dtype=torch.long)
    lengths = torch.full_like(ids, 128)
    for live in (128, 3, 0):
        z.zero_()
        y.zero_()
        lengths.fill_(live)
        args = (ids, lengths, ids, 1, 128, 128)
        triton_ops.sgmv_shrink(x, a, z, *args, 0.5)
        triton_ops.sgmv_expand_slice(z, b, y, *args, 0, 256, True)
        expected = (torch.arange(128) < live).float().unsqueeze(1)
        torch.testing.assert_close(z.cpu(), (64 * expected).expand_as(z))
        torch.testing.assert_close(y.float().cpu(), (512 * expected).expand_as(y))


def test_single_segment_linear_reuses_scratch():
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    from vllm_ascend.ops.triton.lora_expand import try_sgmv_linear

    x = torch.ones(128, 256, dtype=torch.bfloat16, device="npu")
    a = torch.ones(2, 1, 8, 256, dtype=x.dtype, device=x.device)
    widths = (16, 512)
    b = [torch.ones(2, 1, width, 8, dtype=x.dtype, device=x.device) for width in widths]
    y = x.new_empty(128, sum(widths))
    scratch = torch.empty(128, 8, device=x.device)
    ids = torch.tensor([1], device=x.device)
    lengths = torch.empty_like(ids)
    for live in (128, 3, 0):
        lengths.fill_(live)
        y.fill_(16)
        assert try_sgmv_linear(x, (a, -a), b, y, ids, lengths, 0.5, widths, scratch)
        expected = torch.full_like(y, 16)
        expected[:live, :16] += 1024
        expected[:live, 16:] -= 1024
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        assert not try_sgmv_linear(x, (a, a), b, y, ids, lengths, 0.5, widths, scratch.half())
        torch.testing.assert_close(y, expected, rtol=0, atol=0)


def test_warmup_preserves_output_and_covers_mixed_batches():
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    x = torch.ones(288, 128, dtype=torch.bfloat16, device="npu")
    a = x.new_ones((2, 1, 8, 128))
    b = x.new_ones((2, 1, 256, 8))
    y = x.new_full((288, 256), -3)
    seen: set[tuple] = set()
    for add in (False, True):
        triton_ops.warmup_linear(seen, x, y, (a,), (b,), (256,), 1.0, add, 9)
        torch.testing.assert_close(y, torch.full_like(y, -3), atol=0, rtol=0)

    # Nine short segments select a different Expand tile than a single long one.
    ids = torch.arange(9, device=x.device) % 2
    lengths = torch.full_like(ids, 32)
    z = torch.ones(288, 8, device=x.device)
    with patch("triton.runtime.jit.JITFunction._do_compile", side_effect=AssertionError("unwarmed SGMV")):
        triton_ops.sgmv_expand(z, b, y, lengths.cumsum(0) - lengths, lengths, ids, 9, 32, 288, True)
    torch.testing.assert_close(y, torch.full_like(y, 5), atol=0, rtol=0)


@pytest.mark.parametrize("rank,rows", [(8, 2), (16, 4)])
def test_logits_warmup_covers_small_decode(rank, rows):
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    x = torch.ones(288, 5120, dtype=torch.bfloat16, device="npu")
    a = x.new_ones((2, 1, rank, x.size(1)))
    b = x.new_ones((2, 1, 4352, rank))
    z = torch.full((288, rank), -1.0, device=x.device)
    logits = torch.full((288, b.size(2)), 5.0, device=x.device)
    ids = torch.arange(rows, device=x.device) % 2
    with patch.object(triton_ops, "_torch_project", side_effect=AssertionError("unexpected Torch fallback")):
        triton_ops.warmup_logits(x, a, z, b, logits, 1.0)
        torch.testing.assert_close(z, torch.full_like(z, -1), atol=0, rtol=0)
        torch.testing.assert_close(logits, torch.full_like(logits, 5), atol=0, rtol=0)
        # At rank 8 the vector kernel sees 8 jobs in warmup and 16 at two rows.
        with patch("triton.runtime.jit.JITFunction._do_compile", side_effect=AssertionError("unwarmed BGMV")):
            triton_ops.bgmv_shrink(x[:rows], a, z[:rows], ids)
            triton_ops.bgmv_expand(z[:rows], b, logits[:rows], ids)
    torch.testing.assert_close(logits[:rows], torch.full_like(logits[:rows], x.size(1) * rank + 5), atol=0, rtol=0)


@pytest.mark.parametrize("rank,width,slots", [(8, 257, 2), (8, 4352, 2), (16, 257, 2), (16, 1024, 4), (32, 513, 2)])
def test_batch_invariant_split_and_reorder(rank, width, slots):
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("Only A3 and A5 select the Triton backend")
    # The small request crosses the vector/dot thresholds when batched.
    # Random inputs expose changes in FP32 reduction order.
    gen = torch.Generator().manual_seed(26187)
    x = torch.randn(64, 1024, generator=gen).half().npu()
    a = torch.randn(slots, 1, rank, 1024, generator=gen).half().npu()
    b = torch.randn(slots, 1, width, rank, generator=gen).half().npu()
    z = torch.randn(64, rank, generator=gen).npu()
    ids = torch.tensor([0] * 4 + [slots - 1] * 60, device="npu")
    lengths = torch.tensor([4, 60], device="npu")
    segments = (torch.tensor([0, 4], device="npu"), lengths, torch.tensor([0, slots - 1], device="npu"), 2, 60, 64)
    shrink = torch.full((4, 64, rank), 0.25, device="npu", dtype=torch.float32)
    expand = torch.full((4, 64, width), 0.25, device="npu", dtype=torch.float32)
    with (
        patch.object(envs, "VLLM_BATCH_INVARIANT", True),
        patch.object(triton_ops, "_torch_project", side_effect=AssertionError("unexpected Torch fallback")),
    ):
        triton_ops.sgmv_shrink(x, a, shrink[0], *segments, 0.5)
        triton_ops.sgmv_expand_slice(z, b, expand[0], *segments, 0, width, True)
        for index, part in [(1, slice(None)), (2, slice(4, 64)), (2, slice(4))]:
            triton_ops.bgmv_shrink(x[part], a, shrink[index, part], ids[part], 0.5)
            triton_ops.bgmv_expand_slice(z[part], b, expand[index, part], ids[part], 0, width, True)
        for i, part in [(1, slice(4, 64)), (0, slice(4))]:
            size = x[part].size(0)
            meta = (segments[0][:1], lengths[i : i + 1], segments[2][i : i + 1], 1, size, size)
            triton_ops.sgmv_shrink(x[part], a, shrink[3, part], *meta, 0.5)
            triton_ops.sgmv_expand_slice(z[part], b, expand[3, part], *meta, 0, width, True)
        if rank == 8:
            # The fused Eager result must match the separate segmented projections.
            fused = x.new_full((4, width), 0.25)
            separate = x.new_full((64, width), 0.25)
            assert triton_ops.lora_expand.try_bgmv_linear(x[:4], (a,), (b,), fused, ids[:4], 0.5, (width,))
            triton_ops.sgmv_expand_slice(shrink[0], b, separate, *segments, 0, width, True)
            assert torch.equal(fused.cpu().view(torch.int16), separate[:4].cpu().view(torch.int16))
    for result in (shrink, expand):
        full, decode, split, segmented_split = result.cpu().view(torch.int32)
        assert torch.equal(full, decode)
        assert torch.equal(full, split)
        assert torch.equal(full, segmented_split)
