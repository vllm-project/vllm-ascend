# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3

DEVICE_TYPE = get_ascend_device_type()
SUPPORTED_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P)
IS_310P = DEVICE_TYPE == AscendDeviceType._310P


def tolerances(dtype: torch.dtype, hidden_in: int) -> tuple[float, float]:
    # Wide BF16/FP16 K-reductions accumulate ~1e-3 FP32 summation-order delta vs CPU matmul.
    if dtype == torch.bfloat16 and hidden_in > 4096:
        return 5e-3, DEFAULT_RTOL
    if hidden_in >= 4096:
        return 2e-3, DEFAULT_RTOL
    return DEFAULT_ATOL, DEFAULT_RTOL


def _skip_if_unsupported_on_310p(dtype: torch.dtype, hidden_in: int, lora_rank: int) -> None:
    if IS_310P and (dtype != torch.float16 or hidden_in % 16 != 0 or lora_rank % 8 != 0 or lora_rank > 128):
        pytest.skip("Atlas 310P direct LoRA shrink supports float16 with hidden_in % 16 == 0 and rank % 8 == 0 <= 128")


def bgmv_shrink_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    y: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    w_3d = w.squeeze(1) if w.dim() == 4 else w
    out = y.clone()
    num_adapters = w_3d.size(0)
    valid = (indices >= 0) & (indices < num_adapters)
    if valid.any():
        x_v = x[valid].to(torch.float32)
        w_v = w_3d[indices[valid]].transpose(-1, -2).to(torch.float32)
        z = torch.bmm(x_v.unsqueeze(1), w_v).squeeze(1)
        out[valid] = z * scaling
    return out


def _sgmv_active_mask(
    batch_size: int,
    num_adapters: int,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
) -> torch.Tensor:
    active = torch.zeros(batch_size, dtype=torch.bool)
    offset = 0
    num_segs = min(lora_indices.numel(), seq_len.numel())
    for i in range(num_segs):
        seg_len = int(seq_len[i].item())
        lid = int(lora_indices[i].item())
        if seg_len <= 0:
            continue
        end = min(offset + seg_len, batch_size)
        if 0 <= lid < num_adapters and offset < end:
            active[offset:end] = True
        offset = end
        if offset >= batch_size:
            break
    return active


def sgmv_shrink_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
    y: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    w_3d = w.squeeze(1) if w.dim() == 4 else w
    out = y.clone()
    num_adapters = w_3d.size(0)
    offset = 0
    num_segs = min(lora_indices.numel(), seq_len.numel())
    for i in range(num_segs):
        seg_len = int(seq_len[i].item())
        lid = int(lora_indices[i].item())
        if seg_len <= 0:
            continue
        end = min(offset + seg_len, x.size(0))
        if 0 <= lid < num_adapters and offset < end:
            x_seg = x[offset:end].to(torch.float32)
            w_seg = w_3d[lid].transpose(-1, -2).to(torch.float32)
            out[offset:end] = torch.matmul(x_seg, w_seg) * scaling
        offset = end
        if offset >= x.size(0):
            break
    return out


def bgmv_expand_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    y: torch.Tensor,
    slice_offset: int,
    slice_size: int,
) -> torch.Tensor:
    out = y.clone()
    valid = (indices >= 0) & (indices < w.size(0))
    if valid.any():
        w_sel = w[indices[valid]].transpose(-1, -2).to(torch.float32)
        z = torch.bmm(x[valid].unsqueeze(1).to(torch.float32), w_sel).squeeze(1)
        out[valid, slice_offset : slice_offset + slice_size] = (
            out[valid, slice_offset : slice_offset + slice_size].to(torch.float32) + z
        ).to(y.dtype)
    return out


def sgmv_expand_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
    y: torch.Tensor,
    slice_offset: int,
    slice_size: int,
) -> torch.Tensor:
    out = y.clone()
    offset = 0
    num_segs = min(lora_indices.numel(), seq_len.numel())
    for i in range(num_segs):
        seg_len = int(seq_len[i].item())
        lid = int(lora_indices[i].item())
        if seg_len <= 0:
            continue
        end = min(offset + seg_len, x.size(0))
        if 0 <= lid < w.size(0) and offset < end:
            w_seg = w[lid].transpose(-1, -2).to(torch.float32)
            z = torch.matmul(x[offset:end].to(torch.float32), w_seg)
            out[offset:end, slice_offset : slice_offset + slice_size] = (
                out[offset:end, slice_offset : slice_offset + slice_size].to(torch.float32) + z
            ).to(y.dtype)
        offset = end
        if offset >= x.size(0):
            break
    return out


def cleanup_npu() -> None:
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV direct kernel is registered only in A2/A3/310P builds",
)
@pytest.mark.parametrize(
    "batch_size,hidden_in,lora_rank,num_loras,dtype,scaling,pattern",
    [
        (1, 128, 16, 4, torch.float16, 0.5, "contig"),
        (1, 128, 8, 4, torch.float16, 1.0, "contig"),
        (4, 256, 128, 2, torch.float16, 0.5, "contig"),
        (4, 8192, 16, 4, torch.float16, 0.5, "interleaved"),
        (1, 14336, 64, 4, torch.bfloat16, 1.0, "contig"),
        (8, 4096, 32, 4, torch.bfloat16, 0.5, "interleaved"),
        (41, 4096, 32, 4, torch.bfloat16, 1.0, "interleaved"),
        # Single-adapter T=65 exercises ProcessBgmvSmall continuation across >2 tiles (32+32+1).
        (65, 128, 16, 1, torch.float16, 0.5, "contig"),
        (128, 4096, 64, 4, torch.float16, 0.5, "interleaved"),
        # Partial striped blocks across all three Cube blockM sizes (32, 64, 128) on 20-AIC hardware.
        (129, 128, 16, 4, torch.float16, 0.5, "interleaved"),
        (641, 128, 16, 4, torch.float16, 0.5, "interleaved"),
        (1281, 128, 16, 4, torch.float16, 0.5, "interleaved"),
        (512, 4096, 64, 4, torch.bfloat16, 1.0, "contig"),
        (32, 100, 12, 4, torch.bfloat16, 0.25, "interleaved"),
        # T=200, R=16 -> 400 tasks (10 tasks/core on 40 AIVs) exercises >8 loop iterations per core.
        (200, 100, 16, 4, torch.bfloat16, 0.5, "interleaved"),
        (32, 4096, 9, 4, torch.bfloat16, 0.5, "interleaved"),
        (32, 4096, 12, 4, torch.float16, 1.0, "interleaved"),
        (32, 4096, 12, 4, torch.float16, 0.5, "interleaved"),
        (16, 4096, 128, 4, torch.bfloat16, 1.0, "contig"),
        (256, 4096, 32, 256, torch.bfloat16, 1.0, "interleaved"),
        # H=65536 > uint16_t Nd2Nz srcDValue limit exercises the Cube -> 2D-AIV fallback guard.
        (16, 65536, 8, 2, torch.bfloat16, 0.5, "contig"),
    ],
)
@torch.inference_mode()
def test_bgmv_shrink(
    batch_size: int,
    hidden_in: int,
    lora_rank: int,
    num_loras: int,
    dtype: torch.dtype,
    scaling: float,
    pattern: str,
) -> None:
    _skip_if_unsupported_on_310p(dtype, hidden_in, lora_rank)
    torch.manual_seed(0)
    x = torch.randn([batch_size, hidden_in], dtype=dtype)
    w = torch.randn([num_loras, lora_rank, hidden_in], dtype=dtype)
    if pattern == "contig":
        indices = torch.tensor([(i * num_loras) // batch_size for i in range(batch_size)], dtype=torch.int64)
    else:
        indices = torch.tensor([i % num_loras for i in range(batch_size)], dtype=torch.int64)
    y = torch.zeros([batch_size, lora_rank], dtype=torch.float32)

    x_npu = x.npu()
    w_npu = w.npu()
    indices_npu = indices.npu()
    y_npu = y.npu()

    y_ref = bgmv_shrink_cpu_impl(x, w, indices, y, scaling)
    torch.ops._C_ascend.bgmv_shrink(x_npu, w_npu, indices_npu, y_npu, scaling)

    atol, rtol = tolerances(dtype, hidden_in)
    torch.testing.assert_close(y_npu.cpu(), y_ref, atol=atol, rtol=rtol)
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV direct kernel is registered only in A2/A3/310P builds",
)
@pytest.mark.parametrize("batch_size,scaling", [(8, 0.5), (8, 0.0), (64, 1.0), (64, 0.5), (64, 0.0)])
@torch.inference_mode()
def test_bgmv_shrink_sentinel_and_4d_weight(batch_size: int, scaling: float) -> None:
    torch.manual_seed(1)
    dtype = torch.float16 if IS_310P else torch.bfloat16
    hidden_in = 4096
    lora_rank = 32
    num_loras = 4
    sentinel = 42.5

    x = torch.randn([batch_size, hidden_in], dtype=dtype)
    w = torch.randn([num_loras, 1, lora_rank, hidden_in], dtype=dtype)
    # Mix negative sentinel (-1), out-of-range (>= num_loras), and valid adapter IDs.
    raw_ids = []
    for i in range(batch_size):
        if i % 5 == 0:
            raw_ids.append(-1)
        elif i % 5 == 1:
            raw_ids.append(num_loras + (i % 3))
        else:
            raw_ids.append(i % num_loras)
    indices = torch.tensor(raw_ids, dtype=torch.int64)
    y = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)

    y_ref = bgmv_shrink_cpu_impl(x, w, indices, y, scaling)
    y_npu = y.npu()
    torch.ops._C_ascend.bgmv_shrink(x.npu(), w.npu(), indices.npu(), y_npu, scaling)

    y_out = y_npu.cpu()
    active = (indices >= 0) & (indices < num_loras)
    inactive = ~active
    atol, rtol = tolerances(dtype, hidden_in)
    if active.any():
        torch.testing.assert_close(y_out[active], y_ref[active], atol=atol, rtol=rtol)
    assert torch.equal(y_out[inactive], torch.full_like(y_out[inactive], sentinel))
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV/SGMV direct kernels are registered only in A2/A3/310P builds",
)
@pytest.mark.parametrize(
    "batch_size,num_loras,scaling",
    [
        (4, 1, 0.5),
        (32, 1, 1.0),
        (32, 1, 0.5),
        # T=160 > 128 exercises the Cube block-striped uniform-adapter fast path with all-OOB blocks.
        (160, 2, 0.5),
    ],
)
@torch.inference_mode()
def test_lora_shrink_oob_adapter_id(batch_size: int, num_loras: int, scaling: float) -> None:
    torch.manual_seed(4)
    dtype = torch.float16
    hidden_in = 128
    lora_rank = 8
    sentinel = -13.75

    x = torch.randn([batch_size, hidden_in], dtype=dtype)
    w = torch.randn([num_loras, lora_rank, hidden_in], dtype=dtype)
    # Place exact boundary adapter_id == num_loras alongside valid IDs and uniform OOB blocks.
    if batch_size == 160:
        indices = torch.tensor([num_loras if i < 64 else (i % num_loras) for i in range(batch_size)], dtype=torch.int64)
        seq_len = torch.tensor([64, 48, 48], dtype=torch.int64)
        lora_ids = torch.tensor([num_loras, 0, num_loras + 5], dtype=torch.int64)
    else:
        indices = torch.tensor([num_loras if i % 2 == 1 else 0 for i in range(batch_size)], dtype=torch.int64)
        half = batch_size // 2
        seq_len = torch.tensor([half, batch_size - half], dtype=torch.int64)
        lora_ids = torch.tensor([0, num_loras], dtype=torch.int64)

    y_bgmv = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)
    y_sgmv = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)
    ref_b = bgmv_shrink_cpu_impl(x, w, indices, y_bgmv, scaling)
    ref_s = sgmv_shrink_cpu_impl(x, w, lora_ids, seq_len, y_sgmv, scaling)

    x_npu, w_npu = x.npu(), w.npu()
    yb_npu, ys_npu = y_bgmv.npu(), y_sgmv.npu()
    torch.ops._C_ascend.bgmv_shrink(x_npu, w_npu, indices.npu(), yb_npu, scaling)
    torch.ops._C_ascend.sgmv_shrink(x_npu, w_npu, lora_ids.npu(), seq_len.npu(), ys_npu, scaling)

    atol, rtol = tolerances(dtype, hidden_in)
    yb_out = yb_npu.cpu()
    active_b = (indices >= 0) & (indices < num_loras)
    if active_b.any():
        torch.testing.assert_close(yb_out[active_b], ref_b[active_b], atol=atol, rtol=rtol)
    assert torch.equal(yb_out[~active_b], torch.full_like(yb_out[~active_b], sentinel))

    ys_out = ys_npu.cpu()
    active_s = _sgmv_active_mask(batch_size, num_loras, lora_ids, seq_len)
    if active_s.any():
        torch.testing.assert_close(ys_out[active_s], ref_s[active_s], atol=atol, rtol=rtol)
    assert torch.equal(ys_out[~active_s], torch.full_like(ys_out[~active_s], sentinel))
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="LoRA direct kernels are registered only in A2/A3/310P builds",
)
@torch.inference_mode()
def test_lora_shrink_empty_batch() -> None:
    x = torch.empty([0, 128], dtype=torch.float16, device="npu")
    w = torch.randn([2, 16, 128], dtype=torch.float16, device="npu")
    indices = torch.empty([0], dtype=torch.int64, device="npu")
    seq_len = torch.empty([0], dtype=torch.int64, device="npu")
    y = torch.empty([0, 16], dtype=torch.float32, device="npu")

    torch.ops._C_ascend.bgmv_shrink(x, w, indices, y, 0.5)
    torch.ops._C_ascend.sgmv_shrink(x, w, indices, seq_len, y, 0.5)

    # Also verify empty-batch early return on modified bgmv_expand / sgmv_expand bindings.
    x_exp = torch.empty([0, 16], dtype=torch.float32, device="npu")
    w_exp = torch.randn([2, 128, 16], dtype=torch.float16, device="npu")
    y_exp = torch.empty([0, 128], dtype=torch.float16, device="npu")
    torch.ops._C_ascend.bgmv_expand(x_exp, w_exp, indices, y_exp, 0, 128)
    torch.ops._C_ascend.sgmv_expand(x_exp, w_exp, indices, seq_len, y_exp, 0, 128)

    # Also verify lora_rank == 0 empty no-op across A2, A3, and Atlas 310P.
    x_r0 = torch.randn([4, 128], dtype=torch.float16, device="npu")
    w_r0 = torch.empty([2, 0, 128], dtype=torch.float16, device="npu")
    idx_r0 = torch.zeros([4], dtype=torch.int64, device="npu")
    seq_r0 = torch.tensor([4], dtype=torch.int64, device="npu")
    lid_r0 = torch.tensor([0], dtype=torch.int64, device="npu")
    y_r0 = torch.empty([4, 0], dtype=torch.float32, device="npu")
    torch.ops._C_ascend.bgmv_shrink(x_r0, w_r0, idx_r0, y_r0, 0.5)
    torch.ops._C_ascend.sgmv_shrink(x_r0, w_r0, lid_r0, seq_r0, y_r0, 0.5)

    torch.npu.synchronize()
    assert torch.equal(y.cpu(), torch.empty([0, 16], dtype=torch.float32))
    assert torch.equal(y_exp.cpu(), torch.empty([0, 128], dtype=torch.float16))
    assert torch.equal(y_r0.cpu(), torch.empty([4, 0], dtype=torch.float32))
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="SGMV direct kernel is registered only in A2/A3/310P builds",
)
@pytest.mark.parametrize(
    "batch_size,seq_lens,lora_ids,hidden_in,lora_rank,dtype,scaling",
    [
        (1, [1], [0], 4096, 32, torch.bfloat16, 1.0),
        (128, [0, 17, 0, 23, 35, 53], [0, 1, 2, -1, 1, 1], 4096, 32, torch.float16, 0.5),
        (512, [128, 128, 64, 192], [0, 0, -1, 2], 4096, 64, torch.bfloat16, 1.0),
        (32, [12, 20], [1, 0], 100, 12, torch.bfloat16, 0.25),
        (32, [12, 20], [1, 0], 4096, 9, torch.float16, 0.5),
        (32, [12, 20], [1, 0], 4096, 12, torch.float16, 0.5),
        (64, [16, 16], [0, 1], 4096, 32, torch.bfloat16, 0.5),
        (64, [40, 50], [2, 1], 4096, 32, torch.bfloat16, 1.0),
        (32, [], [], 4096, 32, torch.bfloat16, 0.5),
        (48, [-5, 16, 0, -2, 32], [3, 1, 0, 2, 0], 4096, 32, torch.bfloat16, 0.5),
        # FP16 + aligned negative-length segment skip runs on Atlas 310P as well as A2/A3.
        (16, [-5, 8, 0, -2, 8], [3, 1, 0, 2, 0], 128, 16, torch.float16, 0.5),
        (12, [-3, 5, 7], [2, 0, 1], 100, 12, torch.bfloat16, 0.5),
        # Signed int64 overflow regressions: [1, INT64_MAX] on both AIV (T=2) and Cube+Scale (T=16, scale=0.5).
        (2, [1, (1 << 63) - 1], [0, 1], 128, 8, torch.float16, 1.0),
        (16, [1, (1 << 63) - 1], [0, 1], 128, 8, torch.float16, 0.5),
        # Out-of-range adapter ID (4 with num_loras=4) must preserve sentinel bit-exact.
        (32, [8, 8, 8, 8], [0, 4, -1, 1], 128, 16, torch.float16, 0.5),
    ],
)
@torch.inference_mode()
def test_sgmv_shrink(
    batch_size: int,
    seq_lens: list[int],
    lora_ids: list[int],
    hidden_in: int,
    lora_rank: int,
    dtype: torch.dtype,
    scaling: float,
) -> None:
    _skip_if_unsupported_on_310p(dtype, hidden_in, lora_rank)
    torch.manual_seed(2)
    num_loras = 4
    sentinel = 19.25
    x = torch.randn([batch_size, hidden_in], dtype=dtype)
    w = torch.randn([num_loras, lora_rank, hidden_in], dtype=dtype)
    lora_indices = torch.tensor(lora_ids, dtype=torch.int64)
    seq_len = torch.tensor(seq_lens, dtype=torch.int64)
    y = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)

    y_ref = sgmv_shrink_cpu_impl(x, w, lora_indices, seq_len, y, scaling)
    y_npu = y.npu()
    torch.ops._C_ascend.sgmv_shrink(x.npu(), w.npu(), lora_indices.npu(), seq_len.npu(), y_npu, scaling)

    y_out = y_npu.cpu()
    active = _sgmv_active_mask(batch_size, num_loras, lora_indices, seq_len)
    inactive = ~active
    atol, rtol = tolerances(dtype, hidden_in)
    if active.any():
        torch.testing.assert_close(y_out[active], y_ref[active], atol=atol, rtol=rtol)
    if inactive.any():
        assert torch.equal(y_out[inactive], torch.full_like(y_out[inactive], sentinel))
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Unaligned H=2049 2D-AIV kernel runs on Atlas A2/A3 builds",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_bgmv_shrink_h2049_analytical_cancellation(dtype: torch.dtype) -> None:
    """Verify H=2049 K_TILE=2048+1 tail exactness and FP32 blocked-reduction error contract."""
    batch_size = 4
    hidden_in = 2049
    lora_rank = 8
    num_loras = 2
    scaling = 0.5
    indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64)

    # Part 1: Well-conditioned cancellation [+2^16, -2^16, (t+1)*(r+1)*0.5] at columns [0, 1, 2048].
    # Because 2^16 + tail is exact in FP32 and position-encoded across (tok, adapter, rank),
    # the result must match the closed-form value bit-for-bit.
    x = torch.zeros([batch_size, hidden_in], dtype=dtype)
    w = torch.zeros([num_loras, lora_rank, hidden_in], dtype=dtype)
    x[:, 0] = 256.0
    x[:, 1] = 256.0
    w[:, :, 0] = 256.0
    w[:, :, 1] = -256.0
    for t in range(batch_size):
        x[t, 2048] = float(t + 1)
    for a in range(num_loras):
        for r in range(lora_rank):
            w[a, r, 2048] = float((a + 1) * (r + 1)) * 0.5

    y_npu = torch.zeros([batch_size, lora_rank], dtype=torch.float32, device="npu")
    torch.ops._C_ascend.bgmv_shrink(x.npu(), w.npu(), indices.npu(), y_npu, scaling)
    expected = torch.empty([batch_size, lora_rank], dtype=torch.float32)
    for t in range(batch_size):
        a = int(indices[t].item())
        for r in range(lora_rank):
            expected[t, r] = float((t + 1) * (a + 1) * (r + 1)) * 0.5 * scaling
    torch.testing.assert_close(y_npu.cpu(), expected, atol=0.0, rtol=0.0)

    # Part 2: Catastrophic cancellation [+2^30, -2^30, 1.0] at columns [0, 1, 2048].
    # Per-K-tile PIPE_V reduction cancels +2^30 and -2^30 inside tile 0 before adding tile 1 (+1.0),
    # yielding exact 1.0 * scaling with zero ULP absorption across tiles.
    x_cat = torch.zeros([2, hidden_in], dtype=dtype)
    w_cat = torch.zeros([1, lora_rank, hidden_in], dtype=dtype)
    x_cat[:, 0] = 32768.0
    x_cat[:, 1] = 32768.0
    x_cat[:, 2048] = 1.0
    w_cat[:, :, 0] = 32768.0
    w_cat[:, :, 1] = -32768.0
    w_cat[:, :, 2048] = 1.0
    idx_cat = torch.zeros([2], dtype=torch.int64)
    y_cat_npu = torch.zeros([2, lora_rank], dtype=torch.float32, device="npu")
    torch.ops._C_ascend.bgmv_shrink(x_cat.npu(), w_cat.npu(), idx_cat.npu(), y_cat_npu, scaling)
    torch.testing.assert_close(
        y_cat_npu.cpu(), torch.full([2, lora_rank], scaling, dtype=torch.float32), atol=0.0, rtol=0.0
    )

    # Part 3: Multi-tile cancellation regression (T=1, H=23552, R=8, scale=0.5).
    # Columns 0..1 cancel (+2^30, -2^30) in K-tile 0; columns 2048*j (j=6..11) each contribute +48
    # (sum = 288, scaled = 144.0 exact). Lane-wise accumulation across tiles would absorb all +48 into 2^30.
    h_multi = 23552
    x_m = torch.zeros([1, h_multi], dtype=dtype)
    w_m = torch.zeros([1, lora_rank, h_multi], dtype=dtype)
    x_m[:, 0] = 32768.0
    x_m[:, 1] = 32768.0
    w_m[:, :, 0] = 32768.0
    w_m[:, :, 1] = -32768.0
    for j in range(6, 12):
        x_m[:, 2048 * j] = 48.0
        w_m[:, :, 2048 * j] = 1.0
    idx_m = torch.zeros([1], dtype=torch.int64)
    y_m_npu = torch.zeros([1, lora_rank], dtype=torch.float32, device="npu")
    torch.ops._C_ascend.bgmv_shrink(x_m.npu(), w_m.npu(), idx_m.npu(), y_m_npu, scaling)
    torch.testing.assert_close(
        y_m_npu.cpu(), torch.full([1, lora_rank], 144.0, dtype=torch.float32), atol=0.0, rtol=0.0
    )
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV/SGMV direct kernels are registered only in A2/A3/310P builds",
)
@pytest.mark.parametrize("batch_size,scaling", [(1, 1.0), (64, 1.0), (64, 0.5)])
@torch.inference_mode()
def test_lora_shrink_npu_graph(batch_size: int, scaling: float) -> None:
    torch.manual_seed(3)
    dtype = torch.float16 if IS_310P else torch.bfloat16
    hidden_in = 4096
    lora_rank = 32
    num_loras = 4
    sentinel = 17.5

    x = torch.randn([batch_size, hidden_in], dtype=dtype, device="npu")
    w = torch.randn([num_loras, lora_rank, hidden_in], dtype=dtype, device="npu")
    indices = torch.tensor([i % num_loras for i in range(batch_size)], dtype=torch.int64, device="npu")
    y_bgmv = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32, device="npu")

    if batch_size == 1:
        seq_len = torch.tensor([1, 0, 0], dtype=torch.int64, device="npu")
        lora_ids = torch.tensor([1, -1, 0], dtype=torch.int64, device="npu")
    else:
        seq_len = torch.tensor([20, 24, 20], dtype=torch.int64, device="npu")
        lora_ids = torch.tensor([0, 1, 2], dtype=torch.int64, device="npu")
    y_sgmv = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32, device="npu")

    # Warmup before capture
    torch.ops._C_ascend.bgmv_shrink(x, w, indices, y_bgmv, scaling)
    torch.ops._C_ascend.sgmv_shrink(x, w, lora_ids, seq_len, y_sgmv, scaling)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        torch.ops._C_ascend.bgmv_shrink(x, w, indices, y_bgmv, scaling)
        torch.ops._C_ascend.sgmv_shrink(x, w, lora_ids, seq_len, y_sgmv, scaling)

    # Mutate x, adapter IDs (including -1 and OOB), and segment lengths in place between replays.
    if batch_size == 1:
        replay_configs = [
            ([-1], [1, 0, 0], [-1, 0, 1]),
            ([2], [0, 1, 0], [0, 3, -1]),
        ]
    else:
        replay_configs = [
            (
                [-1 if i % 4 == 0 else (num_loras if i % 7 == 0 else (i + 1) % num_loras) for i in range(batch_size)],
                [16, 16, 16],
                [-1, 2, 0],
            ),
            ([(i + 2) % num_loras if i < 48 else -1 for i in range(batch_size)], [-2, 30, 34], [1, 3, -1]),
        ]

    atol, rtol = tolerances(dtype, hidden_in)
    for new_bgmv_ids, new_seq_lens, new_sgmv_ids in replay_configs:
        x.copy_(torch.randn_like(x))
        indices.copy_(torch.tensor(new_bgmv_ids, dtype=torch.int64, device="npu"))
        seq_len.copy_(torch.tensor(new_seq_lens, dtype=torch.int64, device="npu"))
        lora_ids.copy_(torch.tensor(new_sgmv_ids, dtype=torch.int64, device="npu"))
        y_bgmv.fill_(sentinel)
        y_sgmv.fill_(sentinel)
        graph.replay()
        torch.npu.synchronize()

        y_init = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)
        indices_cpu = indices.cpu()
        lora_ids_cpu = lora_ids.cpu()
        seq_len_cpu = seq_len.cpu()
        ref_b = bgmv_shrink_cpu_impl(x.cpu(), w.cpu(), indices_cpu, y_init, scaling)
        ref_s = sgmv_shrink_cpu_impl(x.cpu(), w.cpu(), lora_ids_cpu, seq_len_cpu, y_init, scaling)

        yb_out = y_bgmv.cpu()
        active_b = (indices_cpu >= 0) & (indices_cpu < num_loras)
        if active_b.any():
            torch.testing.assert_close(yb_out[active_b], ref_b[active_b], atol=atol, rtol=rtol)
        if (~active_b).any():
            assert torch.equal(yb_out[~active_b], torch.full_like(yb_out[~active_b], sentinel))

        ys_out = y_sgmv.cpu()
        active_s = _sgmv_active_mask(batch_size, num_loras, lora_ids_cpu, seq_len_cpu)
        if active_s.any():
            torch.testing.assert_close(ys_out[active_s], ref_s[active_s], atol=atol, rtol=rtol)
        if (~active_s).any():
            assert torch.equal(ys_out[~active_s], torch.full_like(ys_out[~active_s], sentinel))
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="LoRA direct kernels are registered only in A2/A3/310P builds",
)
@torch.inference_mode()
def test_lora_expand_bindings() -> None:
    torch.manual_seed(5)
    dtype = torch.float16 if IS_310P else torch.bfloat16
    batch_size = 8
    lora_rank = 16
    slice_size = 128
    output_full_dim = 256
    slice_offset = 64

    x = torch.randn([batch_size, lora_rank], dtype=torch.float32)
    w = torch.randn([4, slice_size, lora_rank], dtype=dtype)
    indices = torch.tensor([-1, 0, 1, 2, -1, 3, 0, 1], dtype=torch.int64)
    y_bgmv = torch.randn([batch_size, output_full_dim], dtype=dtype)
    y_sgmv = y_bgmv.clone()
    seq_len = torch.tensor([3, 2, 3], dtype=torch.int64)
    lora_ids = torch.tensor([0, -1, 2], dtype=torch.int64)

    ref_b = bgmv_expand_cpu_impl(x, w, indices, y_bgmv, slice_offset, slice_size)
    ref_s = sgmv_expand_cpu_impl(x, w, lora_ids, seq_len, y_sgmv, slice_offset, slice_size)

    yb_npu, ys_npu = y_bgmv.npu(), y_sgmv.npu()
    x_npu, w_npu = x.npu(), w.npu()
    torch.ops._C_ascend.bgmv_expand(x_npu, w_npu, indices.npu(), yb_npu, slice_offset, slice_size)
    torch.ops._C_ascend.sgmv_expand(x_npu, w_npu, lora_ids.npu(), seq_len.npu(), ys_npu, slice_offset, slice_size)

    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(yb_npu.cpu(), ref_b, atol=atol, rtol=1e-2)
    torch.testing.assert_close(ys_npu.cpu(), ref_s, atol=atol, rtol=1e-2)
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="LoRA direct kernels are registered only in A2/A3/310P builds",
)
@torch.inference_mode()
def test_lora_shrink_storage_overlap_rejected() -> None:
    """Reject aliased output vs input/metadata storage while allowing disjoint slices of one buffer."""
    x = torch.ones([16, 128], dtype=torch.float16, device="npu")
    w = torch.ones([1, 8, 128], dtype=torch.float16, device="npu")
    y = torch.zeros([16, 8], dtype=torch.float32, device="npu")
    # Overlap y with indices (exact B5 reproducer: Cube writes 128.0 into indices before Scale reads it).
    aliased_indices = y.view(torch.int64).flatten()[:16]
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops._C_ascend.bgmv_shrink(x, w, aliased_indices, y, 0.5)

    # SGMV overlap with lora_indices and seq_len
    aliased_lids = y.view(torch.int64).flatten()[:2]
    seq_len = torch.tensor([8, 8], dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops._C_ascend.sgmv_shrink(x, w, aliased_lids, seq_len, y, 0.5)
    lids = torch.tensor([0, 0], dtype=torch.int64, device="npu")
    aliased_seq = y.view(torch.int64).flatten()[:2]
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops._C_ascend.sgmv_shrink(x, w, lids, aliased_seq, y, 0.5)

    # Overlap y with x storage
    shared_xy = torch.zeros([2048], dtype=torch.float16, device="npu")
    x_overlap = shared_xy.view(16, 128)
    y_overlap = shared_xy[:256].view(torch.float32).view(16, 8)
    valid_indices = torch.zeros([16], dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops._C_ascend.bgmv_shrink(x_overlap, w, valid_indices, y_overlap, 0.5)

    # Shifted-offset partial alias involving weight (distinct base pointers, overlapping byte intervals)
    shared_yw = torch.zeros([1024], dtype=torch.float32, device="npu")
    y_partial = shared_yw[:128].view(16, 8)
    w_partial = shared_yw[64 : 64 + 512].view(torch.float16).view(1, 8, 128)
    assert y_partial.data_ptr() != w_partial.data_ptr()
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops._C_ascend.bgmv_shrink(x, w_partial, valid_indices, y_partial, 0.5)
    with pytest.raises(RuntimeError, match="must not overlap"):
        torch.ops._C_ascend.sgmv_shrink(x, w_partial, lids, seq_len, y_partial, 0.5)

    # Disjoint slices of one shared storage buffer must be accepted and produce exact results.
    arena = torch.zeros([256], dtype=torch.int64, device="npu")
    y_slice = arena[:64].view(torch.float32).view(16, 8)
    idx_slice = arena[64:80]
    torch.ops._C_ascend.bgmv_shrink(x, w, idx_slice, y_slice, 0.5)
    torch.testing.assert_close(y_slice.cpu(), torch.full([16, 8], 64.0, dtype=torch.float32), atol=1e-3, rtol=1e-3)
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="LoRA direct kernels are registered only in A2/A3/310P builds",
)
@torch.inference_mode()
def test_lora_ops_u32_dim_bounds() -> None:
    """Verify zero-byte empty-batch boundaries reject dimensions and expand slices exceeding uint32_t."""
    x_wide = torch.empty([0, 1 << 32], dtype=torch.float16, device="npu")
    w_wide = torch.empty([0, 16, 1 << 32], dtype=torch.float16, device="npu")
    y_empty = torch.empty([0, 16], dtype=torch.float32, device="npu")
    idx_empty = torch.empty([0], dtype=torch.int64, device="npu")
    seq_empty = torch.empty([0], dtype=torch.int64, device="npu")

    with pytest.raises(RuntimeError, match="hidden_in must fit in uint32_t"):
        torch.ops._C_ascend.bgmv_shrink(x_wide, w_wide, idx_empty, y_empty, 1.0)
    with pytest.raises(RuntimeError, match="hidden_in must fit in uint32_t"):
        torch.ops._C_ascend.sgmv_shrink(x_wide, w_wide, idx_empty, seq_empty, y_empty, 1.0)

    x_exp = torch.empty([0, 16], dtype=torch.float32, device="npu")
    w_exp = torch.empty([0, 16, 16], dtype=torch.float16, device="npu")
    y_exp = torch.empty([0, 128], dtype=torch.float16, device="npu")
    y_exp_wide = torch.empty([0, 1 << 32], dtype=torch.float16, device="npu")
    int64_max = (1 << 63) - 1

    with pytest.raises(RuntimeError, match="slice_offset must fit in uint32_t"):
        torch.ops._C_ascend.bgmv_expand(x_exp, w_exp, idx_empty, y_exp, int64_max, 16)
    with pytest.raises(RuntimeError, match="slice_offset must fit in uint32_t"):
        torch.ops._C_ascend.sgmv_expand(x_exp, w_exp, idx_empty, seq_empty, y_exp, int64_max, 16)
    with pytest.raises(RuntimeError, match="slice_offset must fit in uint32_t"):
        torch.ops._C_ascend.bgmv_expand(x_exp, w_exp, idx_empty, y_exp, 1 << 32, 16)
    with pytest.raises(RuntimeError, match="slice_offset must fit in uint32_t"):
        torch.ops._C_ascend.sgmv_expand(x_exp, w_exp, idx_empty, seq_empty, y_exp, 1 << 32, 16)
    with pytest.raises(RuntimeError, match="slice_size must fit in uint32_t"):
        torch.ops._C_ascend.bgmv_expand(x_exp, w_exp, idx_empty, y_exp, 0, 1 << 32)
    with pytest.raises(RuntimeError, match="slice_size must fit in uint32_t"):
        torch.ops._C_ascend.sgmv_expand(x_exp, w_exp, idx_empty, seq_empty, y_exp, 0, 1 << 32)
    with pytest.raises(RuntimeError, match="output_full_dim must fit in uint32_t"):
        torch.ops._C_ascend.bgmv_expand(x_exp, w_exp, idx_empty, y_exp_wide, 0, 16)
    with pytest.raises(RuntimeError, match="output_full_dim must fit in uint32_t"):
        torch.ops._C_ascend.sgmv_expand(x_exp, w_exp, idx_empty, seq_empty, y_exp_wide, 0, 16)
    cleanup_npu()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="LoRA direct kernels are registered only in A2/A3/310P builds",
)
@torch.inference_mode()
def test_lora_shrink_invalid_inputs() -> None:
    x = torch.randn([4, 128], dtype=torch.float16, device="npu")
    w = torch.randn([2, 16, 128], dtype=torch.float16, device="npu")
    indices = torch.zeros([4], dtype=torch.int64, device="npu")
    seq_len = torch.tensor([4], dtype=torch.int64, device="npu")
    lora_ids = torch.tensor([0], dtype=torch.int64, device="npu")
    y = torch.zeros([4, 16], dtype=torch.float32, device="npu")

    # Prepare all invalid inputs outside pytest.raises so conversion/allocation cannot satisfy the assertion.
    x_fp32 = x.float()
    w_fp32 = w.float()
    y_fp16 = y.half()
    idx_i32 = indices.int()
    seq_i32 = seq_len.int()
    x_nc = torch.randn([128, 4], dtype=torch.float16, device="npu").transpose(0, 1)
    idx_cpu = indices.cpu()
    seq_cpu = seq_len.cpu()
    w_bad_4d = torch.randn([2, 2, 16, 128], dtype=torch.float16, device="npu")
    w_bad_inner = torch.randn([2, 16, 64], dtype=torch.float16, device="npu")

    dtype_msg = "Atlas 310P only supports float16" if IS_310P else "only support half and bf16"
    with pytest.raises(RuntimeError, match=dtype_msg):
        torch.ops._C_ascend.bgmv_shrink(x_fp32, w_fp32, indices, y, 1.0)
    with pytest.raises(RuntimeError, match="weight dtype must match x dtype"):
        torch.ops._C_ascend.bgmv_shrink(x, w_fp32, indices, y, 1.0)
    with pytest.raises(RuntimeError, match="y must be float32"):
        torch.ops._C_ascend.bgmv_shrink(x, w, indices, y_fp16, 1.0)
    with pytest.raises(RuntimeError, match="indices must be int64"):
        torch.ops._C_ascend.bgmv_shrink(x, w, idx_i32, y, 1.0)
    with pytest.raises(RuntimeError, match="lora_indices and seq_len must be int64"):
        torch.ops._C_ascend.sgmv_shrink(x, w, lora_ids, seq_i32, y, 1.0)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        torch.ops._C_ascend.bgmv_shrink(x_nc, w, indices, y, 1.0)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        torch.ops._C_ascend.sgmv_shrink(x_nc, w, lora_ids, seq_len, y, 1.0)
    with pytest.raises(RuntimeError, match="must be on the same device"):
        torch.ops._C_ascend.bgmv_shrink(x, w, idx_cpu, y, 1.0)
    with pytest.raises(RuntimeError, match="must be on the same device"):
        torch.ops._C_ascend.sgmv_shrink(x, w, lora_ids, seq_cpu, y, 1.0)
    with pytest.raises(RuntimeError, match="weight should be"):
        torch.ops._C_ascend.bgmv_shrink(x, w_bad_4d, indices, y, 1.0)
    with pytest.raises(RuntimeError, match="weight inner dimensions must match"):
        torch.ops._C_ascend.sgmv_shrink(x, w_bad_inner, lora_ids, seq_len, y, 1.0)

    # Expand weight/y dtype mismatch (also closes BF16 weight + FP16 y bypass on Atlas 310P).
    x_exp_mm = torch.randn([4, 16], dtype=torch.float32, device="npu")
    w_exp_bf16_mm = torch.randn([2, 128, 16], dtype=torch.float16, device="npu").view(torch.bfloat16)
    y_exp_fp16_mm = torch.zeros([4, 128], dtype=torch.float16, device="npu")
    with pytest.raises(RuntimeError, match="weight dtype must match y dtype"):
        torch.ops._C_ascend.bgmv_expand(x_exp_mm, w_exp_bf16_mm, indices, y_exp_fp16_mm, 0, 128)
    with pytest.raises(RuntimeError, match="weight dtype must match y dtype"):
        torch.ops._C_ascend.sgmv_expand(x_exp_mm, w_exp_bf16_mm, lora_ids, seq_len, y_exp_fp16_mm, 0, 128)

    if IS_310P:
        # Use zero-kernel metadata views so BF16 tensor creation cannot fail before op dispatch on Atlas 310P.
        x_bf16 = x.view(torch.bfloat16)
        w_bf16 = w.view(torch.bfloat16)
        x_exp = torch.randn([4, 16], dtype=torch.float32, device="npu")
        w_exp_bf16 = torch.randn([2, 128, 16], dtype=torch.float16, device="npu").view(torch.bfloat16)
        y_exp_bf16 = torch.zeros([4, 128], dtype=torch.float16, device="npu").view(torch.bfloat16)
        w_r9 = torch.randn([2, 9, 128], dtype=torch.float16, device="npu")
        y_r9 = torch.zeros([4, 9], dtype=torch.float32, device="npu")
        x_h256 = torch.randn([4, 256], dtype=torch.float16, device="npu")
        w_r136 = torch.randn([2, 136, 256], dtype=torch.float16, device="npu")
        y_r136 = torch.zeros([4, 136], dtype=torch.float32, device="npu")
        x_h100 = torch.randn([4, 100], dtype=torch.float16, device="npu")
        w_h100 = torch.randn([2, 16, 100], dtype=torch.float16, device="npu")

        with pytest.raises(RuntimeError, match="Atlas 310P only supports float16"):
            torch.ops._C_ascend.bgmv_shrink(x_bf16, w_bf16, indices, y, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P only supports float16"):
            torch.ops._C_ascend.sgmv_shrink(x_bf16, w_bf16, lora_ids, seq_len, y, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P only supports float16"):
            torch.ops._C_ascend.bgmv_expand(x_exp, w_exp_bf16, indices, y_exp_bf16, 0, 128)
        with pytest.raises(RuntimeError, match="Atlas 310P only supports float16"):
            torch.ops._C_ascend.sgmv_expand(x_exp, w_exp_bf16, lora_ids, seq_len, y_exp_bf16, 0, 128)
        with pytest.raises(RuntimeError, match="Atlas 310P requires lora_rank"):
            torch.ops._C_ascend.bgmv_shrink(x, w_r9, indices, y_r9, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P requires lora_rank"):
            torch.ops._C_ascend.sgmv_shrink(x, w_r9, lora_ids, seq_len, y_r9, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P requires lora_rank"):
            torch.ops._C_ascend.bgmv_shrink(x_h256, w_r136, indices, y_r136, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P requires lora_rank"):
            torch.ops._C_ascend.sgmv_shrink(x_h256, w_r136, lora_ids, seq_len, y_r136, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P requires hidden_in"):
            torch.ops._C_ascend.bgmv_shrink(x_h100, w_h100, indices, y, 1.0)
        with pytest.raises(RuntimeError, match="Atlas 310P requires hidden_in"):
            torch.ops._C_ascend.sgmv_shrink(x_h100, w_h100, lora_ids, seq_len, y, 1.0)
    cleanup_npu()
