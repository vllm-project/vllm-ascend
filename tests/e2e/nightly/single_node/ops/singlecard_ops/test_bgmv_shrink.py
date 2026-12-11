import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3


def _tolerances(dtype: torch.dtype, hidden_in: int) -> tuple[float, float]:
    # Wide BF16/FP16 K-reductions accumulate ~1e-3 FP32 summation-order delta vs CPU matmul.
    if dtype == torch.bfloat16 and hidden_in > 4096:
        return 5e-3, DEFAULT_RTOL
    if hidden_in >= 4096:
        return 2e-3, DEFAULT_RTOL
    return DEFAULT_ATOL, DEFAULT_RTOL


def bgmv_shrink_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    y: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    w_3d = w.squeeze(1) if w.dim() == 4 else w
    out = y.clone()
    valid = indices >= 0
    if valid.any():
        x_v = x[valid].to(torch.float32)
        w_v = w_3d[indices[valid]].transpose(-1, -2).to(torch.float32)
        z = torch.bmm(x_v.unsqueeze(1), w_v).squeeze(1)
        out[valid] = z * scaling
    return out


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
    offset = 0
    num_segs = min(lora_indices.numel(), seq_len.numel())
    for i in range(num_segs):
        seg_len = int(seq_len[i].item())
        lid = int(lora_indices[i].item())
        if seg_len <= 0:
            continue
        end = min(offset + seg_len, x.size(0))
        if lid >= 0 and offset < end:
            x_seg = x[offset:end].to(torch.float32)
            w_seg = w_3d[lid].transpose(-1, -2).to(torch.float32)
            out[offset:end] = torch.matmul(x_seg, w_seg) * scaling
        offset = end
        if offset >= x.size(0):
            break
    return out


def _cleanup_npu() -> None:
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="BGMV is registered only in A2/A3 builds",
)
@pytest.mark.parametrize(
    "batch_size,hidden_in,lora_rank,num_loras,dtype,scaling,pattern",
    [
        (1, 128, 16, 4, torch.float16, 0.5, "contig"),
        (1, 14336, 64, 4, torch.bfloat16, 1.0, "contig"),
        (8, 4096, 32, 4, torch.bfloat16, 0.5, "interleaved"),
        (41, 4096, 32, 4, torch.bfloat16, 1.0, "interleaved"),
        (128, 4096, 64, 4, torch.float16, 0.5, "interleaved"),
        (512, 4096, 64, 4, torch.bfloat16, 1.0, "contig"),
        (32, 100, 12, 4, torch.bfloat16, 0.25, "interleaved"),
        (128, 100, 16, 4, torch.bfloat16, 0.5, "interleaved"),
        (32, 4096, 9, 4, torch.bfloat16, 0.5, "interleaved"),
        (32, 4096, 12, 4, torch.float16, 1.0, "interleaved"),
        (32, 4096, 12, 4, torch.float16, 0.5, "interleaved"),
        (16, 4096, 128, 4, torch.bfloat16, 1.0, "contig"),
        (256, 4096, 32, 256, torch.bfloat16, 1.0, "interleaved"),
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

    atol, rtol = _tolerances(dtype, hidden_in)
    torch.testing.assert_close(y_npu.cpu(), y_ref, atol=atol, rtol=rtol)
    _cleanup_npu()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="BGMV is registered only in A2/A3 builds",
)
@pytest.mark.parametrize("batch_size,scaling", [(8, 0.5), (8, 0.0), (64, 1.0), (64, 0.5), (64, 0.0)])
@torch.inference_mode()
def test_bgmv_shrink_sentinel_and_4d_weight(batch_size: int, scaling: float) -> None:
    torch.manual_seed(1)
    hidden_in = 4096
    lora_rank = 32
    sentinel = 42.5

    x = torch.randn([batch_size, hidden_in], dtype=torch.bfloat16)
    w = torch.randn([4, 1, lora_rank, hidden_in], dtype=torch.bfloat16)
    indices = torch.tensor([-1 if i % 3 == 0 else (i % 4) for i in range(batch_size)], dtype=torch.int64)
    y = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)

    y_ref = bgmv_shrink_cpu_impl(x, w, indices, y, scaling)
    y_npu = y.npu()
    torch.ops._C_ascend.bgmv_shrink(x.npu(), w.npu(), indices.npu(), y_npu, scaling)

    y_out = y_npu.cpu()
    atol, rtol = _tolerances(torch.bfloat16, hidden_in)
    torch.testing.assert_close(y_out, y_ref, atol=atol, rtol=rtol)
    inactive = indices < 0
    assert torch.equal(y_out[inactive], torch.full_like(y_out[inactive], sentinel))
    _cleanup_npu()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="BGMV is registered only in A2/A3 builds",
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
    torch.npu.synchronize()
    _cleanup_npu()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="SGMV is registered only in A2/A3 builds",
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
        (12, [-3, 5, 7], [2, 0, 1], 100, 12, torch.bfloat16, 0.5),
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
    torch.manual_seed(2)
    sentinel = 19.25
    x = torch.randn([batch_size, hidden_in], dtype=dtype)
    w = torch.randn([4, lora_rank, hidden_in], dtype=dtype)
    lora_indices = torch.tensor(lora_ids, dtype=torch.int64)
    seq_len = torch.tensor(seq_lens, dtype=torch.int64)
    y = torch.full([batch_size, lora_rank], sentinel, dtype=torch.float32)

    y_ref = sgmv_shrink_cpu_impl(x, w, lora_indices, seq_len, y, scaling)
    y_npu = y.npu()
    torch.ops._C_ascend.sgmv_shrink(x.npu(), w.npu(), lora_indices.npu(), seq_len.npu(), y_npu, scaling)

    atol, rtol = _tolerances(dtype, hidden_in)
    torch.testing.assert_close(y_npu.cpu(), y_ref, atol=atol, rtol=rtol)
    _cleanup_npu()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="BGMV/SGMV is registered only in A2/A3 builds",
)
@pytest.mark.parametrize("batch_size,scaling", [(1, 1.0), (64, 1.0), (64, 0.5)])
@torch.inference_mode()
def test_lora_shrink_npu_graph(batch_size: int, scaling: float) -> None:
    torch.manual_seed(3)
    hidden_in = 4096
    lora_rank = 32
    x = torch.randn([batch_size, hidden_in], dtype=torch.bfloat16, device="npu")
    w = torch.randn([4, lora_rank, hidden_in], dtype=torch.bfloat16, device="npu")
    indices = torch.tensor([i % 4 for i in range(batch_size)], dtype=torch.int64, device="npu")
    y_bgmv = torch.zeros([batch_size, lora_rank], dtype=torch.float32, device="npu")

    seq_len = torch.tensor([batch_size], dtype=torch.int64, device="npu")
    lora_ids = torch.tensor([1], dtype=torch.int64, device="npu")
    y_sgmv = torch.zeros([batch_size, lora_rank], dtype=torch.float32, device="npu")

    # Warmup before capture
    torch.ops._C_ascend.bgmv_shrink(x, w, indices, y_bgmv, scaling)
    torch.ops._C_ascend.sgmv_shrink(x, w, lora_ids, seq_len, y_sgmv, scaling)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        torch.ops._C_ascend.bgmv_shrink(x, w, indices, y_bgmv, scaling)
        torch.ops._C_ascend.sgmv_shrink(x, w, lora_ids, seq_len, y_sgmv, scaling)

    atol, rtol = _tolerances(torch.bfloat16, hidden_in)
    for _ in range(2):
        x.copy_(torch.randn_like(x))
        y_bgmv.zero_()
        y_sgmv.zero_()
        graph.replay()
        torch.npu.synchronize()

        ref_b = bgmv_shrink_cpu_impl(x.cpu(), w.cpu(), indices.cpu(), torch.zeros_like(y_bgmv.cpu()), scaling)
        ref_s = sgmv_shrink_cpu_impl(
            x.cpu(), w.cpu(), lora_ids.cpu(), seq_len.cpu(), torch.zeros_like(y_sgmv.cpu()), scaling
        )
        torch.testing.assert_close(y_bgmv.cpu(), ref_b, atol=atol, rtol=rtol)
        torch.testing.assert_close(y_sgmv.cpu(), ref_s, atol=atol, rtol=rtol)
    _cleanup_npu()
