import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="These tests cover the A2/A3/A5 native LoRA kernels",
)


def bgmv_expand_cpu_impl(
    x: torch.Tensor, w: torch.Tensor, indices: torch.Tensor, y: torch.tensor, slice_offset: int, slice_size: int
) -> torch.Tensor:
    W = w[indices, :, :].transpose(-1, -2).to(torch.float32)
    z = torch.bmm(x.unsqueeze(1).to(torch.float32), W).squeeze()
    y[:, slice_offset : slice_offset + slice_size] += z
    return y


@torch.inference_mode()
def test_bgmv_expand():
    B = 1
    x = torch.randn([B, 16], dtype=torch.float)
    w = torch.randn([64, 128, 16], dtype=torch.float16)
    indices = torch.zeros([B], dtype=torch.int64)
    y = torch.randn([B, 128 * 3], dtype=torch.float16)

    x_npu = x.npu()
    w_npu = w.npu()
    indices_npu = indices.npu()
    y_npu = y.npu()

    y_out = bgmv_expand_cpu_impl(x, w, indices, y, 0, 128)
    torch.ops._C_ascend.bgmv_expand(x_npu, w_npu, indices_npu, y_npu, 0, 128)

    # Compare the results.
    torch.testing.assert_close(y_npu.cpu(), y_out.cpu(), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.parametrize("segmented", [False, True], ids=["bgmv", "sgmv"])
@pytest.mark.parametrize("width,dtype", [(1, torch.float16), (17, torch.bfloat16)])
@torch.inference_mode()
def test_lora_strided_shrink_and_unaligned_expand(segmented, width, dtype):
    # Split on device so the second token starts 35 elements after the first.
    packed = torch.zeros((3, 35), dtype=dtype)
    packed[:, -2] = torch.tensor([1, 2, 3], dtype=dtype)
    x = packed.npu().split([1, 33, 1], dim=1)[1]
    a = torch.ones((1, 16, 33), dtype=dtype, device="npu")
    b = torch.ones((1, width, 16), dtype=dtype, device="npu")
    tmp = torch.zeros((3, 16), dtype=torch.float32, device="npu")
    y = torch.full((3, width + 4), 7, dtype=dtype, device="npu")

    if segmented:
        ids = torch.tensor([0, -1], device="npu")
        lengths = torch.tensor([2, 1], device="npu")
        torch.ops._C_ascend.sgmv_shrink(x, a, ids, lengths, tmp, 0.5)
        torch.ops._C_ascend.sgmv_expand(tmp, b, ids, lengths, y, 1, width)
    else:
        ids = torch.tensor([0, 0, -1], device="npu")
        torch.ops._C_ascend.bgmv_shrink(x, a, ids, tmp, 0.5)
        torch.ops._C_ascend.bgmv_expand(tmp, b, ids, y, 1, width)

    # Each active token adds 16 * 0.5 * its last input value. Check both
    # neighbors of the slice and the entire inactive row as well.
    expected = torch.full((3, width + 4), 7, dtype=dtype)
    expected[0, 1 : 1 + width] += 8
    expected[1, 1 : 1 + width] += 16
    torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fp32_logits", [False, True])
@torch.inference_mode()
def test_lora_padded_logits(dtype, fp32_logits):
    import vllm_ascend.ops  # noqa: F401 - initialize operators before the device adaptor
    from vllm_ascend.lora import lora_ops
    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU

    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._use_torch_ops = False
    wrapper.ascend_device_type = get_ascend_device_type()
    wrapper._sampler_indices = torch.tensor([0, 1, -1], device="npu")
    wrapper.bgmv_shrink = lora_ops.bgmv_shrink
    wrapper.bgmv_expand = lora_ops.bgmv_expand
    wrapper.bgmv_expand_slice = lora_ops.bgmv_expand_slice

    # Two slots catch a wrong B stride even if the first slot looks correct.
    x = torch.ones((3, 128), dtype=dtype, device="npu")
    a = torch.zeros((2, 1, 8, 128), dtype=dtype)
    a[:, 0, 0, 0] = 1
    b = torch.ones((2, 1, 65, 8), dtype=dtype)
    b[1] *= 2
    b[:, 0, -1, 0] += 1
    logits = torch.full((3, 128), 7, dtype=torch.float32 if fp32_logits else dtype)
    logits[:, 65:] = -9
    y = logits.npu()
    wrapper.add_lora_logits(y, x, a.npu(), b.npu(), 1.0)

    logits[0, :65] += 1
    logits[1, :65] += 2
    logits[:2, 64] += 1
    torch.testing.assert_close(y.cpu(), logits, rtol=0, atol=0)


@pytest.mark.parametrize("segmented", [False, True], ids=["bgmv", "sgmv"])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_expand_classifier_precision(segmented, weight_dtype, output_dtype):
    # Rounding the delta before adding it to the base would change the winning class.
    x = torch.tensor([[8.0, 2**-9] + [0.0] * 6] * 3, dtype=torch.float32, device="npu")
    b = torch.zeros((1, 2, 8), dtype=weight_dtype)
    b[0, 0, :2] = 1
    base = torch.tensor([[5.0, -8.0, 2**-10, -7.0]] * 3, dtype=output_dtype)
    y = base.npu()
    if segmented:
        ids = torch.tensor([0, -1], device="npu")
        lengths = torch.tensor([2, 1], device="npu")
        torch.ops._C_ascend.sgmv_expand(x, b.npu(), ids, lengths, y, 1, 2)
    else:
        ids = torch.tensor([0, 0, -1], device="npu")
        torch.ops._C_ascend.bgmv_expand(x, b.npu(), ids, y, 1, 2)

    base[:2, 1] = 2**-9
    torch.testing.assert_close(y.cpu(), base, rtol=0, atol=0)
