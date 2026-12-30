# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.parametrize(
    "schema",
    [
        [(2, "bfloat16"), (64, "int8"), (8, "int4"), (8, "int4"), (1024, "int4")],
        # Qwen3-30B-A3B, TP2, 16x keys.
        [(2, "bfloat16"), (64, "int8")]
        + [(16, "int4")] * 2
        + [(64, "int4")] * 4
        + [(256, "int4")] * 2
        + [(1024, "int4")] * 2,
    ],
)
def test_fused_codec_matches_native_on_partial_batches(schema):
    from vllm.triton_utils import HAS_TRITON

    from vllm_ascend.kvtc.quant_layout import build_quant_layout
    from vllm_ascend.kvtc.quantization import QuantCodec, allocate_quant_buffers, buffer_prefix

    if not HAS_TRITON:
        pytest.skip("Optional Triton backend unavailable")
    if get_ascend_device_type() != AscendDeviceType.A2:
        pytest.skip("KVTC targets Ascend 910B")
    layout = build_quant_layout(schema, block_size=128, basis_rank=12288)
    ref = QuantCodec(layout, "npu:0")
    codec = QuantCodec(layout, "npu:0")
    codec.initialize_fused()
    assert codec._fused is not None

    x = torch.randn(4, 128, layout.gemm_dim, dtype=torch.bfloat16)
    x[:, 0] = 0
    x[:, 1] = -3.5
    x[:, 2] = 1.0
    for group in layout.groups:
        x[:, 2, group.start] = 1.0078125
    x = x.npu()
    staging = allocate_quant_buffers(layout, 4, device=x.device)
    latent = torch.full_like(x, 123)
    for n in (3, 1):
        for tensor in staging.values():
            tensor.fill_(42)
        latent.fill_(123)
        expected = ref.quantize(x[:n])
        actual = codec.quantize(x[:n], out=buffer_prefix(staging, n))
        for name, tensor in staging.items():
            assert torch.equal(tensor[:n].cpu().view(torch.uint8), expected[name].cpu().view(torch.uint8))
            assert (tensor[n:].cpu() == 42).all()
        decoded = codec.dequantize(actual, out=latent[:n])
        assert torch.equal(decoded.cpu(), ref.dequantize(expected).cpu())
        assert (latent[n:].cpu() == 123).all()

    # Every signed nibble in both positions, including words with bit 31 set.
    wire = actual["int4"]
    pattern = torch.arange(256, dtype=torch.uint8).repeat(wire.numel() * 4 // 256)
    wire.view(torch.uint8).flatten().copy_(pattern)
    assert torch.equal(codec.dequantize(actual).cpu(), ref.dequantize(actual).cpu())
