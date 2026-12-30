import pytest
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


@pytest.fixture(scope="module")
def ops():
    if get_ascend_device_type() != AscendDeviceType.A2:
        pytest.skip("KVTC native operators are built for Ascend 910B")
    assert enable_custom_op()
    return torch.ops._C_ascend


@pytest.mark.parametrize(("block_size", "num_layers"), [(16, 2), (128, 16)])
@pytest.mark.parametrize("with_rope", [False, True], ids=["plain", "rope"])
def test_kvtc_prepare_and_restore(ops, block_size, num_layers, with_rope):
    num_blocks, num_heads = 5, 2
    head_size = 32 if with_rope else 24
    shape = (num_blocks, block_size, num_heads, head_size)
    generator = torch.Generator().manual_seed(42)
    caches = [torch.randint(-32, 32, shape, generator=generator).to(torch.bfloat16) for _ in range(num_layers)]
    device_caches = [cache.npu() for cache in caches]
    source_ids = torch.tensor([4, 0, 3, 2])
    destination_ids = torch.tensor([2, 1, 4, 0])
    destination = [torch.zeros_like(cache) for cache in device_caches]

    expected = torch.stack([cache[source_ids] for cache in caches], dim=2)
    flat_shape = (len(source_ids) * block_size, num_layers * num_heads * head_size)
    if with_rope:
        starts = torch.tensor([0, 5, 9, 15])
        phase = torch.arange(int(starts.max()) + block_size) % 4
        cos = torch.tensor([1.0, 0.0, -1.0, 0.0])[phase]
        sin = torch.tensor([0.0, 1.0, 0.0, -1.0])[phase]
        table = torch.stack((cos, sin), dim=-1).repeat_interleave(head_size // 2, dim=-1)
        inverse = torch.stack((cos, -sin), dim=-1).repeat_interleave(head_size // 2, dim=-1)
        positions = starts[:, None] + torch.arange(block_size)
        c, s = cos[positions][..., None, None, None], -sin[positions][..., None, None, None]
        first, second = expected.float().chunk(2, dim=-1)
        expected = torch.cat((first * c - second * s, second * c + first * s), dim=-1).to(torch.bfloat16)
        prepared = ops.kvtc_prepare_rope(device_caches, source_ids.npu(), starts.npu(), inverse.npu())
        status = ops.kvtc_restore_rope(prepared, destination_ids.npu(), starts.npu(), table.npu(), destination)
    else:
        prepared = ops.kvtc_prepare(device_caches, source_ids.npu())
        status = ops.kvtc_restore(prepared, destination_ids.npu(), destination)

    torch.testing.assert_close(prepared.cpu(), expected.reshape(flat_shape), rtol=0, atol=0)
    assert status.cpu().tolist() == [0]
    for source, restored in zip(caches, destination):
        expected_cache = torch.zeros_like(source)
        expected_cache[destination_ids] = source[source_ids]
        torch.testing.assert_close(restored.cpu(), expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["meta", "npu"])
@pytest.mark.parametrize(
    ("num_heads", "head_size", "with_rope", "message"),
    [
        (1, 24, False, "32-byte aligned"),
        (2, 24, True, "divisible by 16"),
        (1, 144, True, "head size must be <=128"),
        (0, 32, False, "cache dimensions must be positive"),
    ],
)
def test_kvtc_rejects_invalid_cache_shape(ops, device, num_heads, head_size, with_rope, message):
    cache = torch.empty(3, 16, num_heads, head_size, device=device, dtype=torch.bfloat16)
    block_ids = torch.zeros(1, device=device, dtype=torch.int64)
    reconstructed = torch.empty(16, num_heads * head_size, device=device, dtype=torch.bfloat16)

    if with_rope:
        starts = torch.zeros_like(block_ids)
        table = torch.empty(16, head_size, device=device, dtype=torch.float32)
        with pytest.raises(RuntimeError, match=message):
            ops.kvtc_prepare_rope([cache], block_ids, starts, table)
        with pytest.raises(RuntimeError, match=message):
            ops.kvtc_restore_rope(reconstructed, block_ids, starts, table, [cache])
    else:
        with pytest.raises(RuntimeError, match=message):
            ops.kvtc_prepare([cache], block_ids)
        with pytest.raises(RuntimeError, match=message):
            ops.kvtc_restore(reconstructed, block_ids, [cache])


@pytest.mark.parametrize("device", ["meta", "npu"])
def test_kvtc_rejects_empty_block_ids(ops, device):
    cache = torch.empty(3, 16, 2, 32, device=device, dtype=torch.bfloat16)
    block_ids = torch.empty(0, device=device, dtype=torch.int64)
    reconstructed = torch.empty(0, 64, device=device, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="block_ids must not be empty"):
        ops.kvtc_prepare([cache], block_ids)
    with pytest.raises(RuntimeError, match="block_ids must not be empty"):
        ops.kvtc_restore(reconstructed, block_ids, [cache])


def test_kvtc_fake_tensor_shapes(ops):
    with FakeTensorMode():
        caches = [torch.empty(3, 16, 2, 24, dtype=torch.bfloat16) for _ in range(2)]
        block_ids = torch.empty(2, dtype=torch.int64)
        prepared = ops.kvtc_prepare(caches, block_ids)
        status = ops.kvtc_restore(prepared, block_ids, caches)

    assert prepared.shape == (32, 96) and prepared.dtype == torch.bfloat16
    assert status.shape == (1,) and status.dtype == torch.int32


@pytest.mark.parametrize("with_rope", [False, True])
def test_projection_into_staging(ops, with_rope):
    from vllm_ascend.kvtc.kvtc_ops import kvtc_compress, kvtc_compress_rope

    caches = [torch.randn(5, 16, 2, 32, dtype=torch.bfloat16).npu() for _ in range(2)]
    ids = torch.tensor([3, 1, 4]).npu()
    proj = torch.randn(128, 48, dtype=torch.bfloat16).npu()
    bias = torch.randn(48, dtype=torch.bfloat16).npu()
    staging = torch.zeros(4, 16, 48, dtype=torch.bfloat16).npu()
    if with_rope:
        starts = torch.tensor([0, 16, 32]).npu()
        table = torch.randn(48, 32, dtype=torch.float32).npu()
        fn, args = kvtc_compress_rope, (caches, ids, starts, table, bias, proj)
    else:
        fn, args = kvtc_compress, (caches, ids, bias, proj)
    ref = fn(*args)
    result = fn(*args, out=staging[:3])
    assert result.data_ptr() == staging.data_ptr()
    torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
    assert not staging[3].cpu().count_nonzero()


@pytest.mark.parametrize(
    "schema",
    [
        [(2, "bfloat16"), (64, "int8"), (16, "int4"), (16, "int4"), (64, "int4")],
        [(16, "int4"), (3, "float32"), (16, "int4"), (16, "int8")],
        [(16, "int8"), (16, "int8")],
    ],
)
def test_codec_matches_independent_group_payloads(ops, schema):
    from vllm_ascend.kvtc.quant_layout import build_quant_layout
    from vllm_ascend.kvtc.quantization import QuantCodec

    layout = build_quant_layout(schema, block_size=128, basis_rank=256)
    codec = QuantCodec(layout, "npu:0")
    x = torch.randn(3, 128, layout.gemm_dim, dtype=torch.bfloat16)
    x[:, 0] = 3.5
    x[:, 1] = -1.5
    x[:, 2] = 0
    buffers = codec.quantize(x.npu())
    expected = torch.zeros_like(x)
    for g in layout.groups:
        part = x[:, :, g.start : g.end].contiguous()
        target = buffers[g.dtype][:, g.payload_start : g.payload_end].cpu()
        if g.metadata_index is None:
            torch.testing.assert_close(target, part.reshape(3, -1).to(target.dtype), rtol=0, atol=0)
            expected[:, :, g.start : g.end] = part
            continue
        packed = g.dtype == "int4"
        q, scale, offset = torch_npu.npu_dynamic_quant_asymmetric(
            part.view(-1, g.size).npu(), dst_type=torch.quint4x2 if packed else torch.int8
        )
        q = q.cpu().reshape(3, 128, -1)
        scale = scale.cpu().reshape(3, 128).half()
        offset = -offset.cpu().reshape(3, 128).half()
        constant = (part == part[:, :, :1]).all(-1)
        q[constant] = 0
        scale[constant] = 1
        offset[constant] = part[:, :, 0].half()[constant]
        torch.testing.assert_close(target, q.view(3, -1), rtol=0, atol=0)
        for key, ref in [("scales", scale), ("offsets", offset)]:
            torch.testing.assert_close(buffers[key].cpu()[:, :, g.metadata_index], ref, rtol=0, atol=0)
        if packed:
            codes = (q[..., None] >> (4 * torch.arange(8))) & 15
            q = ((codes ^ 8) - 8).reshape(part.shape)
        expected[:, :, g.start : g.end] = (q.float() + offset[..., None].float()) * scale[..., None].float()
    torch.testing.assert_close(codec.dequantize(buffers).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(("heads", "dim", "block"), [(2, 128, 128), (16, 128, 16), (1, 16, 16)])
def test_rope_tile_repeat_strides(ops, heads, dim, block):
    # Exercise row repeats, head repeats for strides exceeding 255 blocks,
    # and a single half-head of exactly one FP32 vector block.
    generator = torch.Generator().manual_seed(7)
    layers = 3
    x = torch.randn(4, block, layers, heads, dim, generator=generator).bfloat16()
    caches = [t.contiguous().npu() for t in x.unbind(2)]
    ids = torch.tensor([3, 1, 2])
    starts = torch.arange(3) * block + 3
    table = torch.randn(block * 3 + 3, dim, generator=generator)
    a, b = x[ids].float().chunk(2, -1)
    cos, sin = table[3:].view(3, block, 1, 1, dim).chunk(2, -1)
    expected = torch.cat([a * cos - b * sin, b * cos + a * sin], -1).bfloat16()
    prepared = ops.kvtc_prepare_rope(caches, ids.npu(), starts.npu(), table.npu())
    torch.testing.assert_close(prepared.cpu().view_as(expected), expected, atol=0, rtol=0)
    dest = [torch.zeros_like(t) for t in caches]
    flat = x[ids].reshape(3 * block, -1).npu()
    status = ops.kvtc_restore_rope(flat, ids.npu(), starts.npu(), table.npu(), dest)
    assert status.cpu().tolist() == [0]
    for layer, cache in enumerate(dest):
        result = cache.cpu()
        torch.testing.assert_close(result[ids], expected[:, :, layer], atol=0, rtol=0)
        assert not result[0].count_nonzero()


@pytest.mark.parametrize("schema", [[(8, "int4"), (16, "int8"), (8, "int4")], [(24, "int4")]])
def test_codec_keeps_grouped_fallback(ops, schema):
    from vllm_ascend.kvtc.quant_layout import build_quant_layout
    from vllm_ascend.kvtc.quantization import QuantCodec

    layout = build_quant_layout(schema, block_size=128, basis_rank=128)
    codec = QuantCodec(layout, "npu:0")
    codec.initialize_fused()
    assert codec._fused is None
