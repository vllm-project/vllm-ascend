# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOVA-KV vector quantization, history reconstruction and prefill operators."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.nova_kv import decode_prepare
from vllm_ascend.ops.tilelang.nova_kv.cache_io import read_history, read_vector, write_vector
from vllm_ascend.ops.tilelang.nova_kv.decode_bounds import compute_decode_bounds
from vllm_ascend.ops.tilelang.nova_kv.encode import encode_vector
from vllm_ascend.ops.tilelang.nova_kv.prefill import merge_history
from vllm_ascend.ops.tilelang.nova_kv.transform import project_query, transform
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks

pytestmark = pytest.mark.skipif(
    not HAS_TILELANG or not torch.npu.is_available() or not is_950(), reason="requires Ascend 950 and TileLang"
)


def test_verification_bounds_with_padding_and_sliced_workspace():
    # Four queries share a request length. The live request crosses a page
    # boundary and has a padded candidate despite a nonzero sequence length.
    # Slot 127 is the last valid write. Both padding and a skipped out-of-range
    # write at slot 128 must suppress history even with a positive device length.
    lengths = torch.tensor([129, 4], device="npu", dtype=torch.int32)
    slots = torch.tensor([125, 126, 127, -1, 128, -1, -1, -1], device="npu", dtype=torch.int32)
    bounds = torch.full((2, 10), -1, device="npu", dtype=torch.int32)
    compute_decode_bounds(lengths, slots, bounds[0, 1:-1], bounds[1, 1:-1], width=4, slot_capacity=128)
    expected = torch.tensor(
        [[-1, 0, 0, 0, 0, 0, 0, 0, 0, -1], [-1, 126, 127, 128, 0, 0, 0, 0, 0, -1]], dtype=torch.int32
    )
    torch.testing.assert_close(bounds.cpu(), expected, atol=0, rtol=0)


def test_decode_ordered_accumulation_preserves_nearest_id():
    # If the last two terms cancel the unit before the first term is added,
    # a pairwise reduction picks center 0 instead of 1.
    x = torch.ones((1, 1, 256), dtype=torch.bfloat16)
    weight = torch.zeros(1, 256, 256)
    weight[0, :4, 0] = torch.tensor([2.0**27, 0.0, -(2.0**27), 1.0])
    centers = torch.zeros(1, 64, 256, 4, dtype=torch.float16)
    centers[0, 0, 1, 0] = 16.0
    codes, rms = encode_vector(x.npu(), weight.npu(), centers.npu())
    assert codes.cpu()[0, 0, 0].item() == 1
    assert rms.cpu().item() == 1.0 / 16


@pytest.mark.parametrize(
    "dim,rows,heads",
    [(256, n, 1) for n in (0, 1, 5, 9, 17, 33, 127, 128, 257)] + [(512, 32, 1), (256, 1, 4), (256, 3, 4)],
)
def test_vector_quantization(dim, rows, heads):
    torch.manual_seed(143)
    x = torch.randn(rows, heads, dim)
    centers = torch.randn(heads, dim // 4, 256, 4).half()
    centers[:, 0].zero_()
    matrix = torch.eye(dim).repeat(heads, 1, 1)
    codes, rms = encode_vector(x.npu(), matrix.npu(), centers.npu())
    if rows == 0:
        assert codes.numel() == rms.numel() == 0
        return
    exact_scale = x.square().mean(-1).sqrt().clamp_min(1e-8)
    normalized = (x / exact_scale[..., None]).reshape(rows, heads, dim // 4, 1, 4)
    dists = (normalized - centers.float()).square().sum(-1)
    torch.testing.assert_close(rms.cpu(), exact_scale, atol=2e-6, rtol=2e-6)
    nearest = dists.topk(2, dim=-1, largest=False)
    unique = nearest.values[..., 1] - nearest.values[..., 0] > 1e-4
    assert torch.equal(codes.cpu().long()[unique], nearest.indices[..., 0][unique])
    selected = dists.gather(-1, codes.cpu().long().unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(selected, dists.amin(-1), atol=5e-6, rtol=2e-5)
    assert not codes.cpu()[..., 0].any()
    plane = torch.zeros(3, heads, dim // 4, 128, device="npu", dtype=torch.uint8)
    scales = torch.zeros(3, heads, 2, 128, device="npu", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="npu")
    write_vector(plane, scales, slots, codes, rms, 0)
    decoded = read_vector(plane, scales, torch.arange(3, dtype=torch.int32, device="npu"), centers.npu(), 0, 0, rows)
    ref = centers[torch.arange(heads)[:, None], torch.arange(dim // 4), codes.cpu().long()].reshape(rows, heads, dim)
    torch.testing.assert_close(decoded.cpu(), (ref.float() * rms.cpu().bfloat16().float()[..., None]).bfloat16())


@pytest.mark.parametrize(
    "rows,slot_dtype,heads,groups,page",
    [
        (1, torch.int32, 4, 6, 128),
        (2, torch.int32, 4, 6, 128),
        (3, torch.int32, 4, 6, 128),
        (19, torch.int64, 4, 6, 128),
        (64, torch.int64, 4, 6, 128),
        (65, torch.int64, 4, 6, 128),
        (4, torch.int64, 2, 6, 256),
        (4, torch.int64, 1, 6, 256),
        (4, torch.int64, 1, 3, 256),
    ],
)
def test_prepare_decode_matches_separate_encoders(rows, slot_dtype, heads, groups, page):
    torch.manual_seed(23051)
    # Keep the token stride of a combined QKV projection at each rank-local geometry.
    qkv = torch.randn(rows, heads * (groups + 2), 256).bfloat16().npu()
    query, key, value = qkv.split((heads * groups, heads, heads), dim=1)
    mean = (torch.randn(heads, 256) / 16).npu()
    matrices = (torch.randn(3, heads, 256, 256) / 16).npu()
    centers = torch.randn(2, heads, 64, 256, 4).half()
    centers[:, :, 0].zero_()  # Ties must select index zero on both sides.
    books = GQACodebooks.from_tensors(mean, *matrices, *centers.npu())
    packed = books.decode_books.transpose(-1, -2).contiguous()

    # Give each physical page a nonzero start offset and guard both ends.
    def views_of(storage):
        payload = heads * 64 * page
        k, v, rms = storage[:, 32:-32].split((payload, payload, heads * 4 * page), dim=1)
        return k.view(3, heads, 64, page), v.view(3, heads, 64, page), rms.view(torch.bfloat16).view(3, heads, 2, page)

    expected = torch.full((3, heads * page * 132 + 64), 0xA5, dtype=torch.uint8)
    actual = expected.npu()
    target = views_of(expected)
    views = views_of(actual)
    slots = torch.arange(rows, dtype=slot_dtype) + page - 1
    if rows > 1:
        slots[min(2, rows - 1)] = -1
    if rows > 3:
        slots[-1] = 3 * page - 1
    lengths = torch.arange(rows, dtype=torch.int32) + page + 1
    mapping, seq_lens = slots.npu(), lengths.npu()
    bounds = torch.full((2, rows + 2), -7, dtype=torch.int32)
    workspace = bounds.npu()
    output = torch.empty((rows, heads * groups, 256), dtype=torch.bfloat16, device="npu")
    fused = decode_prepare.can_fuse_decode(query, key, value, views, mapping, seq_lens, output)
    if rows > 64:
        assert not fused
        return
    assert fused

    # A different FP32 reduction order can affect the nearest center even when
    # both scales round to the same BF16 value. Copy before reusing scratch.
    joint_ids, joint_rms = decode_prepare.encode_pair(key, value, books, packed)
    observed = joint_rms.cpu().view(rows, 2, heads)
    assert not joint_ids.cpu()[..., 0].any()
    projected = decode_prepare.prepare_decode(
        query, key, value, views, mapping, seq_lens, workspace[0, 1:-1], workspace[1, 1:-1], books, packed=packed
    )
    reference = project_query(query.view(rows, heads, groups, 256), books)
    torch.testing.assert_close(projected, reference, atol=0, rtol=0)
    bounds[0, 1:-1] = 0
    bounds[1, 1:-1] = lengths.masked_fill(slots < 0, 0)
    torch.testing.assert_close(workspace.cpu(), bounds, atol=0, rtol=0)
    for side, (x, book) in enumerate(((key, books.key), (value, books.value))):
        codes, rms = encode_vector(x, book.transform, book.centers, book.mean)
        codes, rms = codes.cpu(), rms.cpu()
        torch.testing.assert_close(observed[:, side], rms, atol=0, rtol=0)
        for row, slot in enumerate(slots.tolist()):
            if slot >= 0:
                block, offset = divmod(slot, page)
                target[side][block, :, :, offset] = codes[row]
                target[2][block, :, side, offset] = rms[row].bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("page,table_dtype", [(128, torch.int32), (256, torch.int64), (512, torch.int32)])
def test_prefill_permuted_partial_pages_and_padding(page, table_dtype):
    torch.manual_seed(74)
    # Slice after the device transfer to preserve both the page gap and nonzero storage offset.
    codes = torch.randint(0, 256, (4, 2 * 64 * page + 32), dtype=torch.uint8)
    scales = torch.rand(4, 2 * 2 * page + 16, dtype=torch.bfloat16)
    table = torch.tensor([3, 1, 0, 2], dtype=table_dtype)
    centers = torch.randn(2, 64, 256, 4, dtype=torch.float16)
    plane = codes.npu()[:, 16:-16].view(4, 2, 64, page)
    rms = scales.npu()[:, 8:-8].view(4, 2, 2, page)
    mapping, lut = table.npu(), centers.npu()
    # Reconstruct the entire logical sequence on CPU, independently of both reader kernels.
    ids = codes[table.long(), 16:-16].view(4, 2, 64, page).permute(0, 3, 1, 2).reshape(-1, 2, 64)
    rho = scales[table.long(), 8:-8].view(4, 2, 2, page)[:, :, 1].transpose(1, 2).reshape(-1, 2, 1)
    vectors = centers[torch.arange(2)[:, None], torch.arange(64), ids.long()].reshape(-1, 2, 256)
    expected = (vectors.float() * rho.float()).bfloat16()
    ranges = [(0, 1), (0, 127), (0, 128), (128, 387), (15, 257)]
    if page > 128:
        ranges.extend([(page + 128, 2 * page + 1), (page + 1, 3 * page - 1)])
    for start, stop in ranges:
        out = read_history(plane, rms, mapping, lut, 1, start, stop)
        assert out.is_contiguous()
        torch.testing.assert_close(out.cpu(), expected[start:stop], rtol=0, atol=0)


def test_prefill_merge_partial_tile_and_empty_rows():
    torch.manual_seed(1)
    a = torch.randn(1, 3, 31, 256, device="npu")
    b = torch.randn_like(a).bfloat16()
    la = torch.randn(1, 3, 31, device="npu")
    lb = torch.randn_like(la)
    la[:, 0, :] = -torch.inf
    lb[:, :, 0] = -torch.inf
    a[:, 0, :] = torch.nan
    b[:, :, 0] = torch.nan
    actual = merge_history(a, la, b, lb)
    # Reconstruct the normalized segment weights independently, including
    # a row where both inputs are padding.
    logits = torch.stack((la, lb))
    weights = logits.softmax(0).nan_to_num()
    expected = (
        a.nan_to_num() * weights[0, ..., None] + b.float().nan_to_num() * weights[1, ..., None],
        logits.logsumexp(0),
    )
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    # The final merge elides the LSE and rounds exactly once into the caller's output slice.
    target = torch.full((3, 3, 31, 256), torch.nan, device="npu", dtype=torch.bfloat16)
    out, lse = merge_history(a, la, b, lb, out=target[1:2])
    assert lse is None and out.data_ptr() == target[1].data_ptr()
    torch.testing.assert_close(out, actual[0].bfloat16(), atol=0, rtol=0)
    assert target[0].isnan().all() and target[2].isnan().all()


@pytest.mark.parametrize(
    "rows,dtype,heads",
    [
        (4, torch.float32, 2),
        (31, torch.float32, 2),
        (127, torch.float32, 2),
        (128, torch.float32, 2),
        (129, torch.bfloat16, 2),
        (2, torch.float32, 4),
        (33, torch.float32, 4),
    ],
)
def test_grouped_transform_and_mean(rows, dtype, heads):
    torch.manual_seed(37)
    x = torch.randn(rows, heads, 6, 256).to(dtype)
    matrix = torch.randn(heads, 256, 256) / 16
    mean = torch.randn(heads, 256) / 16
    y, bias = transform(x.npu(), matrix.npu(), correction=mean.npu(), transpose=True)
    expected = torch.einsum("thgd,hkd->thgk", x.float(), matrix)
    torch.testing.assert_close(y.cpu(), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(bias.cpu(), (x.float() * mean[None, :, None]).sum(-1), atol=1e-5, rtol=1e-5)
    if dtype == torch.float32:
        # Output restoration shares the same weight rows but does not apply a mean correction.
        restored, correction = transform(x.npu(), matrix.npu(), transpose=True)
        assert correction is None
        torch.testing.assert_close(restored, y, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_prefill_writes_keep_unmapped_slots_and_page_padding(dtype):
    torch.manual_seed(14)
    rows, heads, groups = 291, 4, 64
    data = torch.arange(rows, dtype=dtype) + 31
    data[8] = -1
    data[135:151] = data[135:151].flip(0)
    data[230:233] = -1
    slots = torch.stack((data, data), 1).npu()[:, 0]
    codes = torch.randint(0, 256, (rows, heads, groups), dtype=torch.uint8)
    rms = torch.rand(rows, heads)
    plane = torch.full((3, heads + 1, groups, 128), 77, dtype=torch.uint8)
    scales = torch.full((3, heads + 1, 2, 128), -3.0, dtype=torch.bfloat16)
    actual, actual_scales = plane.npu(), scales.npu()
    # Each write must preserve the other RMS channel, including at page boundaries.
    for index in (0, 1):
        values = rms + index
        write_vector(actual[:, :heads], actual_scales[:, :heads], slots, codes.npu(), values.npu(), index)
        for i, slot in enumerate(data.tolist()):
            if slot >= 0:
                page, offset = divmod(slot, 128)
                plane[page, :heads, :, offset] = codes[i]
                scales[page, :heads, index, offset] = values[i].bfloat16()
        assert torch.equal(actual.cpu(), plane)
        assert torch.equal(actual_scales.cpu(), scales)
