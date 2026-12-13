# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import math

import numpy as np
import pytest
import torch
import torch_npu

from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, bootstrap_custom_op_env

HEAD_SIZE = 256


def signed_hadamard(head_size: int) -> torch.Tensor:
    if head_size <= 0 or head_size & (head_size - 1):
        raise ValueError("Hadamard head size must be a positive power of two")
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < head_size:
        h = np.block([[h, h], [h, -h]])
    signs = np.random.default_rng(0).choice([-1.0, 1.0], head_size).astype(np.float32)
    return torch.from_numpy(signs[:, None] * h / math.sqrt(head_size))


def rotate_heads(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Rotate each head in FP32 and restore the input dtype and shape."""
    return (tensor.float().reshape(-1, matrix.shape[0]) @ matrix).to(tensor.dtype).reshape(tensor.shape)


@pytest.fixture(scope="module")
def qkv_rotate_quant_cache():
    if not get_current_hardware_profile().supports(HardwareCapability.MXFP4_QKV_PREPARE):
        pytest.skip("Requires the A5 qkv_rotate_quant_cache operator")
    ops = torch.ops._C_ascend
    if not hasattr(ops, "qkv_rotate_quant_cache"):
        bootstrap_custom_op_env()
        pytest.importorskip("vllm_ascend.vllm_ascend_C")
    if not hasattr(ops, "qkv_rotate_quant_cache"):
        pytest.skip("Requires the A5 qkv_rotate_quant_cache operator")
    return ops.qkv_rotate_quant_cache


def reference_mxfp4_qkv(q, k, v, matrix, reciprocal, v_matrix):
    quant = dict(dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25)
    q_ref, qs_ref = torch_npu.npu_dynamic_mx_quant(rotate_heads(q, matrix), **quant)
    k_ref, ks_ref = torch_npu.npu_dynamic_mx_quant(rotate_heads(k, matrix), **quant)
    v_ref = reference_static_v(rotate_heads(v, v_matrix), reciprocal)
    return tuple(x.view(torch.uint8).cpu() for x in (q_ref, qs_ref, k_ref, ks_ref, v_ref))


def reference_static_v(value, reciprocal):
    scaled = value.cpu().float() * reciprocal.cpu().float()
    magnitude = scaled.abs()
    # E2M1 rounds midpoint ties to the even code and saturates at magnitude 6.
    code = (magnitude > 0.25).to(torch.uint8)
    code += magnitude >= 0.75
    code += magnitude > 1.25
    code += magnitude >= 1.75
    code += magnitude > 2.5
    code += magnitude >= 3.5
    code += magnitude > 5.0
    code |= torch.signbit(scaled).to(torch.uint8) << 3
    return code[..., 0::2] | (code[..., 1::2] << 4)


def reference_mxfp4_cache(cache, layout, block_size, slots, packed_k, packed_v, scales_k, scales_v):
    selected = slots.long()
    valid = (selected >= 0) & (selected < cache[0].shape[0] * block_size)
    page, offset = selected[valid] // block_size, selected[valid] % block_size
    heads, dim = packed_v.shape[1], packed_v.shape[2] * 2
    for packed, dest in ((packed_k, cache[0]), (packed_v, cache[1])):
        if layout == "PA_NZ":
            dest[page, :, :, offset, :] = packed[valid].reshape(-1, heads, dim // 64, 32)
        elif layout == "PA_BBND":
            dest[page, offset] = packed[valid]
        else:
            dest[page, :, offset] = packed[valid]
    k_scale = cache[2]
    if layout == "PA_NZ":
        k_scale[page, :, offset // 16, :, offset % 16, :] = scales_k[valid]
    elif layout == "PA_BBND":
        k_scale[page, offset] = scales_k[valid]
    else:
        k_scale[page, :, offset] = scales_k[valid]

    if scales_v is None:
        return
    groups = (selected[valid] // 64).unique()
    group_page, group_offset = groups // (block_size // 64), groups % (block_size // 64)
    v_scale = cache[3]
    if layout == "PA_NZ":
        v_scale[group_page, :, :, group_offset] = scales_v.reshape(heads, dim // 16, 16, 1)
    elif layout == "PA_BBND":
        v_scale[group_page, group_offset] = scales_v.unsqueeze(-1)
    else:
        v_scale[group_page, :, group_offset] = scales_v.unsqueeze(-1)


@pytest.mark.parametrize("write_v_scale", [True, False], ids=["paged", "skip"])
@pytest.mark.parametrize(
    ("tokens", "q_heads", "kv_heads", "layout", "block_size", "slot_dtype", "n2tgd", "nonfinite"),
    [
        pytest.param(0, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="empty"),
        pytest.param(1, 8, 1, "PA_NZ", 128, torch.int64, False, False, id="one-token"),
        pytest.param(3, 16, 2, "PA_BBND", 256, torch.int32, False, True, id="nonfinite-qk"),
        pytest.param(65, 12, 3, "PA_BBND", 256, torch.int64, True, False, id="tile-tail"),
        pytest.param(131072, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="prefill-128k"),
        pytest.param(257, 8, 2, "PA_BNBD", 1024, torch.int32, False, False, id="bnbd"),
        pytest.param(16, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="decode"),
    ],
)
def test_qkv_rotate_quant_cache_accuracy(
    qkv_rotate_quant_cache, tokens, q_heads, kv_heads, layout, block_size, slot_dtype, n2tgd, nonfinite, write_v_scale
):
    dim, offset = HEAD_SIZE, 96
    page_half = (tokens + block_size - 1) // block_size + 2
    pages = 2 * page_half
    pitch = sum(mxfp4_packet_section_sizes(kv_heads, block_size, dim, dim)) + 128
    expected_storage = torch.full((offset + pages * pitch + 64,), 43, dtype=torch.int8)
    actual_storage = expected_storage.npu()
    ref_cache, cache = (
        mxfp4_paged_cache_views(
            tensor[offset:], pages, kv_heads, dim, dim, block_size, page_stride_bytes=pitch, layout=layout
        )
        for tensor in (expected_storage, actual_storage)
    )
    rng = torch.Generator().manual_seed(32)

    def data(heads, has_nonfinite):
        values = torch.randint(-6, 7, (tokens, heads, dim), generator=rng, dtype=torch.int16).to(torch.bfloat16)
        if has_nonfinite:
            # Cover infinity and two NaN encodings.
            values.view(torch.int16)[:, 0, 0] = torch.tensor([0x7F80, 0x7FE9, 0x7FFF], dtype=torch.int16)
        return values

    input_specs = ((q_heads, nonfinite), (kv_heads, nonfinite), (kv_heads, False))
    q, k, v = (data(*spec).npu() for spec in input_specs)
    matrix = signed_hadamard(dim).npu()
    rotation = matrix.T.contiguous().bfloat16()
    v_matrix = matrix.roll(1, dims=1)
    v_rotation_t = v_matrix.T.contiguous().bfloat16()
    scales_v = (torch.arange(kv_heads * dim).reshape(kv_heads, dim) % 3 + 126).to(torch.uint8)
    v_scales = scales_v.npu()
    reciprocal = (torch.exp2(127 - v_scales.float())).bfloat16().npu()
    slot_ids = torch.arange(block_size - 3, block_size - 3 + tokens, dtype=slot_dtype)
    slot_ids[11::47] = -1
    slots = slot_ids.npu()

    def invoke():
        return qkv_rotate_quant_cache(
            q,
            k,
            v,
            rotation,
            reciprocal,
            v_scales if write_v_scale else None,
            slots,
            *cache[:3],
            cache[3] if write_v_scale else None,
            n2tgd,
            layout,
            v_rotation_t=v_rotation_t,
            write_v_scale=write_v_scale,
        )

    def check(result, assignments):
        q_ref, qs_ref, k_ref, ks_ref, v_ref = reference_mxfp4_qkv(q, k, v, matrix, reciprocal, v_matrix)
        reference_mxfp4_cache(
            ref_cache, layout, block_size, assignments, k_ref, v_ref, ks_ref, scales_v if write_v_scale else None
        )
        if n2tgd:
            groups = q_heads // kv_heads
            qs_ref = qs_ref.view(tokens, kv_heads, groups, dim // 64, 2).permute(1, 0, 2, 3, 4).contiguous()
        assert all(torch_npu.get_npu_format(tensor) == ACL_FORMAT_FRACTAL_ND for tensor in result)
        assert torch.equal(result[0].cpu(), q_ref)
        assert torch.equal(result[1].cpu(), qs_ref)
        assert torch.equal(actual_storage.cpu(), expected_storage)
        if nonfinite:
            q_scales = result[1].cpu()
            assert torch.all(q_scales[:, 0] == 255)

    if tokens == 0:
        q_packed, q_scales = invoke()
        assert q_packed.shape == (0, q_heads, dim // 2)
        assert q_scales.shape == (kv_heads, 0, q_heads // kv_heads, dim // 64, 2)
        assert q_packed.dtype == q_scales.dtype == torch.uint8
        assert torch.equal(actual_storage.cpu(), expected_storage)
        return

    check(invoke(), slot_ids)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = invoke()
    replay_slots = torch.where(slot_ids >= 0, slot_ids + page_half * block_size, slot_ids)
    replay_slots = replay_slots[torch.randperm(tokens, generator=rng)]
    if tokens > 1:
        replay_slots[-1] = pages * block_size + 37
    slots.copy_(replay_slots)
    for tensor, spec in zip((q, k, v), input_specs):
        tensor.copy_(data(*spec))
    graph.replay()
    check(result, replay_slots)


def test_qkv_rotate_quant_cache_scale_underflow(qkv_rotate_quant_cache):
    # One BF16 magnitude per 32-channel group. At 0x01E8, amax / 7.25 first reaches 2^-126.
    bits = torch.tensor([0, 0x0168, 0x0169, 0x0180, 0x01E7, 0x01E8, 0x01E9, 0x40E8], dtype=torch.int16)
    x = bits.view(torch.bfloat16).repeat_interleave(32).reshape(1, 1, HEAD_SIZE).npu()
    identity = torch.eye(HEAD_SIZE, dtype=torch.bfloat16, device="npu")
    reciprocal = torch.ones((1, HEAD_SIZE), dtype=torch.bfloat16, device="npu")
    v_scales = torch.full((1, HEAD_SIZE), 127, dtype=torch.uint8, device="npu")
    slots = torch.zeros(1, dtype=torch.int32, device="npu")
    page_bytes = sum(mxfp4_packet_section_sizes(1, 128, HEAD_SIZE, HEAD_SIZE))
    raw = torch.empty(page_bytes, dtype=torch.int8, device="npu")
    cache = mxfp4_paged_cache_views(raw, 1, 1, HEAD_SIZE, HEAD_SIZE, 128)
    q, qs = qkv_rotate_quant_cache(
        x, x, x, identity, reciprocal, v_scales, slots, *cache, False, "PA_NZ", v_rotation_t=identity.roll(1, dims=1)
    )
    packed, scales = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25
    )
    packed, scales = packed.view(torch.uint8).cpu(), scales.view(torch.uint8).cpu()
    assert torch.equal(qs.cpu(), scales)
    assert torch.equal(q.cpu(), packed)
    assert torch.equal(cache[2][0, :, 0, :, 0, :].cpu(), scales[0])
    assert torch.equal(cache[0][0, :, :, 0, :].cpu().reshape_as(packed), packed)


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("head-groups", "Q heads divisible by KV heads"),
        ("slot-dtype", "contiguous int32 or int64 slots"),
        ("layout", "Unsupported MXFP4 cache layout"),
        ("missing-v-scales", "write_v_scale=True requires v_scales and v_scale_cache"),
        ("missing-v-cache", "write_v_scale=True requires v_scales and v_scale_cache"),
        ("overlapping-cache", "cache page payloads must not overlap"),
        ("v-rotation-shape", "V rotation requires a contiguous BF16"),
    ],
)
def test_qkv_rotate_quant_cache_invalid_parameter(qkv_rotate_quant_cache, invalid, message):
    dim, block_size, pages, kv_heads = HEAD_SIZE, 128, 2, 2
    q_heads = 5 if invalid == "head-groups" else 16
    q = torch.zeros((1, q_heads, dim), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((1, kv_heads, dim), dtype=torch.bfloat16, device="npu")
    rotation = torch.eye(dim, dtype=torch.bfloat16, device="npu")
    reciprocal = torch.ones((kv_heads, dim), dtype=torch.bfloat16, device="npu")
    v_scales = torch.full((kv_heads, dim), 127, dtype=torch.uint8, device="npu")
    slot_dtype = torch.int16 if invalid == "slot-dtype" else torch.int32
    slots = torch.zeros(1, dtype=slot_dtype, device="npu")
    pitch = sum(mxfp4_packet_section_sizes(kv_heads, block_size, dim, dim))
    raw = torch.empty(pages * pitch, dtype=torch.int8, device="npu")
    k_cache, v_cache, k_scale, v_scale = mxfp4_paged_cache_views(raw, pages, kv_heads, dim, dim, block_size)
    if invalid == "missing-v-scales":
        v_scales = None
    if invalid == "missing-v-cache":
        v_scale = None
    if invalid == "overlapping-cache":
        v_cache = k_cache
    layout = "unsupported" if invalid == "layout" else "PA_NZ"

    with pytest.raises(RuntimeError, match=message):
        qkv_rotate_quant_cache(
            q,
            kv,
            kv,
            rotation,
            reciprocal,
            v_scales,
            slots,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            False,
            layout,
            v_rotation_t=rotation[:128] if invalid == "v-rotation-shape" else rotation.roll(1, dims=1),
        )
