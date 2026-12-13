# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import math
import os
import shutil
import subprocess
from pathlib import Path
from statistics import median

import pytest
import torch
import torch_npu

from tests.mxfp4_test_utils import rotate_heads, signed_hadamard
from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, bootstrap_custom_op_env

HEAD_SIZE = 256


@pytest.fixture(scope="module")
def qkv_prepare():
    if not get_current_hardware_profile().supports(HardwareCapability.MXFP4_QKV_PREPARE):
        pytest.skip("Requires the A5 MXFP4 Cube QKV prepare operator")
    ops = torch.ops._C_ascend
    if not hasattr(ops, "mxfp4_fwht_qkv_cube_cache"):
        bootstrap_custom_op_env()
        pytest.importorskip("vllm_ascend.vllm_ascend_C")
    if not hasattr(ops, "mxfp4_fwht_qkv_cube_cache"):
        pytest.skip("Requires the A5 MXFP4 Cube QKV prepare operator")
    return ops.mxfp4_fwht_qkv_cube_cache


def reference_mxfp4_qkv(q, k, v, matrix, reciprocal, v_matrix):
    quant = dict(dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25)
    q_ref, qs_ref = torch_npu.npu_dynamic_mx_quant(rotate_heads(q, matrix), **quant)
    k_ref, ks_ref = torch_npu.npu_dynamic_mx_quant(rotate_heads(k, matrix), **quant)
    v_ref = reference_static_v(v if v_matrix is None else rotate_heads(v, v_matrix), reciprocal)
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
    ("tokens", "q_heads", "kv_heads", "layout", "block_size", "slot_dtype", "n2tgd", "nonfinite", "v_mode"),
    [
        pytest.param(0, 16, 2, "PA_NZ", 512, torch.int32, True, False, "shared", id="empty"),
        pytest.param(1, 8, 1, "PA_NZ", 128, torch.int64, False, False, "shared", id="one-token"),
        pytest.param(129, 8, 1, "PA_BBND", 128, torch.int32, True, False, "none", id="single-head"),
        pytest.param(3, 16, 2, "PA_BBND", 256, torch.int32, False, True, "shared", id="nonfinite-qk"),
        pytest.param(16, 16, 2, "PA_NZ", 512, torch.int32, True, False, "shared", id="decode-16"),
        pytest.param(65, 12, 3, "PA_BBND", 256, torch.int64, True, False, "shared", id="tile-tail"),
        pytest.param(257, 8, 2, "PA_BNBD", 1024, torch.int32, False, False, "shared", id="head-major"),
        pytest.param(131072, 16, 2, "PA_NZ", 512, torch.int32, True, False, "shared", id="prefill-128k"),
        pytest.param(1, 8, 1, "PA_NZ", 128, torch.int64, False, False, "none", id="folded-decode"),
        pytest.param(4097, 8, 2, "PA_NZ", 512, torch.int32, True, False, "none", id="folded-prefill"),
        pytest.param(65, 12, 3, "PA_BBND", 256, torch.int64, True, False, "none", id="folded-bbnd"),
        pytest.param(257, 8, 2, "PA_BNBD", 1024, torch.int32, False, False, "separate", id="separate-bnbd"),
        pytest.param(16, 16, 2, "PA_NZ", 512, torch.int32, True, False, "separate", id="separate-decode"),
    ],
)
def test_mxfp4_qkv_cube_accuracy(
    qkv_prepare, tokens, q_heads, kv_heads, layout, block_size, slot_dtype, n2tgd, nonfinite, v_mode, write_v_scale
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
    v_matrix = None if v_mode == "none" else matrix.roll(1, dims=1) if v_mode == "separate" else matrix
    v_rotation_t = None if v_matrix is None else v_matrix.T.contiguous().bfloat16()
    scales_v = (torch.arange(kv_heads * dim).reshape(kv_heads, dim) % 3 + 126).to(torch.uint8)
    v_scales = scales_v.npu()
    reciprocal = (torch.exp2(127 - v_scales.float())).bfloat16().npu()
    slot_ids = torch.arange(block_size - 3, block_size - 3 + tokens, dtype=slot_dtype)
    slot_ids[11::47] = -1
    slots = slot_ids.npu()

    def invoke():
        # Keep the legacy call for default coverage. In skip mode the full
        # backing allocation includes sentinel bytes at every V-scale offset.
        if not write_v_scale:
            vs, dst = (v_scales, cache[3]) if v_mode == "separate" else (None, None)
            return qkv_prepare(
                q,
                k,
                v,
                rotation,
                reciprocal,
                vs,
                slots,
                *cache[:3],
                dst,
                n2tgd,
                layout,
                v_rotation_t=v_rotation_t,
                write_v_scale=False,
            )
        return qkv_prepare(
            q, k, v, rotation, reciprocal, v_scales, slots, *cache, n2tgd, layout, v_rotation_t=v_rotation_t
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


def test_mxfp4_qkv_cube_scale_underflow(qkv_prepare):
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
    q, qs = qkv_prepare(x, x, x, identity, reciprocal, v_scales, slots, *cache, False, "PA_NZ")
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
def test_mxfp4_qkv_cube_invalid_parameter(qkv_prepare, invalid, message):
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
        qkv_prepare(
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
            v_rotation_t=rotation[:128] if invalid == "v-rotation-shape" else rotation,
        )


@pytest.mark.parametrize(
    ("tokens", "context_tokens"),
    [
        pytest.param(8192, 0, id="prefill-8k"),
        pytest.param(16384, 0, id="prefill-16k"),
        pytest.param(32768, 0, id="prefill-32k"),
        pytest.param(65536, 0, id="prefill-64k"),
        pytest.param(131072, 0, id="prefill-128k"),
        pytest.param(16, 131072, id="decode-16-context-128k"),
        pytest.param(32, 131072, id="decode-32-context-128k"),
        pytest.param(64, 131072, id="decode-64-context-128k"),
        pytest.param(128, 131072, id="decode-128-context-128k"),
        pytest.param(256, 131072, id="decode-256-context-128k"),
    ],
)
def test_mxfp4_qkv_cube_performance(qkv_prepare, tokens, context_tokens, record_property):
    dim, q_heads, kv_heads, block_size = HEAD_SIZE, 16, 2, 512
    pitch = sum(mxfp4_packet_section_sizes(kv_heads, block_size, dim, dim))
    slots = torch.arange(tokens, dtype=torch.int32, device="npu")
    if context_tokens:
        # One new token per request. Each request owns a separate 128K-token history.
        pages_per_request = context_tokens // block_size + 1
        pages = tokens * pages_per_request
        slots = slots * (pages_per_request * block_size) + context_tokens
    else:
        pages = (tokens + block_size - 1) // block_size

    raw = torch.empty(pages * pitch, dtype=torch.int8, device="npu")
    cache = mxfp4_paged_cache_views(raw, pages, kv_heads, dim, dim, block_size)
    q, k, v = (
        torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device="npu") for heads in (q_heads, kv_heads, kv_heads)
    )
    rotation = signed_hadamard(dim).T.contiguous().to(device="npu", dtype=torch.bfloat16)
    reciprocal = torch.ones((kv_heads, dim), dtype=torch.bfloat16, device="npu")
    v_scales = torch.full((kv_heads, dim), 127, dtype=torch.uint8, device="npu")

    def invoke():
        qkv_prepare(q, k, v, rotation, reciprocal, v_scales, slots, *cache, True, "PA_NZ", v_rotation_t=rotation)

    invoke()
    torch.npu.synchronize()
    repeats = 12
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(repeats):
            invoke()
    graph.replay()
    torch.npu.synchronize()

    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(11):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1_000 / repeats)
    latency_us = median(samples)
    assert math.isfinite(latency_us) and latency_us > 0
    record_property("prepare_latency_us", latency_us)
    print(f"MXFP4 QKV Prepare tokens={tokens} context_tokens={context_tokens} latency_us={latency_us:.3f}")


def test_mxfp4_cube_schedule_allocates_only_live_tiles(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("A C++17 compiler is required for the MXFP4 host scheduling test")
    repo = Path(__file__).resolve().parents[6]
    source = tmp_path / "schedule.cpp"
    source.write_text(
        r"""
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "csrc/attention/mxfp4_fwht_qkv_cube_cache/op_host/mxfp4_cube_schedule.h"

using vllm_ascend::mxfp4::cube_schedule;
using vllm_ascend::mxfp4::cube_schedule_for_tile;
using vllm_ascend::mxfp4::cache_pages_overlap;
using vllm_ascend::mxfp4::cache_span;
using vllm_ascend::mxfp4::valid_cache_geometry;

int main() {
    static_assert(cache_pages_overlap(0, 3, 128, 64, 32));
    static_assert(!cache_pages_overlap(64, 3, 128, 64, 32));
    static_assert(!cache_pages_overlap(96, 3, 128, 64, 32));
    static_assert(cache_pages_overlap(97, 3, 128, 64, 32));
    static_assert(cache_pages_overlap(128, 3, 128, 64, 32));
    static_assert(!cache_pages_overlap(353, 3, 128, 64, 32));
    static_assert(!cache_pages_overlap(384, 3, 128, 64, 32));
    for (int64_t layout : {0, 1, 2}) {
        for (int64_t page_tokens : {128, 256, 512, 1024}) {
            constexpr int64_t heads = 3;
            const auto data_bytes = page_tokens * heads * 128;
            const auto scale_bytes = page_tokens * heads * 8;
            const auto pitch = 2 * (data_bytes + scale_bytes) + 96;
            assert(valid_cache_geometry(layout, page_tokens, 3, pitch, heads));
            assert(cache_span(3, pitch, page_tokens, heads, 128) == 2 * pitch + data_bytes);
            assert(cache_span(3, pitch, page_tokens, heads, 8) == 2 * pitch + scale_bytes);
            assert(!valid_cache_geometry(layout, page_tokens, 3, pitch + 1, heads));
            assert(!valid_cache_geometry(layout, page_tokens, INT64_MAX, pitch, heads));
        }
    }
    static_assert(offsetof(Mxfp4FwhtQkvCubeCacheTilingData, slot_capacity) == 8);
    static_assert(offsetof(Mxfp4FwhtQkvCubeCacheTilingData, tokens) == 16);
    static_assert(offsetof(Mxfp4FwhtQkvCubeCacheTilingData, core_split) == 28);
    static_assert(offsetof(Mxfp4FwhtQkvCubeCacheTilingData, flags) == 36);
    static_assert(sizeof(Mxfp4FwhtQkvCubeCacheTilingData) == 40);
    constexpr auto small = cube_schedule(16, 2, 28);
    static_assert(small.tile_rows == 32 && small.q_blocks == 1 && small.k_blocks == 1 && small.v_blocks == 1);
    constexpr auto tokens32 = cube_schedule(32 * 16, 32 * 2, 28);
    static_assert(tokens32.tile_rows == 32 && tokens32.q_blocks == 16 && tokens32.k_blocks == 2 &&
                  tokens32.v_blocks == 2);
    static_assert(cube_schedule(44 * 16, 44 * 2, 28).tile_rows == 32);
    static_assert(cube_schedule(45 * 16, 45 * 2, 28).tile_rows == 64);
    static_assert(cube_schedule(16384 * 16, 16384 * 2, 28).tile_rows == 128);
    static_assert(cube_schedule(32768 * 16, 32768 * 2, 28).tile_rows == 128);
    for (const auto [q_heads, kv_heads] : {std::array{16, 2}, std::array{8, 1}, std::array{4, 1}, std::array{12, 3}}) {
        for (uint32_t tokens = 1; tokens <= 16384; ++tokens) {
            for (const auto cores : {3U, 11U, 28U, 36U}) {
                const auto [tile, q, k, v] = cube_schedule(tokens * q_heads, tokens * kv_heads, cores);
                assert(tile == 32 || tile == 64 || tile == 128);
                const auto q_tiles = 1 + (tokens * q_heads - 1) / tile;
                const auto kv_tiles = 1 + (tokens * kv_heads - 1) / tile;
                assert(q > 0 && q <= q_tiles && k > 0 && k <= kv_tiles && v > 0 && v <= kv_tiles);
                assert(q + k + v == std::min(cores, q_tiles + 2 * kv_tiles));
                assert(tile != 32 || (q == q_tiles && k == kv_tiles && v == kv_tiles));
            }
        }
    }
    constexpr auto dense = cube_schedule(8 * 16384, 16384, 28);
    constexpr auto sparse =
        cube_schedule_for_tile({8 * 16384, 16384, 16384}, 28, dense.tile_rows, {3, 13, 13}).schedule;
    static_assert(sparse.q_blocks + sparse.k_blocks + sparse.v_blocks == 28);
    static_assert(sparse.k_blocks > dense.k_blocks && sparse.v_blocks > dense.v_blocks);
    constexpr auto large = cube_schedule(UINT32_MAX, UINT32_MAX / 2, 28);
    static_assert(large.q_blocks + large.k_blocks + large.v_blocks == 28);
}
""",
        encoding="utf-8",
    )
    executable = tmp_path / "schedule"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(repo), str(source), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
