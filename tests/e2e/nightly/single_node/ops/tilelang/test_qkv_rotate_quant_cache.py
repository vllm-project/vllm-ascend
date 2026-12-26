# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests and Ascend 950 byte comparisons for the TileLang QKV operator."""

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang import qkv_rotate_quant_cache as qkv


def test_capture_reuses_only_matching_eager_kernel():
    key = qkv._CompileKey(32, "PA_NZ", True, "int32", 16, 2, 256)
    qkv._get_kernel.cache_clear()
    try:
        with patch.object(torch, "npu", create=True) as npu, patch.object(qkv, "_get_device_jit") as factory:
            npu.is_current_stream_capturing.return_value = False
            kernel = qkv._get_kernel(0, key)
            npu.is_current_stream_capturing.return_value = True
            assert qkv._get_kernel(0, key) is kernel
            for device, missing in ((1, key), (0, key._replace(tile_rows=64)), (0, key._replace(rotate_v=False))):
                with pytest.raises(RuntimeError, match="during ACL Graph capture"):
                    qkv._get_kernel(device, missing)
            factory.return_value.assert_called_once_with(*key)
    finally:
        qkv._get_kernel.cache_clear()


def signed_hadamard(head_size: int) -> torch.Tensor:
    if head_size <= 0 or head_size & (head_size - 1):
        raise ValueError("Hadamard head size must be a positive power of two")
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < head_size:
        h = np.block([[h, h], [h, -h]])
    signs = np.random.default_rng(0).choice([-1.0, 1.0], head_size).astype(np.float32)
    # The kernel consumes BF16 coefficients. For D=128 the normalization
    # factor is irrational, so round the matrix before the FP32 reference GEMM.
    return torch.from_numpy(signs[:, None] * h / math.sqrt(head_size)).bfloat16().float()


def rotate_heads(tensor: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Rotate each head in FP32 and restore the input dtype and shape."""
    return (tensor.float().reshape(-1, matrix.shape[0]) @ matrix).to(tensor.dtype).reshape(tensor.shape)


@pytest.fixture(scope="module")
def qkv_rotate_quant_cache():
    pytest.importorskip("torch_npu")
    from vllm_ascend.device.device_config import is_950

    if not HAS_TILELANG or not is_950() or not torch.npu.is_available():
        pytest.skip("requires TileLang on Ascend 950")
    return qkv.qkv_rotate_quant_cache


def reference_mxfp4_qkv(q, k, v, matrix, v_scale_reciprocal, v_matrix):
    import torch_npu

    quant = dict(dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25)
    q_ref, qs_ref = torch_npu.npu_dynamic_mx_quant(rotate_heads(q, matrix), **quant)
    k_ref, ks_ref = torch_npu.npu_dynamic_mx_quant(rotate_heads(k, matrix), **quant)
    v_ref = reference_static_v(rotate_heads(v, v_matrix) if v_matrix is not None else v, v_scale_reciprocal)
    return tuple(x.view(torch.uint8).cpu() for x in (q_ref, qs_ref, k_ref, ks_ref, v_ref))


def reference_static_v(value, v_scale_reciprocal):
    scaled = (value.cpu().float() * v_scale_reciprocal.cpu().float()).bfloat16().float()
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


def reference_mxfp4_cache(cache, layout, block_size, slots, packed_k, packed_v, scales_k):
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


@pytest.mark.parametrize("dim", [128, 256], ids=["d128", "d256"])
@pytest.mark.parametrize(
    ("tokens", "q_heads", "kv_heads", "layout", "block_size", "slot_dtype", "n2tgd", "nonfinite"),
    [
        pytest.param(0, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="empty"),
        pytest.param(1, 8, 1, "PA_NZ", 128, torch.int64, False, False, id="one-token"),
        pytest.param(1, 12, 3, "PA_NZ", 256, torch.int64, True, False, id="one-token-three-kv"),
        pytest.param(1, 20, 4, "PA_NZ", 256, torch.int32, True, False, id="one-token-partial-q"),
        pytest.param(1, 32, 4, "PA_NZ", 256, torch.int32, True, False, id="one-token-four-kv"),
        pytest.param(1, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="one-token-two-kv"),
        pytest.param(2, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="two-tokens"),
        pytest.param(17, 16, 2, "PA_NZ", 128, torch.int64, True, False, id="one-token-tail"),
        pytest.param(3, 16, 2, "PA_BBND", 256, torch.int32, False, True, id="nonfinite-qk"),
        # Even Q/K head counts allow paired D128 reductions. Exercise
        # separate scales on both rows and the odd-head fallback.
        pytest.param(3, 16, 2, "PA_NZ", 512, torch.int32, True, True, id="paired-nz-nonfinite"),
        pytest.param(129, 9, 3, "PA_NZ", 256, torch.int64, True, False, id="odd-qkv-tail"),
        pytest.param(65, 12, 3, "PA_BBND", 256, torch.int64, True, False, id="tile-tail"),
        pytest.param(8192, 16, 2, "PA_NZ", 512, torch.int32, False, False, id="prefill-8k-tnd"),
        pytest.param(131072, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="prefill-128k"),
        pytest.param(257, 8, 2, "PA_BNBD", 1024, torch.int32, False, False, id="bnbd"),
        pytest.param(16, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="decode"),
        pytest.param(44, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="pipelined-32-one-wave"),
        pytest.param(45, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="pipelined-32-tail"),
        pytest.param(64, 16, 2, "PA_NZ", 512, torch.int32, True, False, id="pipelined-32"),
        pytest.param(33, 16, 16, "PA_NZ", 128, torch.int64, False, False, id="max-kv-heads"),
        pytest.param(1793, 12, 6, "PA_NZ", 256, torch.int64, True, False, id="prefill-6kv"),
        pytest.param(1793, 14, 7, "PA_NZ", 256, torch.int64, True, False, id="prefill-7kv"),
        pytest.param(769, 32, 16, "PA_NZ", 256, torch.int64, True, False, id="prefill-16kv"),
        pytest.param(129, 12, 3, "PA_NZ", 256, torch.int32, True, False, id="partial-kv-heads"),
        # Exercise wide SIMT scatter with partial tokens across Vector
        # subblocks and a short final tile after the graph changes slots.
        pytest.param(2049, 24, 3, "PA_NZ", 256, torch.int64, True, False, id="scatter-3kv"),
        pytest.param(2055, 32, 4, "PA_NZ", 256, torch.int32, True, False, id="scatter-4kv"),
    ],
)
def test_qkv_rotate_quant_cache_accuracy(
    qkv_rotate_quant_cache,
    dim,
    tokens,
    q_heads,
    kv_heads,
    layout,
    block_size,
    slot_dtype,
    n2tgd,
    nonfinite,
):
    """Check eager and replayed outputs, including padding and untouched cache slots."""
    import torch_npu

    from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

    offset = 96
    page_half = (tokens + block_size - 1) // block_size + 2
    pages = 2 * page_half
    pitch = sum(mxfp4_packet_section_sizes(kv_heads, block_size, dim, dim)) + 128
    expected_storage = torch.full((offset + pages * pitch + 64,), 43, dtype=torch.int8)
    actual_storage = expected_storage.npu()
    ref_cache, cache = (
        mxfp4_paged_cache_views(
            tensor[offset:],
            pages,
            kv_heads,
            dim,
            dim,
            block_size,
            page_stride_bytes=pitch,
            layout=layout,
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
    scale_exponents = torch.arange(kv_heads * dim).reshape(kv_heads, dim) % 3 - 1
    v_scale_reciprocal = torch.exp2(-scale_exponents.float()).bfloat16().npu()
    slot_ids = torch.arange(block_size - 3, block_size - 3 + tokens, dtype=slot_dtype)
    slot_ids[11::47] = -1
    slots = slot_ids.npu()

    def invoke():
        return qkv_rotate_quant_cache(
            q,
            k,
            v,
            rotation,
            v_scale_reciprocal,
            slots,
            *cache,
            n2tgd,
            layout,
            v_rotation_t=v_rotation_t,
        )

    def check(result, assignments):
        assert result[0].dtype == result[1].dtype == torch.uint8
        assert all(torch_npu.get_npu_format(tensor) == ACL_FORMAT_FRACTAL_ND for tensor in result)
        # Keep the full operator launch and graph replay. Only the reference
        # is chunked to bound the FP32 intermediates for the 128K case.
        for start in range(0, tokens, 4096):
            part = slice(start, start + 4096)
            q_ref, qs_ref, k_ref, ks_ref, v_ref = reference_mxfp4_qkv(
                q[part], k[part], v[part], matrix, v_scale_reciprocal, v_matrix
            )
            reference_mxfp4_cache(
                ref_cache,
                layout,
                block_size,
                assignments[part],
                k_ref,
                v_ref,
                ks_ref,
            )
            if n2tgd:
                groups = q_heads // kv_heads
                qs_ref = qs_ref.view(-1, kv_heads, groups, dim // 64, 2).transpose(0, 1)
            actual_scales = result[1][:, part] if n2tgd else result[1][part]
            assert torch.equal(result[0][part].cpu(), q_ref)
            assert torch.equal(actual_scales.cpu(), qs_ref)
        assert torch.equal(actual_storage.cpu(), expected_storage)
        if nonfinite:
            q_scales = result[1].cpu()
            first_head = q_scales[0, :, 0] if n2tgd else q_scales[:, 0]
            assert torch.all(first_head == 255)

    if tokens == 0:
        q_packed, q_scales = invoke()
        assert q_packed.shape == (0, q_heads, dim // 2)
        assert q_scales.shape == (kv_heads, 0, q_heads // kv_heads, dim // 64, 2)
        assert q_packed.dtype == q_scales.dtype == torch.uint8
        assert torch.equal(actual_storage.cpu(), expected_storage)
        return

    if tokens == 8192:
        # Verify in-place writes on a side stream without a fourth cache view.
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            check(invoke(), slot_ids)
        torch.npu.current_stream().wait_stream(stream)
        expected_storage.fill_(43)
        actual_storage.fill_(43)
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
    if tokens == 1:
        # Invalid slots must leave all three cache views untouched.
        for invalid in (-1, pages * block_size):
            slots.fill_(invalid)
            actual_storage.fill_(43)
            graph.replay()
            assert torch.all(actual_storage.cpu() == 43)


@pytest.mark.parametrize("dim", [128, 256], ids=["d128", "d256"])
def test_qkv_rotate_quant_cache_scale_underflow(qkv_rotate_quant_cache, dim):
    """Check the E8M0 boundary on graph replay after an eager call."""
    import torch_npu

    from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views

    heads = 256 // dim
    # One BF16 magnitude per 32-channel group. At 0x01E8, amax / 7.25 first reaches 2^-126.
    bits = torch.tensor([0, 0x0168, 0x0169, 0x0180, 0x01E7, 0x01E8, 0x01E9, 0x40E8], dtype=torch.int16)
    x = bits.view(torch.bfloat16).repeat_interleave(32).reshape(1, heads, dim).npu()
    identity = torch.eye(dim, dtype=torch.bfloat16, device="npu")
    v_scale_reciprocal = torch.ones((heads, dim), dtype=torch.bfloat16, device="npu")
    slots = torch.zeros(1, dtype=torch.int32, device="npu")
    page_bytes = sum(mxfp4_packet_section_sizes(heads, 128, dim, dim))
    raw = torch.empty(page_bytes, dtype=torch.int8, device="npu")
    cache = mxfp4_paged_cache_views(raw, 1, heads, dim, dim, 128)
    rotation = identity.roll(1, dims=1)
    inputs = (x, x, x, identity, v_scale_reciprocal, slots, *cache, False, "PA_NZ")
    qkv_rotate_quant_cache(*inputs, v_rotation_t=rotation)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q, qs = qkv_rotate_quant_cache(*inputs, v_rotation_t=rotation)
    raw.zero_()
    graph.replay()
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
        ("head-size", "head width 128 or 256"),
        ("head-groups", "Q heads divisible by KV heads"),
        ("cpu-input", "requires NPU tensors"),
        ("zero-kv-heads", "Expected 1 to 16 KV heads, got 0"),
        ("kv-head-limit", "Expected 1 to 16 KV heads, got 17"),
        ("slot-dtype", "contiguous int32 or int64 slots"),
        ("layout", "Unsupported MXFP4 cache layout"),
        ("reciprocal-size", "V scale reciprocals"),
        ("overlapping-cache", "cache page payloads must not overlap"),
        ("v-rotation-shape", "V rotation requires a contiguous BF16"),
    ],
)
def test_qkv_rotate_quant_cache_invalid_parameter(request, invalid, message):
    # The CPU rejection case must run even without TorchNPU or TileLang.
    device = "cpu" if invalid == "cpu-input" else "npu"
    op = qkv.qkv_rotate_quant_cache if device == "cpu" else request.getfixturevalue("qkv_rotate_quant_cache")
    dim, block_size, pages, kv_heads = 256, 128, 2, 2
    q_heads = 5 if invalid == "head-groups" else 16
    if invalid == "kv-head-limit":
        q_heads, kv_heads = 34, 17
    q = torch.zeros((1, q_heads, dim), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((1, kv_heads, dim), dtype=torch.bfloat16, device=device)
    rotation = torch.eye(dim, dtype=torch.bfloat16, device=device)
    v_scale_reciprocal = torch.ones((kv_heads, dim), dtype=torch.bfloat16, device=device)
    slot_dtype = torch.int16 if invalid == "slot-dtype" else torch.int32
    slots = torch.zeros(1, dtype=slot_dtype, device=device)
    if device == "cpu":
        k_cache = torch.empty((pages, kv_heads, dim // 64, block_size, 32), dtype=torch.uint8)
        v_cache = torch.empty_like(k_cache)
        k_scale = torch.empty((pages, kv_heads, block_size // 16, dim // 64, 16, 2), dtype=torch.uint8)
    else:
        from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views

        pitch = sum(mxfp4_packet_section_sizes(kv_heads, block_size, dim, dim))
        raw = torch.empty(pages * pitch, dtype=torch.int8, device=device)
        k_cache, v_cache, k_scale = mxfp4_paged_cache_views(raw, pages, kv_heads, dim, dim, block_size)
    if invalid == "zero-kv-heads":
        kv = kv[:, :0]
    if invalid == "head-size":
        q, kv = q[..., :64], kv[..., :64]
    if invalid == "reciprocal-size":
        v_scale_reciprocal = v_scale_reciprocal[:-1]
    if invalid == "overlapping-cache":
        v_cache = k_cache
    layout = "unsupported" if invalid == "layout" else "PA_NZ"

    with pytest.raises(RuntimeError, match=message):
        op(
            q,
            kv,
            kv,
            rotation,
            v_scale_reciprocal,
            slots,
            k_cache,
            v_cache,
            k_scale,
            False,
            layout,
            v_rotation_t=rotation[:128] if invalid == "v-rotation-shape" else rotation.roll(1, dims=1),
        )


@pytest.mark.parametrize("dim", [128, 256], ids=["d128", "d256"])
@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("layout,single", [("PA_NZ", True), ("PA_NZ", False), ("PA_BBND", False), ("PA_BNBD", False)])
def test_sliced_inputs(qkv_rotate_quant_cache, dim, rotate, layout, single):
    """Check head offsets, page guard bytes, fragmented slots and optional V rotation."""
    from vllm_ascend.attention.attention_c4_mxfp import mxfp4_packet_section_sizes, mxfp4_paged_cache_views

    n = 1 if single else (513 if rotate else 2049)
    h, kv, b = 16, 2, 512
    window = 131072 if n > 1024 else 16384
    pages = 2 + window // b
    gen = torch.Generator().manual_seed(31)
    q, k, v = torch.randint(-6, 7, (n, h + 2 * kv, dim), generator=gen).bfloat16().npu().split((h, kv, kv), dim=1)
    matrix = signed_hadamard(dim).npu()
    vm = matrix.roll(1, dims=1) if rotate else None
    v_scale_reciprocal = torch.randn((kv, dim), generator=gen, dtype=torch.bfloat16).npu()
    if single:
        indices = torch.tensor([b + 63], dtype=torch.int32)
    else:
        # The first tile has contiguous endpoints but a shuffled interior.
        indices = torch.randperm(window - 64, generator=gen, dtype=torch.int32)[:n] + 64
        indices[:64] = torch.arange(64, dtype=torch.int32)
        indices[1], indices[2] = 2, 1
        indices[64:68] = torch.arange(window, window + 4, dtype=torch.int32)
        indices[68::29] = -1
        indices[-1] = pages * b
    pitch = sum(mxfp4_packet_section_sizes(kv, b, dim, dim)) + 128
    expected = torch.full((pages * pitch + 96,), 43, dtype=torch.int8)
    actual = expected.npu()

    def views(raw):
        return mxfp4_paged_cache_views(raw[64:], pages, kv, dim, dim, b, page_stride_bytes=pitch, layout=layout)

    slots = indices.npu()
    inputs = (q, k, v, matrix.T.contiguous().bfloat16(), v_scale_reciprocal, slots, *views(actual))
    v_rotation_t = vm.T.contiguous().bfloat16() if rotate else None

    def invoke():
        return qkv_rotate_quant_cache(*inputs, True, layout, v_rotation_t=v_rotation_t)

    def check(result, mapping):
        q_ref, qs_ref, k_ref, ks_ref, v_ref = reference_mxfp4_qkv(q, k, v, matrix, v_scale_reciprocal, vm)
        reference_mxfp4_cache(views(expected), layout, b, mapping, k_ref, v_ref, ks_ref)
        assert torch.equal(result[0].cpu(), q_ref)
        assert torch.equal(result[1].cpu(), qs_ref.view(n, kv, h // kv, dim // 64, 2).transpose(0, 1))
        assert torch.equal(actual.cpu(), expected)

    check(invoke(), indices)
    if single or not rotate:
        # Change both V and the destination page after capture.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = invoke()
        dense = torch.arange(n, dtype=torch.int32)
        slots.copy_(dense)
        v.copy_(torch.randint(-6, 7, v.shape, generator=gen).bfloat16().npu())
        expected.fill_(43)
        actual.fill_(43)
        graph.replay()
        check(result, dense)
        if single:
            slots.fill_(-1)
            actual.fill_(43)
            graph.replay()
            assert torch.all(actual.cpu() == 43)
