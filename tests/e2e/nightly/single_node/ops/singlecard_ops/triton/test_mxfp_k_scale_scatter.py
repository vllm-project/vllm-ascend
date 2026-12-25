# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Packed K-scale writes must preserve bytes owned by other requests."""

import ctypes
from unittest import TestCase
from unittest.mock import MagicMock

import pytest
import torch
import torch_npu

from vllm_ascend.attention.attention_c8_mxfp import (
    MXFP_K_SCALE_NZ_TOKEN_FRAG,
    MXFP_KV_SCALE_GROUP_SIZE,
    mxfp_k_scale_slot_index,
    mxfp_packet_size_bytes,
    mxfp_paged_cache_views,
    scatter_mxfp_k_scale_cache,
    scatter_mxfp_pa_nz_kv_cache,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mxfp_k_scale import _scatter_k_scale_kernel


def _write_reference(raw, slots, values, blocks, heads, pitch, offset):
    cache = mxfp_paged_cache_views(raw[offset:], blocks, heads, 256, 256, 512, page_stride_bytes=pitch)[1]
    cache[slots // 512, :, slots % 512 // 16, :, slots % 16, :] = values


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "heads,padding,tokens",
    [
        (1, 0, 1),
        (2, 256, 1),
        (1, 0, 64),
        (1, 256, 64),
        (2, 0, 64),
        (2, 256, 64),
        (1, 256, 65),
        (2, 0, 65),
    ],
)
@pytest.mark.parametrize("offset", [0, 4096])
@pytest.mark.parametrize("noncontiguous_source", [False, True])
def test_scatter_matches_reference_and_graph_replay(heads, padding, offset, noncontiguous_source, tokens):
    blocks, dim = 32, 256
    pitch = mxfp_packet_size_bytes(heads, 512, dim, dim) + padding
    raw = torch.full((offset + blocks * pitch,), 13, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw[offset:], blocks, heads, dim, dim, 512, page_stride_bytes=pitch)[1]
    expected = raw.cpu()
    slots = torch.arange(tokens, dtype=torch.int64) * 73 + 512
    indices = mxfp_k_scale_slot_index(slots.npu(), 512)
    values = torch.arange(tokens * heads * 8, dtype=torch.int32).remainder(251).to(torch.uint8)
    values = values.reshape(tokens, heads, dim // 64, 2)
    if noncontiguous_source:
        backing = torch.empty((*values.shape[:-1], 4), dtype=torch.uint8, device="npu")
        source_bytes = backing[..., ::2]
        source_bytes.copy_(values.npu())
    else:
        source_bytes = values.npu()
    source = source_bytes.view(torch.float8_e8m0fnu) if offset else source_bytes
    _write_reference(expected, slots, values, blocks, heads, pitch, offset)
    scatter_mxfp_k_scale_cache(source, cache, indices)
    torch.npu.synchronize()
    # Compare the complete allocation, including other cache components and padding.
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        scatter_mxfp_k_scale_cache(source, cache, indices)
    new_slots = slots + 19
    indices[0].copy_((new_slots // 512).npu())
    indices[1].copy_((new_slots % 512 // 16).npu())
    indices[2].copy_((new_slots % 16).npu())
    new_values = values + 1
    source_bytes.copy_(new_values.npu())
    _write_reference(expected, new_slots, new_values, blocks, heads, pitch, offset)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("heads", [1, 2])
def test_token_counts_reuse_compilation(heads, monkeypatch):
    """Changing token counts must preserve bytes and reuse the compiled kernel."""
    blocks, dim, max_tokens = 4, 256, 129
    pitch = mxfp_packet_size_bytes(heads, 512, dim, dim)
    raw = torch.full((blocks * pitch,), 13, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, blocks, heads, dim, dim, 512)[1]
    expected = raw.cpu()
    slots = torch.arange(max_tokens, dtype=torch.int64) * 7 + 512
    indices = mxfp_k_scale_slot_index(slots.npu(), 512)
    values = torch.arange(max_tokens * heads * 8, dtype=torch.int32).remainder(251).to(torch.uint8)
    values = values.reshape(max_tokens, heads, dim // 64, 2)
    source = values.npu()
    compile_events = []
    original_compile = _scatter_k_scale_kernel._do_compile

    def record_compile(*args, **kwargs):
        compile_events.append(args[0])
        return original_compile(*args, **kwargs)

    monkeypatch.setattr(_scatter_k_scale_kernel, "_do_compile", record_compile)
    first_count = None
    for tokens in (1, 2, 31, 32, 33, 63, 64, 65, 129):
        # Prefix slices keep pointer specializations and layout strides fixed.
        scatter_mxfp_k_scale_cache(source[:tokens], cache, tuple(index[:tokens] for index in indices))
        torch.npu.synchronize()
        _write_reference(expected, slots[:tokens], values[:tokens], blocks, heads, pitch, 0)
        torch.testing.assert_close(raw.cpu(), expected, rtol=0, atol=0)
        if first_count is None:
            first_count = len(compile_events)
        assert len(compile_events) == first_count, (tokens, compile_events)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_empty_scatter_preserves_cache():
    raw = torch.full((2 * mxfp_packet_size_bytes(1, 512, 256, 256),), 13, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, 2, 1, 256, 256, 512)[1]
    before = raw.cpu()
    indices = mxfp_k_scale_slot_index(torch.empty(0, dtype=torch.int64, device="npu"), 512)
    scatter_mxfp_k_scale_cache(torch.empty((0, 1, 4, 2), dtype=torch.uint8, device="npu"), cache, indices)
    torch.testing.assert_close(raw.cpu(), before, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("source_tokens", [0, 1, 3])
def test_mismatched_source_size_is_rejected_before_launch(heads, source_tokens, monkeypatch):
    blocks, dim = 2, 256
    raw = torch.full((blocks * mxfp_packet_size_bytes(heads, 512, dim, dim),), 13, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, blocks, heads, dim, dim, 512)[1]
    before = raw.cpu()
    slots = torch.tensor([512, 527], dtype=torch.int64, device="npu")
    indices = mxfp_k_scale_slot_index(slots, 512)
    source = torch.full((source_tokens, heads, dim // 64, 2), 120, dtype=torch.uint8, device="npu")
    kernel = MagicMock()
    monkeypatch.setattr("vllm_ascend.ops.triton.mxfp_k_scale._scatter_k_scale_kernel", kernel)

    message = f"K-scale source contains {source.numel()} elements; expected {2 * heads * 8}."
    with pytest.raises(ValueError, match=message):
        scatter_mxfp_k_scale_cache(source, cache, indices)

    kernel.__getitem__.assert_not_called()
    torch.testing.assert_close(raw.cpu(), before, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_graph_scatter_preserves_concurrent_transfer_to_unselected_page():
    acl = pytest.importorskip("acl")
    blocks, heads, dim, tokens = 2048, 2, 256, 32
    pitch = mxfp_packet_size_bytes(heads, 512, dim, dim)
    raw = torch.zeros(blocks * pitch, dtype=torch.int8, device="npu")
    cache = mxfp_paged_cache_views(raw, blocks, heads, dim, dim, 512)[1]
    indices = mxfp_k_scale_slot_index(torch.arange(tokens, dtype=torch.int64, device="npu") * 11 + 512, 512)
    source = torch.full((tokens, heads, dim // 64, 2), 120, dtype=torch.uint8, device="npu")
    marker_bytes = 4096
    # The scatter addresses block 1; SDMA writes directly into block 50.
    marker_address = cache.data_ptr() + 50 * cache.stride(0)
    byte_offset = marker_address - raw.data_ptr()
    assert byte_offset + marker_bytes <= raw.numel()
    max_delay_bytes = 1 << 24
    resources = []

    def allocate(allocate_fn, release_fn, *args):
        resource, status = allocate_fn(*args)
        assert status == 0
        resources.append((release_fn, resource))
        return resource

    try:
        host_marker = allocate(acl.rt.malloc_host, acl.rt.free_host, marker_bytes)
        ctypes.memset(host_marker, 69, marker_bytes)
        host_delay = allocate(acl.rt.malloc_host, acl.rt.free_host, max_delay_bytes)
        ctypes.memset(host_delay, 0, max_delay_bytes)
        device_delay = allocate(acl.rt.malloc, acl.rt.free, max_delay_bytes, 0)
        stream = allocate(acl.rt.create_stream, acl.rt.destroy_stream)
        read_buffer = ctypes.create_string_buffer(marker_bytes)
        for _ in range(2):
            scatter_mxfp_k_scale_cache(source, cache, indices)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            scatter_mxfp_k_scale_cache(source, cache, indices)
        for writer_first in (False, True):
            for delay_bytes in (0, 1 << 18, 1 << 20, 1 << 22, 1 << 24):
                for _ in range(4):
                    raw[byte_offset : byte_offset + marker_bytes].zero_()
                    torch.npu.synchronize()

                    def write_marker(delay_bytes=delay_bytes):
                        if delay_bytes:
                            assert (
                                acl.rt.memcpy_async(device_delay, max_delay_bytes, host_delay, delay_bytes, 1, stream)
                                == 0
                            )
                        assert (
                            acl.rt.memcpy_async(marker_address, marker_bytes, host_marker, marker_bytes, 1, stream) == 0
                        )

                    if writer_first:
                        write_marker()
                        graph.replay()
                    else:
                        graph.replay()
                        write_marker()
                    assert acl.rt.synchronize_stream(stream) == 0
                    torch.npu.synchronize()
                    assert (
                        acl.rt.memcpy(ctypes.addressof(read_buffer), marker_bytes, marker_address, marker_bytes, 2) == 0
                    )
                    assert read_buffer.raw == bytes([69]) * marker_bytes
    finally:
        for release, resource in reversed(resources):
            release(resource)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_scatter_preserves_unselected_dense_view_elements():
    cache = torch.full((3, 2, 2, 4, 16, 2), 13, dtype=torch.uint8, device="npu")
    expected = cache.cpu()
    slots = (torch.tensor([1, 2]), torch.tensor([0, 1]), torch.tensor([3, 9]))
    values = torch.arange(32, dtype=torch.uint8).reshape(2, 2, 4, 2)
    expected[1, :, 0, :, 3, :] = values[0]
    expected[2, :, 1, :, 9, :] = values[1]
    scatter_mxfp_k_scale_cache(values.npu(), cache, tuple(index.npu() for index in slots))
    torch.npu.synchronize()
    torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)


class TestKScaleScatterPadding(TestCase):
    """Preserve the former CPU scatter coverage with real NPU writes."""

    def setUp(self):
        torch.manual_seed(0)
        self.block_size = 512
        self.num_kv_heads = 2
        self.head_dim = MXFP_KV_SCALE_GROUP_SIZE
        self.key_scale_cache = torch.zeros(
            (
                2,
                self.num_kv_heads,
                self.block_size // MXFP_K_SCALE_NZ_TOKEN_FRAG,
                self.head_dim // MXFP_KV_SCALE_GROUP_SIZE,
                MXFP_K_SCALE_NZ_TOKEN_FRAG,
                2,
            ),
            dtype=torch.uint8,
            device="npu",
        )

    def _at(self, slot):
        """(block, seg, frag) coordinates of a slot in the PA_NZ cache."""
        block, offset = slot // self.block_size, slot % self.block_size
        return block, offset // MXFP_K_SCALE_NZ_TOKEN_FRAG, offset % MXFP_K_SCALE_NZ_TOKEN_FRAG

    def _scatter(self, key_scale, slot_mapping, cache=None):
        cache = self.key_scale_cache if cache is None else cache
        indices = mxfp_k_scale_slot_index(slot_mapping.npu(), self.block_size)
        scatter_mxfp_k_scale_cache(key_scale.npu(), cache, indices)
        torch.npu.synchronize()
        return cache.cpu()

    def _read_modify_write_reference(self, key_scale, slot_mapping, cache):
        """The scatter this replaced: padded rows rewrite what they read."""
        cache = cache.cpu()
        slots = slot_mapping.to(torch.long)
        valid = slots >= 0
        safe = torch.where(valid, slots, torch.zeros_like(slots))
        block, offset = safe // self.block_size, safe % self.block_size
        seg, frag = offset // MXFP_K_SCALE_NZ_TOKEN_FRAG, offset % MXFP_K_SCALE_NZ_TOKEN_FRAG
        cached = cache[block, :, seg, :, frag, :]
        cache[block, :, seg, :, frag, :] = torch.where(valid.view(-1, 1, 1, 1), key_scale, cached)
        return cache

    def _without_null_slot(self, cache):
        cache = cache.clone()
        block, seg, frag = self._at(0)
        cache[block, :, seg, :, frag] = 0
        return cache

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_scatter_valid_and_padded_slots(self):
        key_scale = torch.full((3, self.num_kv_heads, 1, 2), 130, dtype=torch.uint8)
        key_scale[2] = 77  # the padded row's own (meaningless) scale
        # slot 2 -> block 0, offset 2; slot 513 -> block 1, offset 1; -1 -> padding.
        self._scatter(key_scale, torch.tensor([2, 513, -1], dtype=torch.int64))

        block, seg, frag = self._at(2)
        self.assertTrue(torch.all(self.key_scale_cache[block, :, seg, :, frag] == 130))
        block, seg, frag = self._at(513)
        self.assertTrue(torch.all(self.key_scale_cache[block, :, seg, :, frag] == 130))
        # The padded row is parked on the null block's slot 0 ...
        block, seg, frag = self._at(0)
        self.assertTrue(torch.all(self.key_scale_cache[block, :, seg, :, frag] == 77))
        # ... and neighbours of every written slot stay untouched.
        for slot in (1, 3, 512, 514):
            block, seg, frag = self._at(slot)
            self.assertTrue(torch.all(self.key_scale_cache[block, :, seg, :, frag] == 0))

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_scatter_all_padding_rows_touch_only_the_null_slot(self):
        """A pure-padding batch (all -1, e.g. a dummy run) must leave every
        slot a request can own alone."""
        key_scale = torch.full((2, self.num_kv_heads, 1, 2), 130, dtype=torch.uint8)
        self._scatter(key_scale, torch.tensor([-1, -1], dtype=torch.int64))
        self.assertTrue(torch.all(self._without_null_slot(self.key_scale_cache) == 0))

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_scatter_padding_and_real_at_nonzero_slot_coexist(self):
        key_scale = torch.zeros((2, self.num_kv_heads, 1, 2), dtype=torch.uint8)
        key_scale[0] = 200  # real token at slot 3
        key_scale[1] = 77  # padding row
        self._scatter(key_scale, torch.tensor([3, -1], dtype=torch.int64))

        block, seg, frag = self._at(3)
        self.assertTrue(torch.all(self.key_scale_cache[block, :, seg, :, frag] == 200))
        expected = torch.zeros_like(self.key_scale_cache)
        expected[block, :, seg, :, frag] = 200
        self.assertTrue(torch.equal(self._without_null_slot(self.key_scale_cache), expected))

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_prefill_shaped_batch_is_bit_identical_to_the_read_modify_write(self):
        # Eager batches are sliced to num_actual_tokens, so they carry no -1
        # rows and the old read + select was an identity there.
        slots = torch.randperm(2 * self.block_size)[:300]
        key_scale = torch.randint(1, 255, (300, self.num_kv_heads, 1, 2), dtype=torch.uint8)
        new = self._scatter(key_scale, slots, torch.zeros_like(self.key_scale_cache))
        old = self._read_modify_write_reference(key_scale, slots, torch.zeros_like(self.key_scale_cache))
        self.assertTrue(torch.equal(new, old))

    @pytest.mark.skipif(
        get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
        reason="Requires Ascend A2/A3/A5",
    )
    def test_padded_decode_batch_differs_only_in_the_null_slot(self):
        # FULL-graph replays pad the batch up to the captured size with -1.
        # Real slots start past block 0: the pool never hands block 0 out.
        real = self.block_size + torch.randperm(self.block_size)[:5]
        slots = torch.cat([real, torch.full((11,), -1)])
        key_scale = torch.randint(1, 255, (16, self.num_kv_heads, 1, 2), dtype=torch.uint8)
        new = self._scatter(key_scale, slots, torch.zeros_like(self.key_scale_cache))
        old = self._read_modify_write_reference(key_scale, slots, torch.zeros_like(self.key_scale_cache))
        self.assertFalse(torch.equal(new, old))
        self.assertTrue(torch.equal(self._without_null_slot(new), self._without_null_slot(old)))


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("tokens", [1, 7, 17, 128])
def test_qwen_c8_preparation_and_gate(heads, decode, tokens):
    from vllm_ascend.ops.triton.qwen_c8 import gate_qfa_output, prepare_qfa, sanitize_qfa_lengths

    blocks = 4
    pitch = mxfp_packet_size_bytes(heads, 512, 256, 256) + 256
    raw = torch.full((blocks * pitch,), 13, device="npu", dtype=torch.int8)
    reference = raw.clone()
    cache, expected = [
        mxfp_paged_cache_views(buf, blocks, heads, 256, 256, 512, page_stride_bytes=pitch)
        for buf in (raw, reference)
    ]
    q, k, v = [torch.randn(tokens, n, 256, dtype=torch.bfloat16, device="npu") for n in (heads * 8, heads, heads)]
    q[0, 0, :32].zero_()
    k[0, 0, :32].zero_()
    reciprocal = torch.linspace(0.5, 2.0, heads * 256, dtype=torch.bfloat16, device="npu")
    slots = torch.arange(tokens, dtype=torch.int32, device="npu") + 1023
    if tokens > 1:
        slots[-1] = -1
    if not decode:
        # Native TND preparation must see an untouched cache.
        assert prepare_qfa(q, k, v, reciprocal, slots, cache, decode) is None
        assert torch.equal(raw, reference)

    gate = torch.randn_like(q)
    output = torch.empty_like(q)
    starts = torch.tensor([0, tokens, -1, 0], dtype=torch.int32, device="npu")
    lengths = torch.tensor([20, 0, -1], dtype=torch.int32, device="npu")

    def run():
        result = prepare_qfa(q, k, v, reciprocal, slots, cache, decode)
        gate_qfa_output(q, gate, output)
        return result, sanitize_qfa_lengths(starts, lengths, tokens)

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result, (cu, kv) = run()
    for iteration in range(2):
        if iteration:
            slots[0] = 1536
            q.neg_()
            k.neg_()
            v.neg_()
            starts[1] = 0
            starts[2] = tokens
            lengths.add_(4)
        raw.fill_(13)
        reference.fill_(13)
        graph.replay()
        if decode:
            quant_q, scales = result
            q_ref, qs = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch.float8_e4m3fn)
            k_ref, ks = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
            v_ref = torch_npu.npu_quantize(v.flatten(1), reciprocal, None, torch.float8_e4m3fn, -1, False)
            scatter_mxfp_pa_nz_kv_cache(k_ref, v_ref.view_as(v), expected[0], expected[2], slots)
            live = tokens - int(tokens > 1)
            scatter_mxfp_k_scale_cache(
                ks[:live].view(torch.uint8), expected[1], mxfp_k_scale_slot_index(slots[:live], 512)
            )
            qs = qs.view(torch.uint8)
            qs = qs.view(tokens, heads, 8, 4, 2).transpose(0, 1).contiguous()
            assert torch.equal(quant_q.view(torch.uint8), q_ref.view(torch.uint8))
            assert torch.equal(scales, qs)
        assert torch.equal(raw, reference)
        torch.testing.assert_close(output, q * gate.sigmoid(), atol=0.015625, rtol=0.01)
        assert torch.equal(cu.cpu(), starts.cpu().clamp(0, tokens).cummax(0).values)
        assert torch.equal(kv.cpu(), lengths.cpu().clamp(min=1))
