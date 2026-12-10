# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import MagicMock

import pytest
import torch

from tests.ut.base import PytestBase
from vllm_ascend.ops.triton.qfa_kv_scatter import (
    scatter_k_descale,
    scatter_kv_payload,
    scatter_qfa_kv,
)

MODULE = "vllm_ascend.ops.triton.qfa_kv_scatter"
HEADS, BLOCKS, DIM, BLOCK_SIZE = 2, 4, 256, 128


def _payload_cache(heads: int, blocks: int) -> torch.Tensor:
    frags = DIM // 32
    k_elems = heads * BLOCK_SIZE * DIM
    kd_bytes = 4 * heads * BLOCK_SIZE
    pitch = 2 * k_elems + kd_bytes
    shape = (blocks, heads, frags, BLOCK_SIZE, 32)
    tail, inner = [], 1
    for d in reversed(shape[1:]):
        tail.append(inner)
        inner *= d
    tail.reverse()
    raw = torch.empty(blocks * pitch, dtype=torch.int8)
    return torch.as_strided(raw, shape, (pitch, *tail))


def _descale_cache(heads: int, blocks: int) -> torch.Tensor:
    k_elems = heads * BLOCK_SIZE * DIM
    kd_bytes = 4 * heads * BLOCK_SIZE
    pitch = 2 * k_elems + kd_bytes
    raw = torch.empty(blocks * pitch, dtype=torch.int8)
    return torch.as_strided(
        raw.view(torch.float32),
        (blocks, heads, BLOCK_SIZE),
        (pitch // 4, BLOCK_SIZE, 1),
        storage_offset=k_elems // 4,
    )


def _slot_index(tokens: int):
    return (torch.arange(tokens), torch.arange(tokens) % BLOCK_SIZE)


class TestQfaScatterDispatch(PytestBase):
    def test_nonempty_payload_launches_with_token_head_grid(self, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_kv_payload_kernel", kernel)
        tokens = 3
        payload = torch.ones(tokens, HEADS, DIM, dtype=torch.int8)
        cache = _payload_cache(HEADS, BLOCKS)
        scatter_kv_payload(payload, cache, _slot_index(tokens))
        kernel.__getitem__.assert_called_once_with((tokens * HEADS,))
        kernel.__getitem__.return_value.assert_called_once()
        launch_args = kernel.__getitem__.return_value.call_args.args
        assert torch.equal(launch_args[0], payload.view(torch.int8).view(-1))

    def test_nonempty_descale_launches_with_token_grid(self, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_k_descale_kernel", kernel)
        tokens = 3
        source = torch.ones(tokens, HEADS, dtype=torch.float32)
        cache = _descale_cache(HEADS, BLOCKS)
        scatter_k_descale(source, cache, _slot_index(tokens))
        kernel.__getitem__.assert_called_once_with((tokens,))
        kernel.__getitem__.return_value.assert_called_once()
        launch_args = kernel.__getitem__.return_value.call_args.args
        assert torch.equal(launch_args[0], source)

    def test_payload_grid_is_capped_at_65535(self, monkeypatch):
        # A2/A3 caps a 1D grid at 65535 programs; 40000 tokens x 2 heads
        # exceeds it, so the wrapper clamps the grid and the kernel strides.
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_kv_payload_kernel", kernel)
        tokens = 40000
        payload = torch.zeros(tokens, HEADS, DIM, dtype=torch.int8)
        cache = _payload_cache(HEADS, BLOCKS)
        scatter_kv_payload(payload, cache, _slot_index(tokens))
        kernel.__getitem__.assert_called_once_with((65535,))

    def test_descale_grid_is_capped_at_65535(self, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_k_descale_kernel", kernel)
        tokens = 70000
        source = torch.zeros(tokens, HEADS, dtype=torch.float32)
        cache = _descale_cache(HEADS, BLOCKS)
        scatter_k_descale(source, cache, _slot_index(tokens))
        kernel.__getitem__.assert_called_once_with((65535,))

    @pytest.mark.parametrize("wrapper", ["payload", "descale"])
    def test_empty_batch_returns_without_launch(self, wrapper, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(
            f"{MODULE}._scatter_kv_payload_kernel" if wrapper == "payload" else f"{MODULE}._scatter_k_descale_kernel",
            kernel,
        )
        cache = _payload_cache(HEADS, BLOCKS) if wrapper == "payload" else _descale_cache(HEADS, BLOCKS)
        source = (
            torch.empty(0, HEADS, DIM, dtype=torch.int8)
            if wrapper == "payload"
            else torch.empty(0, HEADS, dtype=torch.float32)
        )
        scatter = scatter_kv_payload if wrapper == "payload" else scatter_k_descale
        scatter(source, cache, _slot_index(0))
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("wrapper", ["payload", "descale"])
    def test_mismatched_source_size_is_rejected_before_launch(self, wrapper, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(
            f"{MODULE}._scatter_kv_payload_kernel" if wrapper == "payload" else f"{MODULE}._scatter_k_descale_kernel",
            kernel,
        )
        tokens = 2
        if wrapper == "payload":
            source = torch.ones(tokens + 1, HEADS, DIM, dtype=torch.int8)
            scatter = scatter_kv_payload
            cache = _payload_cache(HEADS, BLOCKS)
            message = f"KV payload contains {source.numel()} elements; expected {tokens * HEADS * DIM}."
        else:
            source = torch.ones(tokens + 1, HEADS, dtype=torch.float32)
            scatter = scatter_k_descale
            cache = _descale_cache(HEADS, BLOCKS)
            message = f"K descale contains {source.numel()} elements; expected {tokens * HEADS}."
        with pytest.raises(ValueError, match=message):
            scatter(source, cache, _slot_index(tokens))
        kernel.__getitem__.assert_not_called()

    def test_non_pow2_heads_are_rejected(self, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_kv_payload_kernel", kernel)
        payload = torch.ones(1, 3, DIM, dtype=torch.int8)
        cache = _payload_cache(3, BLOCKS)
        with pytest.raises(ValueError, match="power-of-two"):
            scatter_kv_payload(payload, cache, _slot_index(1))
        kernel.__getitem__.assert_not_called()

    def test_non_unit_lane_stride_is_rejected_before_launch(self, monkeypatch):
        # The kernel adds lane offsets directly, so the view's last axis must
        # be unit-stride; the wrapper validates the contract (review finding).
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_kv_payload_kernel", kernel)
        cache = _payload_cache(HEADS, BLOCKS)
        strided = torch.as_strided(cache, cache.shape, (*cache.stride()[:-1], 2))
        payload = torch.ones(1, HEADS, DIM, dtype=torch.int8)
        with pytest.raises(ValueError, match="contiguous bytes"):
            scatter_kv_payload(payload, strided, _slot_index(1))
        kernel.__getitem__.assert_not_called()

    def test_short_lane_axis_is_rejected_before_launch(self, monkeypatch):
        kernel = MagicMock()
        monkeypatch.setattr(f"{MODULE}._scatter_kv_payload_kernel", kernel)
        k_elems = HEADS * BLOCK_SIZE * DIM
        pitch = 2 * k_elems + 4 * HEADS * BLOCK_SIZE
        shape = (BLOCKS, HEADS, DIM // 32, BLOCK_SIZE, 16)
        tail, inner = [], 1
        for d in reversed(shape[1:]):
            tail.append(inner)
            inner *= d
        tail.reverse()
        raw = torch.empty(BLOCKS * pitch, dtype=torch.int8)
        cache = torch.as_strided(raw, shape, (pitch, *tail))
        payload = torch.ones(1, HEADS, DIM, dtype=torch.int8)
        with pytest.raises(ValueError, match="contiguous bytes"):
            scatter_kv_payload(payload, cache, _slot_index(1))
        kernel.__getitem__.assert_not_called()


def _fused_cache(heads=HEADS):
    return _payload_cache(heads, BLOCKS), _descale_cache(heads, BLOCKS), _payload_cache(heads, BLOCKS)


def _inputs(tokens, heads=HEADS):
    return (
        torch.empty(tokens, heads, DIM, dtype=torch.int8),
        torch.empty(tokens, heads, DIM, dtype=torch.int8),
        torch.empty(tokens, heads, dtype=torch.float32),
    )


@pytest.fixture
def kernel(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(f"{MODULE}._scatter_qfa_kv_kernel", mock)
    return mock


class TestFusedQfaScatterDispatch:
    @pytest.mark.parametrize("tokens,grid", [(3, 6), (40000, 65535)])
    def test_launches_once_with_token_head_grid(self, tokens, grid, kernel):
        sources = _inputs(tokens)
        cache = _fused_cache()
        indices = _slot_index(tokens)
        scatter_qfa_kv(*sources, cache, indices)

        kernel.__getitem__.assert_called_once_with((grid,))
        launch = kernel.__getitem__.return_value
        launch.assert_called_once()
        expected_tensors = (*sources, cache[0], cache[2], cache[1], *indices)
        assert [tensor.data_ptr() for tensor in launch.call_args.args[:8]] == [
            tensor.data_ptr() for tensor in expected_tensors
        ]
        assert launch.call_args.args[8:] == (
            tokens,
            HEADS,
            DIM // 32,
            *cache[0].stride()[:4],
            *cache[1].stride()[:3],
            1,
            1,
        )

    def test_empty_batch_returns_without_launch(self, kernel):
        scatter_qfa_kv(*_inputs(0), _fused_cache(), _slot_index(0))
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("pages,positions", [(0, 1), (1, 0), (2, 1)])
    def test_mismatched_index_lengths_are_rejected_before_launch(self, pages, positions, kernel):
        indices = (torch.arange(pages), torch.arange(positions))
        with pytest.raises(ValueError, match="same length"):
            scatter_qfa_kv(*_inputs(pages), _fused_cache(), indices)
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("bad_input", [0, 1, 2])
    def test_mismatched_source_size_is_rejected_before_launch(self, bad_input, kernel):
        sources = list(_inputs(2))
        sources[bad_input] = _inputs(3)[bad_input]
        expected_error = "K descale" if bad_input == 2 else "K and V payloads"
        with pytest.raises(ValueError, match=expected_error):
            scatter_qfa_kv(*sources, _fused_cache(), _slot_index(2))
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("index,dtype", [(0, torch.uint8), (1, torch.float16), (2, torch.float16)])
    def test_wrong_source_dtype_is_rejected_before_launch(self, index, dtype, kernel):
        sources = list(_inputs(3))
        sources[index] = sources[index].to(dtype)
        with pytest.raises(ValueError, match="payloads must each be INT8|descale must be FP32"):
            scatter_qfa_kv(*sources, _fused_cache(), _slot_index(3))
        kernel.__getitem__.assert_not_called()

    def test_axis_reordering_with_same_element_count_is_rejected(self, kernel):
        k, v, kd = _inputs(3)
        with pytest.raises(ValueError, match="K and V payloads"):
            scatter_qfa_kv(k.transpose(0, 1), v, kd, _fused_cache(), _slot_index(3))
        kernel.__getitem__.assert_not_called()

    def test_non_pow2_heads_are_rejected(self, kernel):
        with pytest.raises(ValueError, match="power-of-two"):
            scatter_qfa_kv(*_inputs(1, 3), _fused_cache(3), _slot_index(1))
        kernel.__getitem__.assert_not_called()

    @pytest.mark.parametrize("bad_lane", ["short", "wide_stride"])
    def test_bad_cache_lane_rejected(self, bad_lane, kernel):
        k, kd, v = _fused_cache()
        k = k[..., :16] if bad_lane == "short" else torch.as_strided(k, k.shape, (*k.stride()[:-1], 2))
        with pytest.raises(ValueError, match="contiguous bytes"):
            scatter_qfa_kv(*_inputs(1), (k, kd, v), _slot_index(1))
        kernel.__getitem__.assert_not_called()

    def test_mismatched_cache_views_rejected(self, kernel):
        k, kd, v = _fused_cache()
        v = v.contiguous()
        with pytest.raises(ValueError, match="matching shapes and strides"):
            scatter_qfa_kv(*_inputs(1), (k, kd, v), _slot_index(1))
        kernel.__getitem__.assert_not_called()
