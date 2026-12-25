# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for request-major sampling masks on Ascend."""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.sample.output import MAX_COMPACT_SUPPORT, SamplingMaskTensors

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample import sampling_mask as sampling_mask_module
from vllm_ascend.ops.triton.sample.sampling_mask import sampling_mask_from_logits_npu
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING or not vllm_version_is("0.35.0"):
    from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p
else:
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p


def _from_logits(logits, num_sampled_tokens, max_num_kept=512, cu_num_logits=None, rows_per_request=1):
    if cu_num_logits is None:
        cu_num_logits = torch.arange(len(num_sampled_tokens) + 1, dtype=torch.int32, device=logits.device)
    return sampling_mask_from_logits_npu(
        logits,
        cu_num_logits,
        num_sampled_tokens,
        max_num_kept,
        rows_per_request,
    )


def _assert_compact_ids(cpu_tensors, expected_rows):
    width = cpu_tensors.token_ids.shape[1]
    for row, expected in enumerate(expected_rows):
        prefix = expected[:width]
        assert cpu_tensors.token_ids[row, : len(prefix)].tolist() == prefix


def _to_nested_list(tensors, num_sampled_tokens, max_num_kept, expected_rows=None):
    cpu_tensors = tensors.to_cpu_nonblocking()
    torch.npu.synchronize()
    width = min(max_num_kept, tensors.vocab_size, MAX_COMPACT_SUPPORT)
    assert tensors.token_ids.shape == (len(num_sampled_tokens) * tensors.rows_per_request, width)
    if expected_rows is not None:
        _assert_compact_ids(cpu_tensors, expected_rows)
    return cpu_tensors.tolists(num_sampled_tokens.cpu().numpy()).to_nested_list()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("max_num_kept", [512, 20_001])
def test_sampling_mask_matches_finite_support(max_num_kept):
    """Cover the support sizes and fallback boundaries used by upstream."""
    init_device_properties_triton()

    vocab_size = 20_001
    sizes = [0, 1, 7, 511, 512, 513, 2048, 2053, vocab_size, 40, 3]
    generator = torch.Generator().manual_seed(0)
    logits = torch.full((len(sizes), vocab_size), -float("inf"))
    expected = []
    for row, size in enumerate(sizes):
        kept = torch.randperm(vocab_size, generator=generator)[:size].sort().values
        logits[row, kept] = torch.randn(size, generator=generator)
        expected.append(kept.tolist())

    num_sampled = torch.ones(len(sizes), dtype=torch.int32)
    num_sampled[[1, 9]] = 0
    num_sampled[-1] = 1
    expected[1] = expected[9] = []
    sampled_flags = num_sampled.tolist()

    tensors = _from_logits(
        logits.to("npu"),
        num_sampled.to("npu"),
        max_num_kept=max_num_kept,
    )
    torch.testing.assert_close(
        tensors.counts,
        torch.tensor(
            [size if sampled else 0 for size, sampled in zip(sizes, sampled_flags)],
            dtype=torch.int32,
            device="npu",
        ),
        rtol=0,
        atol=0,
    )

    width = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    assert any(0 < len(row) <= width for row in expected)
    assert any(len(row) > width for row in expected)
    result = _to_nested_list(tensors, num_sampled, max_num_kept, expected)
    assert result == expected


def _ragged_logits(vocab_size, rows_per_request, strided=False):
    spans = [rows_per_request + 2, rows_per_request, rows_per_request + 3, 0]
    cu = np.array([2, *[2 + sum(spans[:i]) for i in range(1, 5)]], dtype=np.int32)
    sampled = np.array([rows_per_request, rows_per_request - 1, 0, 0], dtype=np.int32)
    cpu = torch.full((int(cu[-1]), vocab_size), -float("inf"))
    for row in range(cpu.shape[0]):
        indices = (torch.arange(min(vocab_size, 23)) * 97 + row * 13) % vocab_size
        cpu[row, indices] = 1.0
    cpu[int(cu[0]) + rows_per_request - 1] = 0.0
    if vocab_size > 9:
        cpu[int(cu[0]), 0] = float("nan")
        cpu[int(cu[0]), 1] = float("inf")
    if strided:
        base = torch.empty((cpu.shape[0], vocab_size * 2), device="npu")
        logits = base[:, ::2]
        logits.copy_(cpu.to("npu"))
    else:
        logits = cpu.to("npu")
    return logits, cpu, cu, sampled


def _assert_request_major(tensors, cpu_logits, cu, sampled, max_num_kept=512):
    rows_per_request = tensors.rows_per_request
    expected_rows = []
    for req in range(len(sampled)):
        for slot in range(rows_per_request):
            if slot < sampled[req]:
                source = cpu_logits[int(cu[req]) + slot].numpy()
                expected_rows.append(np.flatnonzero(np.isfinite(source)).tolist())
            else:
                expected_rows.append([])
    cpu = tensors.to_cpu_nonblocking()
    torch.npu.synchronize()
    width = min(max_num_kept, cpu.vocab_size, MAX_COMPACT_SUPPORT)
    assert cpu.token_ids.shape == (len(sampled) * rows_per_request, width)
    assert cpu.counts.tolist() == [len(row) for row in expected_rows]
    _assert_compact_ids(cpu, expected_rows)
    bits = np.unpackbits(cpu.packed_mask.numpy(), axis=1, count=cpu.vocab_size, bitorder="little")
    assert [np.flatnonzero(row).tolist() for row in bits] == expected_rows
    csr = cpu.tolists(sampled)
    if rows_per_request == 1:
        expected = expected_rows
        assert csr.cu_num_generated_tokens is None
    else:
        expected = [
            expected_rows[req * rows_per_request + slot]
            for req in range(len(sampled))
            for slot in range(int(sampled[req]))
        ]
        assert csr.cu_num_generated_tokens == np.cumsum(np.r_[0, sampled]).tolist()
    assert csr.to_nested_list() == expected
    for req, count in enumerate(sampled):
        for kept in range(int(count) + 1):
            wanted = expected_rows[req * rows_per_request : req * rows_per_request + kept]
            assert csr.slice_request(req, kept).to_nested_list() == wanted


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "rows_per_request,vocab_size",
    [(1, 9), (2, 4097), (4, 4097), (1, 248320), (2, 248320), (4, 248320)],
)
@pytest.mark.parametrize("strided", [False, True])
def test_sampling_mask_request_major_ragged_rows(rows_per_request, vocab_size, strided):
    """Counts select committed slots; row offsets may contain gaps and empty spans."""
    init_device_properties_triton()
    logits, cpu, cu, sampled = _ragged_logits(vocab_size, rows_per_request, strided)
    tensors = _from_logits(
        logits,
        torch.from_numpy(sampled).to("npu"),
        max_num_kept=8,
        cu_num_logits=torch.from_numpy(cu).to("npu"),
        rows_per_request=rows_per_request,
    )
    assert tensors.rows_per_request == rows_per_request
    _assert_request_major(tensors, cpu, cu, sampled, max_num_kept=8)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_request_major_chunk_cat():
    """Chunk-local request metadata retains offsets into the shared logits tensor."""
    init_device_properties_triton()
    logits, cpu, cu, sampled = _ragged_logits(4097, 3)
    chunks = []
    for lo, hi in [(0, 1), (1, 4)]:
        chunks.append(
            _from_logits(
                logits,
                torch.from_numpy(sampled[lo:hi]).to("npu"),
                cu_num_logits=torch.from_numpy(cu[lo : hi + 1]).to("npu"),
                rows_per_request=3,
            )
        )
    _assert_request_major(SamplingMaskTensors.cat(chunks), cpu, cu, sampled)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_empty_request_batch():
    tensors = _from_logits(
        torch.empty((0, 9), device="npu"),
        torch.empty(0, dtype=torch.int32, device="npu"),
        cu_num_logits=torch.zeros(1, dtype=torch.int32, device="npu"),
        rows_per_request=3,
    )
    assert tensors.packed_mask.shape == (0, 2)
    assert tensors.counts.shape == (0,)
    assert tensors.rows_per_request == 3
    assert _to_nested_list(tensors, torch.empty(0, dtype=torch.int32, device="npu"), max_num_kept=512) == []


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_zero_compact_width():
    """A non-empty batch must skip key writes when compact width is zero."""
    init_device_properties_triton()
    logits = torch.tensor(
        [[1.0, -float("inf"), 2.0, 3.0]],
        dtype=torch.float32,
        device="npu",
    )
    sampled = torch.tensor([1], dtype=torch.int32, device="npu")

    tensors = _from_logits(logits, sampled, max_num_kept=0)

    assert tensors.token_ids.shape == (1, 0)
    assert tensors.counts.tolist() == [3]
    assert _to_nested_list(tensors, sampled, max_num_kept=0) == [[0, 2, 3]]


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_invalid_keys_are_finite():
    """A mixed active/inactive batch must not pass -inf keys to CANN TopKV2."""
    init_device_properties_triton()
    vocab_size = 16385
    num_rows = 32
    num_finite = 21
    max_num_kept = 20
    active_rows = [row for row in range(num_rows) if row % 4 <= (row // 4) % 4]
    assert len(active_rows) == 20

    cpu_logits = torch.full((num_rows, vocab_size), -float("inf"), dtype=torch.float32)
    finite_values = torch.arange(num_finite, dtype=torch.float32)
    for row in active_rows:
        cpu_logits[row, :num_finite] = finite_values
    sampled = torch.tensor(
        [int(row in active_rows) for row in range(num_rows)],
        dtype=torch.int32,
        device="npu",
    )

    tensors = _from_logits(cpu_logits.to("npu"), sampled, max_num_kept=max_num_kept)

    expected = [list(range(num_finite)) if row in active_rows else [] for row in range(num_rows)]
    assert tensors.counts.tolist() == [len(ids) for ids in expected]
    result = _to_nested_list(tensors, sampled, max_num_kept=max_num_kept, expected_rows=expected)
    assert result == expected


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_chunks_bounded_topk_rows(monkeypatch):
    """Reusing one bounded key buffer must keep global row metadata aligned."""
    init_device_properties_triton()
    vocab_size = 4097
    rows_per_request = 4
    max_num_kept = 8
    rows_per_chunk = 3
    cu = np.array([1, 5, 8, 8, 10, 14], dtype=np.int32)
    sampled = np.array([4, 2, 0, 1, 3], dtype=np.int32)
    cpu = torch.full((int(cu[-1]), vocab_size), -float("inf"))
    sizes = [0, 1, 7, 8, 9, 23]
    for row in range(cpu.shape[0]):
        count = sizes[row % len(sizes)]
        if count:
            cpu[row, :count] = torch.arange(1, count + 1, dtype=torch.float32)

    monkeypatch.setattr(
        sampling_mask_module,
        "_MAX_KEY_BUFFER_BYTES",
        rows_per_chunk * vocab_size * sampling_mask_module._KEY_BYTES_PER_ELEMENT,
    )
    real_topk = sampling_mask_module.torch.topk
    topk_rows = []

    def recording_topk(keys, *args, **kwargs):
        topk_rows.append(keys.shape[0])
        return real_topk(keys, *args, **kwargs)

    monkeypatch.setattr(sampling_mask_module.torch, "topk", recording_topk)
    tensors = _from_logits(
        cpu.to("npu"),
        torch.from_numpy(sampled).to("npu"),
        max_num_kept=max_num_kept,
        cu_num_logits=torch.from_numpy(cu).to("npu"),
        rows_per_request=rows_per_request,
    )

    output_rows = len(sampled) * rows_per_request
    full_chunks, remainder = divmod(output_rows, rows_per_chunk)
    assert topk_rows == [rows_per_chunk] * full_chunks + ([remainder] if remainder else [])
    _assert_request_major(tensors, cpu, cu, sampled, max_num_kept=max_num_kept)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_graph_replay_updates_row_metadata():
    """A captured layout must read new device offsets/counts on replay."""
    init_device_properties_triton()
    logits, cpu, cu, sampled = _ragged_logits(4097, 3)
    cu_device = torch.from_numpy(cu).to("npu")
    sampled_device = torch.from_numpy(sampled).to("npu")
    for _ in range(3):
        _from_logits(logits, sampled_device, cu_num_logits=cu_device, rows_per_request=3)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tensors = _from_logits(logits, sampled_device, cu_num_logits=cu_device, rows_per_request=3)
    graph.replay()
    _assert_request_major(tensors, cpu, cu, sampled)
    changed_cu = cu.copy()
    changed_cu[0] += 1
    changed_sampled = np.array([1, 2, 1, 0], dtype=np.int32)
    cu_device.copy_(torch.from_numpy(changed_cu))
    sampled_device.copy_(torch.from_numpy(changed_sampled))
    graph.replay()
    _assert_request_major(tensors, cpu, changed_cu, changed_sampled)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_matches_processed_top_k_top_p_support():
    """Mirror the processed-logits integration case from vLLM v0.29.0."""
    init_device_properties_triton()
    init_ascend_config(VllmConfig())
    try:
        processed_logits = apply_top_k_top_p(
            logits=torch.tensor(
                [[6.0, 5.0, 4.0, 4.0, 4.0, 2.0, 1.0, 0.0]],
                device="npu",
            ),
            k=torch.tensor([3], dtype=torch.int32, device="npu"),
            p=torch.tensor([0.9], device="npu"),
        )
        expected_ids = torch.isfinite(processed_logits[0]).nonzero().flatten().tolist()
        assert 0 < len(expected_ids) < processed_logits.shape[1]

        num_sampled = torch.tensor([1], dtype=torch.int32, device="npu")
        tensors = _from_logits(processed_logits, num_sampled, max_num_kept=3)

        assert _to_nested_list(tensors, num_sampled, max_num_kept=3, expected_rows=[expected_ids]) == [expected_ids]
    finally:
        clear_ascend_config()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
def test_sampling_mask_non_contiguous_vocab_dimension():
    init_device_properties_triton()

    num_reqs = 4
    vocab_size = 128256
    base = torch.full(
        (num_reqs, vocab_size * 2),
        -float("inf"),
        dtype=torch.float32,
        device="npu",
    )
    logits = base[:, ::2]
    logits[:, :64] = torch.randn(
        (num_reqs, 64),
        dtype=logits.dtype,
        device=logits.device,
    )
    logits[:, 64] = float("nan")
    logits[:, 65] = float("inf")

    assert logits.shape == (num_reqs, vocab_size)
    assert logits.stride(1) == 2

    num_sampled = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device="npu")
    tensors = _from_logits(logits, num_sampled, max_num_kept=32)

    # The wrapper rebinds only its local argument; the caller's view is unchanged.
    assert logits.stride(1) == 2
    torch.npu.synchronize()
    torch.testing.assert_close(
        tensors.counts,
        torch.tensor([64, 0, 64, 0], dtype=torch.int32, device="npu"),
        rtol=0,
        atol=0,
    )
    expected_ids = list(range(64))
    expected = [expected_ids, [], expected_ids, []]
    result = _to_nested_list(
        tensors,
        num_sampled,
        max_num_kept=32,
        expected_rows=expected,
    )

    assert result == expected
