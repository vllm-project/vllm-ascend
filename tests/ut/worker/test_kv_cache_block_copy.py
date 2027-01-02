import ctypes

import pytest
import torch
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

from vllm_ascend.worker import utils as worker_utils
from vllm_ascend.worker.utils import KVBlockCopyPlan, copy_kv_cache_blocks_inplace


def test_copy_paired_hybrid_slot_does_not_replay_overlapping_state_views():
    storage = torch.arange(4 * 128, dtype=torch.int32).reshape(4, 128)
    main = storage.view(8, 64)
    conv_state = storage[:, :32]
    recurrent_state = storage[:, 32:64]
    before = storage.clone()
    copies = [KVCacheBlockCopy(src_block_id=1, dst_block_id=2), KVCacheBlockCopy(src_block_id=2, dst_block_id=1)]
    copy_kv_cache_blocks_inplace([main, conv_state, recurrent_state], 4, copies)
    assert torch.equal(storage[1], before[2])
    assert torch.equal(storage[2], before[1])


def test_copy_kv_cache_blocks_with_segmented_storage():
    """Each state segment must use its own leading block dimension."""
    num_blocks = 4
    conv_elements_per_block = 2
    ssm_elements_per_block = 3
    raw_storage = torch.arange(
        num_blocks * (conv_elements_per_block + ssm_elements_per_block),
        dtype=torch.float32,
    )
    conv_end = num_blocks * conv_elements_per_block
    conv_state = raw_storage[:conv_end].view(num_blocks, conv_elements_per_block)
    ssm_state = raw_storage[conv_end:].view(num_blocks, ssm_elements_per_block)
    conv_before = conv_state.clone()
    ssm_before = ssm_state.clone()

    copy_kv_cache_blocks_inplace(
        [[conv_state, ssm_state]],
        num_blocks,
        [KVCacheBlockCopy(src_block_id=1, dst_block_id=3)],
    )

    torch.testing.assert_close(conv_state[3], conv_before[1])
    torch.testing.assert_close(ssm_state[3], ssm_before[1])
    torch.testing.assert_close(conv_state[:3], conv_before[:3])
    torch.testing.assert_close(ssm_state[:3], ssm_before[:3])


def test_copy_kv_cache_blocks_deduplicates_shared_views():
    cache = torch.arange(12, dtype=torch.float32).view(4, 3)
    before = cache.clone()

    copy_kv_cache_blocks_inplace(
        [cache, cache],
        4,
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)],
    )

    torch.testing.assert_close(cache[2], before[0])


def test_copy_kv_cache_blocks_skips_none_entries():
    cache = torch.arange(12, dtype=torch.float32).view(4, 3)
    before = cache.clone()

    copy_kv_cache_blocks_inplace(
        [None, [None, cache]],
        4,
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)],
    )

    torch.testing.assert_close(cache[2], before[0])


@pytest.mark.parametrize("pairs", [[(1, 2)], [(1, 2), (1, 3)]])
@pytest.mark.parametrize("stride", [6, 12], ids=["contiguous", "strided"])
def test_copy_disjoint_pages_without_staging(monkeypatch, pairs, stride):
    pages, kernel_blocks, payload = 4, 3, 6
    storage = torch.arange(pages * kernel_blocks * stride)
    rows = storage.view(pages, kernel_blocks, stride)
    cache = rows.view(-1, stride)[:, :payload]
    expected = rows.clone()
    for source, destination in pairs:
        expected[destination, :, :payload] = rows[source, :, :payload]

    def fail_staging(*args, **kwargs):
        pytest.fail("Disjoint pages do not need a source snapshot")

    monkeypatch.setattr(torch, "stack", fail_staging)
    copy_kv_cache_blocks_inplace([cache], pages, [KVCacheBlockCopy(*pair) for pair in pairs])

    torch.testing.assert_close(rows, expected, rtol=0, atol=0)


def test_copy_kv_cache_blocks_copies_complete_physical_pages():
    """A physical page can contain multiple kernel-level cache blocks."""
    num_blocks = 4
    kernel_blocks_per_page = 3
    cache = torch.arange(
        num_blocks * kernel_blocks_per_page * 2,
        dtype=torch.float32,
    ).view(num_blocks * kernel_blocks_per_page, 2)
    before = cache.clone().view(num_blocks, -1)

    copy_kv_cache_blocks_inplace(
        [cache],
        num_blocks,
        [KVCacheBlockCopy(src_block_id=1, dst_block_id=3)],
    )

    after = cache.view(num_blocks, -1)
    torch.testing.assert_close(after[3], before[1])
    torch.testing.assert_close(after[:3], before[:3])


def test_copy_kv_cache_blocks_snapshots_cyclic_sources():
    cache = torch.arange(12, dtype=torch.float32).view(4, 3)
    before = cache.clone()

    copy_kv_cache_blocks_inplace(
        [cache],
        4,
        [
            KVCacheBlockCopy(src_block_id=1, dst_block_id=2),
            KVCacheBlockCopy(src_block_id=2, dst_block_id=1),
        ],
    )

    torch.testing.assert_close(cache[1], before[2])
    torch.testing.assert_close(cache[2], before[1])


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_copy_kv_cache_blocks_preserves_padded_rows_and_storage_offset(dtype):
    num_blocks = 5
    page_stride = 11
    storage_offset = 7
    elements_per_block = 6
    raw_storage = torch.arange(storage_offset + num_blocks * page_stride + 9, dtype=torch.int32).to(dtype)
    cache = torch.as_strided(
        raw_storage,
        size=(num_blocks, 2, 3),
        stride=(page_stride, 3, 1),
        storage_offset=storage_offset,
    )
    assert not cache.is_contiguous()
    assert cache[0].is_contiguous()
    before = raw_storage.clone()
    copies = [
        KVCacheBlockCopy(src_block_id=1, dst_block_id=2),
        KVCacheBlockCopy(src_block_id=2, dst_block_id=1),
        KVCacheBlockCopy(src_block_id=1, dst_block_id=3),
        KVCacheBlockCopy(src_block_id=4, dst_block_id=4),
    ]
    expected = before.clone()
    for copy in copies:
        src_start = storage_offset + copy.src_block_id * page_stride
        dst_start = storage_offset + copy.dst_block_id * page_stride
        expected[dst_start : dst_start + elements_per_block] = before[src_start : src_start + elements_per_block]

    copy_kv_cache_blocks_inplace([cache], num_blocks, copies)

    torch.testing.assert_close(raw_storage, expected, rtol=0, atol=0)


def test_copy_kv_cache_blocks_avoids_full_cache_staging(monkeypatch):
    raw_storage = torch.arange(32, dtype=torch.float32)
    cache = raw_storage.view(4, 8)[:, 2:5]
    before = raw_storage.clone()
    expected = before.clone().view(4, 8)
    expected[1, 2:5] = before.view(4, 8)[2, 2:5]
    expected[2, 2:5] = before.view(4, 8)[1, 2:5]

    def fail_full_cache_staging(*args, **kwargs):
        raise RuntimeError("Simulated NPU full-cache staging exceeds available memory")

    monkeypatch.setattr(torch, "index_select", fail_full_cache_staging)
    monkeypatch.setattr(torch.Tensor, "index_copy_", fail_full_cache_staging)
    copy_kv_cache_blocks_inplace(
        [cache, cache],
        4,
        [
            KVCacheBlockCopy(src_block_id=1, dst_block_id=2),
            KVCacheBlockCopy(src_block_id=2, dst_block_id=1),
        ],
    )

    torch.testing.assert_close(raw_storage.view(4, 8), expected, rtol=0, atol=0)


def test_copy_kv_cache_blocks_copies_strided_kernel_blocks_per_page():
    num_blocks = 4
    kernel_blocks_per_page = 3
    elements_per_kernel_block = 6
    row_stride = 2 * elements_per_kernel_block + 5
    storage_offset = 7
    num_kernel_blocks = num_blocks * kernel_blocks_per_page
    raw_storage = torch.arange(storage_offset + num_kernel_blocks * row_stride + 9, dtype=torch.float32)
    k_cache = torch.as_strided(
        raw_storage,
        size=(num_kernel_blocks, 2, 3),
        stride=(row_stride, 3, 1),
        storage_offset=storage_offset,
    )
    v_cache = torch.as_strided(
        raw_storage,
        size=(num_kernel_blocks, 2, 3),
        stride=(row_stride, 3, 1),
        storage_offset=storage_offset + elements_per_kernel_block,
    ).transpose(1, 2)
    assert not k_cache.is_contiguous()
    assert not v_cache[0].is_contiguous()
    before = raw_storage.clone()
    copies = [
        KVCacheBlockCopy(src_block_id=1, dst_block_id=2),
        KVCacheBlockCopy(src_block_id=2, dst_block_id=1),
        KVCacheBlockCopy(src_block_id=1, dst_block_id=3),
    ]
    expected = before.clone()
    for copy in copies:
        for kernel_index in range(kernel_blocks_per_page):
            src_kernel = copy.src_block_id * kernel_blocks_per_page + kernel_index
            dst_kernel = copy.dst_block_id * kernel_blocks_per_page + kernel_index
            src_start = storage_offset + src_kernel * row_stride
            dst_start = storage_offset + dst_kernel * row_stride
            payload_size = 2 * elements_per_kernel_block
            expected[dst_start : dst_start + payload_size] = before[src_start : src_start + payload_size]

    copy_kv_cache_blocks_inplace([k_cache, v_cache], num_blocks, copies)

    torch.testing.assert_close(raw_storage, expected, rtol=0, atol=0)


@pytest.mark.parametrize("num_blocks", [1, 2, 4])
def test_copy_kv_cache_blocks_copies_combined_kv_with_leading_pair_axis(num_blocks):
    kernel_blocks_per_page = 3
    elements_per_kernel_block = 6
    row_stride = 2 * elements_per_kernel_block + 5
    storage_offset = 7
    num_kernel_blocks = num_blocks * kernel_blocks_per_page
    raw_storage = torch.arange(storage_offset + num_kernel_blocks * row_stride + 9, dtype=torch.float32)
    cache = torch.as_strided(
        raw_storage,
        size=(2, num_kernel_blocks, 2, 1, 3),
        stride=(elements_per_kernel_block, row_stride, 3, 3, 1),
        storage_offset=storage_offset,
    )
    cyclic_copies = (
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=0)]
        if num_blocks == 1
        else [
            KVCacheBlockCopy(src_block_id=0, dst_block_id=1),
            KVCacheBlockCopy(src_block_id=1, dst_block_id=0),
        ]
    )
    fanout_copies = [KVCacheBlockCopy(src_block_id=0, dst_block_id=dst) for dst in range(num_blocks)]
    for copies in (cyclic_copies, fanout_copies):
        before = raw_storage.clone()
        expected = before.clone()
        for copy in copies:
            for kernel_index in range(kernel_blocks_per_page):
                src_kernel = copy.src_block_id * kernel_blocks_per_page + kernel_index
                dst_kernel = copy.dst_block_id * kernel_blocks_per_page + kernel_index
                src_start = storage_offset + src_kernel * row_stride
                dst_start = storage_offset + dst_kernel * row_stride
                payload_size = 2 * elements_per_kernel_block
                expected[dst_start : dst_start + payload_size] = before[src_start : src_start + payload_size]

        copy_kv_cache_blocks_inplace([cache], num_blocks, copies)

        torch.testing.assert_close(raw_storage, expected, rtol=0, atol=0)


def _install_memmove_d2d_batch(monkeypatch) -> list[int]:
    """Emulate csrc swap_blocks_batch(direction=2) over CPU storage pointers."""
    batch_sizes: list[int] = []

    def fake_swap_blocks_batch(src_ptrs, dst_ptrs, sizes, direction):
        assert direction == 2
        assert src_ptrs.device.type == "cpu" and src_ptrs.is_contiguous() and src_ptrs.dtype == torch.int64
        assert dst_ptrs.device.type == "cpu" and dst_ptrs.is_contiguous() and dst_ptrs.dtype == torch.int64
        assert sizes.device.type == "cpu" and sizes.is_contiguous() and sizes.dtype == torch.int64
        batch_sizes.append(sizes.numel())
        for src_ptr, dst_ptr, num_bytes in zip(src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()):
            assert num_bytes > 0
            ctypes.memmove(dst_ptr, src_ptr, num_bytes)

    monkeypatch.setattr(worker_utils, "_can_use_swap_blocks_batch", lambda device: device is not None)
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", fake_swap_blocks_batch, raising=False)
    return batch_sizes


def _build_layout_case(kind: str) -> tuple[torch.Tensor, list[object]]:
    base = torch.arange(2048, dtype=torch.float32)
    if kind == "dense":
        return base, [base[:512].view(8, 64)]
    if kind == "padded_offset":
        return base, [torch.as_strided(base, (8, 2, 1, 3), (17, 3, 99, 1), storage_offset=7)]
    if kind == "strided_kernel_blocks":
        k_view = torch.as_strided(base, (16, 2, 3), (17, 3, 1), storage_offset=7)
        v_view = torch.as_strided(base, (16, 2, 3), (17, 3, 1), storage_offset=13).transpose(1, 2)
        return base, [k_view, v_view]
    if kind == "segmented":
        return base, [[base[:128].view(8, 16), base[128:640].view(8, 64)]]
    if kind == "combined_kv":
        return base, [base[:1024].view(2, 8, 8, 1, 8)]
    if kind == "fp8":
        return base, [base[:512].view(torch.float8_e4m3fn).view(8, -1)]
    if kind == "paired_alias":
        parent = base[:1024].view(16, 64)
        rows = base[:1024].view(8, 128)
        return base, [parent, rows[:, :32], rows[:, 32:96], parent]
    if kind == "mixed_transpose_fallback":
        # Middle transposed view has 16 * 16 = 256 runs per page (> 64), splitting the batch in two.
        heavy = base[512:2560] if base.numel() >= 2560 else torch.arange(4096, dtype=torch.float32)
        if heavy is not base:
            base = heavy
        return base, [
            base[:512].view(8, 64),
            base[512:2560].view(8, 16, 16).transpose(1, 2),
            base[2560:3072].view(8, 64),
        ]
    raise AssertionError(kind)


@pytest.mark.parametrize(
    ("kind", "expected_batches"),
    [
        ("dense", 1),
        ("padded_offset", 1),
        ("strided_kernel_blocks", 1),
        ("segmented", 1),
        ("combined_kv", 1),
        ("fp8", 1),
        ("paired_alias", 1),
        ("mixed_transpose_fallback", 2),
    ],
)
def test_kv_block_copy_plan_batches_d2d_runs_and_reuses_plan(monkeypatch, kind, expected_batches):
    ref_base, ref_views = _build_layout_case(kind)
    act_base, act_views = _build_layout_case(kind)
    waves = [
        [KVCacheBlockCopy(0, 4), KVCacheBlockCopy(1, 5), KVCacheBlockCopy(0, 6)],
        [KVCacheBlockCopy(4, 2), KVCacheBlockCopy(-1, 3)],
    ]
    for wave in waves:
        copy_kv_cache_blocks_inplace(ref_views, 8, wave)

    batch_sizes = _install_memmove_d2d_batch(monkeypatch)
    plan = KVBlockCopyPlan.from_kv_caches(act_views, 8)
    for wave in waves:
        plan.copy(wave)

    assert len(batch_sizes) == expected_batches * len(waves)
    assert torch.equal(act_base.view(torch.uint8), ref_base.view(torch.uint8))


@pytest.mark.parametrize(
    "bad_copy",
    [KVCacheBlockCopy(8, 0), KVCacheBlockCopy(0, -9)],
)
def test_kv_block_copy_plan_rejects_out_of_range_indices_and_skips_unbatchable_views(monkeypatch, bad_copy):
    batch_sizes = _install_memmove_d2d_batch(monkeypatch)
    base = torch.arange(64, dtype=torch.float32)
    plan = KVBlockCopyPlan.from_kv_caches([base.view(4, 16)], 4)
    with pytest.raises(IndexError, match="out of range"):
        plan.copy([bad_copy])
    assert not batch_sizes

    # Autograd-tracked views and cyclic swaps bypass D2D batching and match reference copies.
    grad_view = base[:24].clone().view(4, 6).requires_grad_(True)
    ref_view = base[:24].clone().view(4, 6)
    with torch.no_grad():
        KVBlockCopyPlan([grad_view]).copy([KVCacheBlockCopy(0, 2)])
    ref_view[2].copy_(ref_view[0])
    cyclic_view = base[:24].clone().view(4, 6)
    cyclic_ref = cyclic_view.clone()
    KVBlockCopyPlan([cyclic_view]).copy([KVCacheBlockCopy(0, 1), KVCacheBlockCopy(1, 0)])
    assert not batch_sizes
    assert torch.equal(grad_view.detach(), ref_view)
    assert torch.equal(cyclic_view[0], cyclic_ref[1]) and torch.equal(cyclic_view[1], cyclic_ref[0])
