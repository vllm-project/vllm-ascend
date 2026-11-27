"""Single-card smoke test for the LimCopyDescriptors custom operators.

These kernels move sparse Top-K KV rows from the registered host pool into a
device-side hot-row / selection buffer. They are launched from the sparse KV
offload side-stream path and are otherwise only exercised through mocks in the
unit tests (the production bug that motivated this file - ranks > 0 reading an
uninitialised selection buffer - was invisible to every mocked test).

The test drives the REAL kernels against a CPU golden reference and covers the
three regimes that matter for correctness:

* full miss       - every selected row is copied, destination == expectation
* zero miss       - a launch with all-zero counts is a bitwise no-op
* partial miss    - only the first ``counts`` rows per request are copied

Both variants are covered:

* ``npu_lim_copy_descriptors``          (hot-row destination, Copy-SFA pipeline)
* ``npu_lim_copy_descriptors_linear``   (linear destination, fused_overlap pipeline)

Host memory must be device-mappable (plain pinned memory is not reachable by
the NPU's MTE), so the pool is allocated through memfabric's ``offload.empty``
after a loopback ``offload.initialize``.
"""

import pytest
import torch
import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)
from memfabric_hybrid import offload

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

BLOCK_SIZE = 128
KV_DIM = 512
ROPE_DIM = 64
TOPK = 64
ROW_CAPACITY = 4  # physical rows available in the destination buffer
NUM_BLOCKS = 16  # host-pool blocks per request
SEQ_LEN = NUM_BLOCKS * BLOCK_SIZE

_OFFLOAD_READY = False


def _ensure_offload_ready() -> None:
    """memfabric's acc-offload allocator must be initialised before any
    ``offload.empty``; a loopback store URL is enough for a single process."""
    global _OFFLOAD_READY
    if _OFFLOAD_READY:
        return
    cfg = offload.OffloadConfig()
    cfg.device_id = torch.npu.current_device()
    cfg.reserve_size = 1 << 30
    cfg.alloc_size = 1 << 30
    cfg.world_size = 1
    cfg.rank_id = 0
    cfg.scene = offload.Scene.SHARED
    cfg.store_url = "tcp://127.0.0.1:29577"
    assert offload.initialize(cfg) == 0, "offload.initialize failed"
    _OFFLOAD_READY = True


def _host_bf16(n_elem: int) -> torch.Tensor:
    """Device-mappable host tensor with a 16B-aligned data_ptr."""
    _ensure_offload_ready()
    raw = offload.empty([n_elem * 2], dtype=torch.int16, pin_memory=True)
    base = raw.data_ptr()
    off = (-base) % 32
    return raw[off // 2 : off // 2 + n_elem].view(torch.bfloat16)


def _alloc_host_int32(n_elem: int) -> torch.Tensor:
    """Plain pinned int32 for the plan / block table inputs."""
    return torch.empty(n_elem, dtype=torch.int32, pin_memory=True)


def _params(variant: str, row_tokens: int) -> torch.Tensor:
    """Per-variant ``params`` vector (the two kernels use different layouts).

    hot_row: [block_size, hot_tokens, miss_stride, kv_dim, rope_dim, tail_blocks]
    linear : [block_size, capacity,   miss_stride, kv_dim, rope_dim, row_capacity]
    """
    if variant == "hot_row":
        tail_blocks = (row_tokens - TOPK) // BLOCK_SIZE
        return torch.tensor([BLOCK_SIZE, TOPK, TOPK, KV_DIM, ROPE_DIM, tail_blocks], dtype=torch.int64, device="npu")
    return torch.tensor([BLOCK_SIZE, row_tokens, TOPK, KV_DIM, ROPE_DIM, ROW_CAPACITY], dtype=torch.int64, device="npu")


def _launch(variant, miss_src, miss_dst, counts, block_table, host_ptrs, dev_ptrs, params, active_geometry) -> None:
    """Invoke the real kernel for ``variant``."""
    ops = torch.ops._C_ascend
    if variant == "hot_row":
        pool_entries = torch.arange(counts.shape[0], dtype=torch.int32, device="npu")
        ops.npu_lim_copy_descriptors(
            miss_src, miss_dst, counts, block_table, pool_entries, host_ptrs, dev_ptrs, params, active_geometry
        )
    else:
        ops.npu_lim_copy_descriptors_linear(
            miss_src, miss_dst, counts, block_table, host_ptrs, dev_ptrs, params, active_geometry
        )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3,),
    reason="LimCopyDescriptors kernels are built for Atlas A3 only",
)
@pytest.mark.parametrize("variant", ["hot_row", "linear"])
@pytest.mark.parametrize("num_reqs", [1, 2])
def test_lim_copy_descriptors_full_miss(variant, num_reqs):
    """Every selected row is a miss: destination == host pool expectation."""
    torch.manual_seed(0)
    dev = "npu"

    # Host pool, one disjoint block range per request (PA layout).
    host_k = _host_bf16(num_reqs * SEQ_LEN * KV_DIM)
    host_v = _host_bf16(num_reqs * SEQ_LEN * ROPE_DIM)
    host_k.copy_(torch.randn(num_reqs * SEQ_LEN * KV_DIM, dtype=torch.bfloat16))
    host_v.copy_(torch.randn(num_reqs * SEQ_LEN * ROPE_DIM, dtype=torch.bfloat16))
    block_table = torch.arange(num_reqs * NUM_BLOCKS, dtype=torch.int32).view(num_reqs, NUM_BLOCKS).to(dev)

    # Destination buffer: one row per request, TOPK slots each (+ tail for hot-row).
    if variant == "hot_row":
        hot_tokens = TOPK
        tail_blocks = 2
        row_tokens = hot_tokens + tail_blocks * BLOCK_SIZE
        dst_k = torch.full((ROW_CAPACITY * row_tokens, KV_DIM), float("nan"), dtype=torch.bfloat16, device=dev)
        dst_v = torch.full((ROW_CAPACITY * row_tokens, ROPE_DIM), float("nan"), dtype=torch.bfloat16, device=dev)
    else:
        hot_tokens = TOPK
        tail_blocks = 0
        row_tokens = hot_tokens
        dst_k = torch.full((ROW_CAPACITY * row_tokens, KV_DIM), float("nan"), dtype=torch.bfloat16, device=dev)
        dst_v = torch.full((ROW_CAPACITY * row_tokens, ROPE_DIM), float("nan"), dtype=torch.bfloat16, device=dev)

    # Per-request Top-K: distinct random token ids, all misses.
    topk_tokens = torch.stack([torch.randperm(SEQ_LEN)[:TOPK] for _ in range(num_reqs)]).to(torch.int32)
    # Destination slot within the request's row: the first TOPK slots.
    dst_slots = torch.arange(TOPK, dtype=torch.int32).unsqueeze(0).expand(num_reqs, TOPK).contiguous()
    counts = torch.full((num_reqs,), TOPK, dtype=torch.int32)

    miss_src = topk_tokens.to(dev)
    # hot-row variant addresses (pool_row * row_tokens + slot); linear variant
    # takes absolute linear slots (physical_row * row_tokens + slot).
    if variant == "hot_row":
        miss_dst = dst_slots.to(dev)
    else:
        miss_dst = (dst_slots + torch.arange(num_reqs, dtype=torch.int32).unsqueeze(1) * row_tokens).to(dev)
    counts_dev = counts.to(dev)

    host_ptrs = torch.tensor([host_k.data_ptr(), host_v.data_ptr()], dtype=torch.int64, device=dev)
    dev_ptrs = torch.tensor([dst_k.data_ptr(), dst_v.data_ptr()], dtype=torch.int64, device=dev)
    params = _params(variant, row_tokens)
    active_geometry = torch.tensor([num_reqs, NUM_BLOCKS], dtype=torch.int64, device=dev)
    _launch(variant, miss_src, miss_dst, counts_dev, block_table, host_ptrs, dev_ptrs, params, active_geometry)
    torch.npu.synchronize()

    # Golden: for each request r and miss i, dst row r / slot i == host block
    # table lookup of the token. Compared bitwise (same dtype, pure copy).
    # The pool is a flat array of physical blocks; the block table maps
    # (request, logical block) -> global physical block.
    host_k_cpu = host_k.view(num_reqs * NUM_BLOCKS, BLOCK_SIZE, KV_DIM)
    host_v_cpu = host_v.view(num_reqs * NUM_BLOCKS, BLOCK_SIZE, ROPE_DIM)
    dst_k_cpu = dst_k.view(ROW_CAPACITY, row_tokens, KV_DIM).cpu()
    dst_v_cpu = dst_v.view(ROW_CAPACITY, row_tokens, ROPE_DIM).cpu()
    bt = block_table.cpu()
    for r in range(num_reqs):
        for i in range(TOPK):
            tok = int(topk_tokens[r, i])
            blk = int(bt[r, tok // BLOCK_SIZE])
            exp_k = host_k_cpu[blk, tok % BLOCK_SIZE]
            exp_v = host_v_cpu[blk, tok % BLOCK_SIZE]
            got_k = dst_k_cpu[r, i]
            got_v = dst_v_cpu[r, i]
            torch.testing.assert_close(got_k, exp_k, atol=0, rtol=0)
            torch.testing.assert_close(got_v, exp_v, atol=0, rtol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3,),
    reason="LimCopyDescriptors kernels are built for Atlas A3 only",
)
@pytest.mark.parametrize("variant", ["hot_row", "linear"])
def test_lim_copy_descriptors_zero_miss_is_noop(variant):
    """A launch whose counts are all zero must not touch the destination."""
    dev = "npu"
    num_reqs = 2

    host_k = _host_bf16(num_reqs * SEQ_LEN * KV_DIM)
    host_v = _host_bf16(num_reqs * SEQ_LEN * ROPE_DIM)
    host_k.zero_()
    host_v.zero_()
    block_table = torch.arange(num_reqs * NUM_BLOCKS, dtype=torch.int32).view(num_reqs, NUM_BLOCKS).to(dev)

    tail_blocks = 2 if variant == "hot_row" else 0
    row_tokens = TOPK + tail_blocks * BLOCK_SIZE
    dst_k = torch.full((ROW_CAPACITY * row_tokens, KV_DIM), float("nan"), dtype=torch.bfloat16, device=dev)
    dst_v = torch.full((ROW_CAPACITY * row_tokens, ROPE_DIM), float("nan"), dtype=torch.bfloat16, device=dev)
    before_k = dst_k.view(torch.int16).clone()
    before_v = dst_v.view(torch.int16).clone()

    miss_src = torch.zeros((num_reqs, TOPK), dtype=torch.int32, device=dev)
    miss_dst = torch.zeros((num_reqs, TOPK), dtype=torch.int32, device=dev)
    counts = torch.zeros((num_reqs,), dtype=torch.int32, device=dev)
    host_ptrs = torch.tensor([host_k.data_ptr(), host_v.data_ptr()], dtype=torch.int64, device=dev)
    dev_ptrs = torch.tensor([dst_k.data_ptr(), dst_v.data_ptr()], dtype=torch.int64, device=dev)
    params = _params(variant, row_tokens)
    active_geometry = torch.tensor([num_reqs, NUM_BLOCKS], dtype=torch.int64, device=dev)
    _launch(variant, miss_src, miss_dst, counts, block_table, host_ptrs, dev_ptrs, params, active_geometry)
    torch.npu.synchronize()

    # Bitwise compare (NaN != NaN under float compare, so view as int16).
    assert torch.equal(dst_k.view(torch.int16), before_k)
    assert torch.equal(dst_v.view(torch.int16), before_v)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3,),
    reason="LimCopyDescriptors kernels are built for Atlas A3 only",
)
@pytest.mark.parametrize("variant", ["hot_row", "linear"])
@pytest.mark.parametrize("k", [1, 7, TOPK])
def test_lim_copy_descriptors_partial_miss(variant, k):
    """Only the first ``counts`` rows per request are copied; the rest of the
    plan is ignored."""
    torch.manual_seed(1)
    dev = "npu"
    num_reqs = 2

    host_k = _host_bf16(num_reqs * SEQ_LEN * KV_DIM)
    host_v = _host_bf16(num_reqs * SEQ_LEN * ROPE_DIM)
    host_k.copy_(torch.randn(num_reqs * SEQ_LEN * KV_DIM, dtype=torch.bfloat16))
    host_v.copy_(torch.randn(num_reqs * SEQ_LEN * ROPE_DIM, dtype=torch.bfloat16))
    block_table = torch.arange(num_reqs * NUM_BLOCKS, dtype=torch.int32).view(num_reqs, NUM_BLOCKS).to(dev)

    tail_blocks = 2 if variant == "hot_row" else 0
    row_tokens = TOPK + tail_blocks * BLOCK_SIZE
    dst_k = torch.full((ROW_CAPACITY * row_tokens, KV_DIM), float("nan"), dtype=torch.bfloat16, device=dev)
    dst_v = torch.full((ROW_CAPACITY * row_tokens, ROPE_DIM), float("nan"), dtype=torch.bfloat16, device=dev)

    topk_tokens = torch.stack([torch.randperm(SEQ_LEN)[:TOPK] for _ in range(num_reqs)]).to(torch.int32)
    dst_slots = torch.arange(TOPK, dtype=torch.int32).unsqueeze(0).expand(num_reqs, TOPK).contiguous()
    counts = torch.full((num_reqs,), k, dtype=torch.int32)
    miss_src = topk_tokens.to(dev)
    if variant == "hot_row":
        miss_dst = dst_slots.to(dev)
    else:
        miss_dst = (dst_slots + torch.arange(num_reqs, dtype=torch.int32).unsqueeze(1) * row_tokens).to(dev)
    counts_dev = counts.to(dev)

    host_ptrs = torch.tensor([host_k.data_ptr(), host_v.data_ptr()], dtype=torch.int64, device=dev)
    dev_ptrs = torch.tensor([dst_k.data_ptr(), dst_v.data_ptr()], dtype=torch.int64, device=dev)
    params = _params(variant, row_tokens)
    active_geometry = torch.tensor([num_reqs, NUM_BLOCKS], dtype=torch.int64, device=dev)
    _launch(variant, miss_src, miss_dst, counts_dev, block_table, host_ptrs, dev_ptrs, params, active_geometry)
    torch.npu.synchronize()

    host_k_cpu = host_k.view(num_reqs * NUM_BLOCKS, BLOCK_SIZE, KV_DIM)
    dst_k_cpu = dst_k.view(ROW_CAPACITY, row_tokens, KV_DIM).cpu()
    bt = block_table.cpu()
    for r in range(num_reqs):
        for i in range(TOPK):
            tok = int(topk_tokens[r, i])
            blk = int(bt[r, tok // BLOCK_SIZE])
            got = dst_k_cpu[r, i]
            if i < k:
                torch.testing.assert_close(got, host_k_cpu[blk, tok % BLOCK_SIZE], atol=0, rtol=0)
            else:
                # Beyond the live count the slot is untouched (still NaN-filled).
                assert torch.isnan(got).all()
