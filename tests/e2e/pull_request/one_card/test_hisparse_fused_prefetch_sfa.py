# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare fused and Triton follower refill on a captured A5 decode graph."""

import math
from importlib import import_module

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host

WIDTH = 656
BLOCK = 128
GUARD = 128
SFA_KW = dict(
    sparse_block_size=1,
    layout_query="TND",
    layout_kv="TND",
    sparse_mode=0,
    attention_mode=2,
    quant_scale_repo_mode=1,
    tile_size=128,
    key_quant_mode=2,
    value_quant_mode=2,
    rope_head_dim=64,
    return_softmax_lse=False,
)


def make_input(rng, logical_rows):
    """Interleave current and next layers' 128-row pages in one HMA allocation."""
    pages = math.ceil(logical_rows / BLOCK)
    stride = 2 * BLOCK * WIDTH
    initial = np.full(2 * GUARD + pages * stride, 0xA7, dtype=np.uint8)
    current = np.ndarray((pages, BLOCK, WIDTH), np.uint8, initial, GUARD, strides=(stride, WIDTH, 1))
    # All FP8 payload values are finite, including in the negative half.
    latent = rng.integers(0, 127, size=(pages, BLOCK, 512), dtype=np.uint8)
    latent |= rng.integers(0, 2, size=latent.shape, dtype=np.uint8) << 7
    current[:, :, :512] = latent
    rope = torch.from_numpy(rng.normal(size=(pages, BLOCK, 64)).astype(np.float32)).to(torch.bfloat16)
    current[:, :, 512:640] = rope.view(torch.uint8).numpy()
    scales = rng.uniform(0.006, 0.025, size=(pages, BLOCK, 4)).astype(np.float32)
    current[:, :, 640:] = scales.view(np.uint8)
    return initial, pages, stride


def make_plan(rng, batch, topk, host_rows, case):
    src = rng.integers(host_rows, size=(batch, topk), dtype=np.int32)
    dst = rng.permutation(batch * topk).reshape(batch, topk).astype(np.int32)
    if case == "empty":
        counts = np.zeros(batch, np.int32)
    elif case == "mtp-union":
        # Alternating two-token requests whose union fills one plan row
        # and spills into the second, or fits entirely in the first.
        counts = np.resize(np.array([topk, 37, topk - 7, 0], np.int32), batch)
    elif case == "mixed":
        counts = np.resize(np.array([-1, 0, 1, 7, 8, 9, 63, 64, 65, topk + 1], np.int32), batch)
        src[-1, :3] = [-1, host_rows, host_rows - 1]
        dst[-1, 3:5] = [-1, batch * topk + BLOCK]
        counts[-1] = topk
    else:
        counts = np.full(batch, int(case), np.int32)
    return src, dst, counts


def replay_cases(batch, topk, mtp):
    cases = [(batch, "empty"), (batch, "mixed"), (batch, str(topk))]
    if batch > 1:
        cases.append((1, str(topk)))
        cases.append((batch, "short-kv"))
    if batch > 2:
        cases.append((batch - 1, str(topk)))
    if mtp:
        cases.extend(((batch, "mtp-union"), (batch - 2, "mtp-union")))
    return [*cases, (batch, "mixed")]


def replay_plan(rng, batch, active, topk, host_rows, case):
    src, dst, counts = make_plan(rng, batch, topk, host_rows, case)
    if active < batch:
        # As in the real compact plan, zero counts disable padded requests.
        # Give these lanes real source/dest entries in a protected region so a
        # kernel that ignores the mask changes visible bytes in the full slab.
        end = active * topk
        dst[:active] = rng.permutation(end).reshape(active, topk)
        dst[active:] = (end + rng.permutation((batch - active) * topk)).reshape(batch - active, topk)
        counts[active:] = 0
    return src, dst, counts


def expect_slab(initial, host, plan, pages, stride):
    result = initial.copy()
    hot = np.ndarray((pages, BLOCK, WIDTH), np.uint8, result, GUARD + BLOCK * WIDTH, strides=(stride, WIDTH, 1))
    src, dst, counts = plan
    valid = (np.arange(src.shape[1])[None, :] < counts[:, None]) & (src >= 0) & (dst >= 0) & (dst < pages * BLOCK)
    s, d = src[valid], dst[valid]
    present = s < host.shape[0]
    hot[d[present] // BLOCK, d[present] % BLOCK] = host[s[present]]
    hot[d[~present] // BLOCK, d[~present] % BLOCK] = 0
    return result


def check_bytes(label, got, expected):
    actual = got.detach().contiguous().view(torch.uint8).cpu().numpy().reshape(-1)
    target = expected.reshape(-1)
    if not np.array_equal(actual, target):
        i = int(np.argmax(actual != target))
        raise AssertionError(f"{label}: byte {i} differs: got {actual[i]}, expected {target[i]}")


def attention_bytes(value, batch, active, heads, label):
    if tuple(value.shape) != (batch, heads, 512) or value.dtype != torch.bfloat16:
        raise AssertionError(f"{label}: unexpected attention output {value.shape}, {value.dtype}")
    output = value.detach().cpu().contiguous()
    if not torch.isfinite(output[:active]).all().item():
        raise AssertionError(f"{label}: nonfinite live attention output")
    raw = output.view(torch.uint8).numpy()
    # Stock Arch35 C8 InitOutputTail explicitly writes positive zero for TND
    # [actualRows,T); check this contract independently for each captured op.
    if raw[active:].any():
        raise AssertionError(f"{label}: padded rows [{active},{batch}) were not zeroed")
    return raw[:active].copy()


def mean_replay_us(graph, stream):
    for _ in range(3):
        graph.replay()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record(stream)
    for _ in range(20):
        graph.replay()
    end.record(stream)
    end.synchronize()
    return 1000 * start.elapsed_time(end) / 20


def check_graph(host, device, batch, record_property, *, mtp):
    heads, topk = 8, 2048
    gather = HiSparseNPUOps(host._hisparse_registration).hisparse_gather_compact
    rng = np.random.default_rng(42 + batch)
    initial, pages, stride = make_input(rng, batch * topk)
    current_pages = np.ndarray((pages, BLOCK, WIDTH), np.uint8, initial, GUARD, strides=(stride, WIDTH, 1))
    next_pages = np.ndarray(
        current_pages.shape, np.uint8, initial, GUARD + BLOCK * WIDTH, strides=current_pages.strides
    )
    next_pages[:] = current_pages[:, ::-1]  # Valid pre-existing KV when the plan has no misses.
    # Use valid packed C8 rows so the immediate next QSFA consumer is meaningful.
    pool = host.numpy()
    for start in range(0, len(pool), BLOCK):
        piece = pool[start : start + BLOCK]
        piece[:] = current_pages[(start // BLOCK) % pages, : len(piece)]

    initial_device = torch.from_numpy(initial).to(device)
    slab = initial_device.clone()
    extent = (pages - 1) * stride + BLOCK * WIDTH
    kv = slab[GUARD : GUARD + extent].view(torch.float8_e4m3fn).view(-1, 1, WIDTH)
    offset = GUARD + BLOCK * WIDTH
    destination = slab[offset : offset + extent]
    next_kv = destination.view(torch.float8_e4m3fn).view(-1, 1, WIDTH)
    hot = slab.as_strided((pages, BLOCK, WIDTH), (stride, WIDTH, 1), offset)
    q = torch.from_numpy(rng.normal(0, 0.5, (batch, heads, 576)).astype(np.float32)).to(
        device=device, dtype=torch.bfloat16
    )
    logical = rng.integers(batch * topk, size=(batch, topk), dtype=np.int32)
    physical = (logical // BLOCK) * (2 * BLOCK) + logical % BLOCK
    physical[0, 1] = physical[0, 0]
    physical[0, topk // 2 :] = -1
    if batch > 1:
        physical[-1] = -1
    indices = torch.from_numpy(physical[:, None, :]).to(device)
    seq_q = torch.tensor([batch], dtype=torch.int32, device=device)
    seq_kv = torch.tensor([kv.shape[0]], dtype=torch.int32, device=device)
    scale = 1 / math.sqrt(576)
    host_addr = host._hisparse_registration.address_of(host)
    src = torch.empty((batch, topk), device=device, dtype=torch.int32)
    dst = torch.empty_like(src)
    counts = torch.empty((batch,), device=device, dtype=torch.int32)
    compute = torch.npu.current_stream()
    copy_stream = torch.npu.Stream(device=device)

    def upload(plan):
        for target, data in zip((src, dst, counts), plan):
            target.copy_(torch.from_numpy(data))

    def sfa(view):
        result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query=q,
            key=view,
            value=view,
            sparse_indices=indices,
            scale_value=scale,
            actual_seq_lengths_query=seq_q,
            actual_seq_lengths_kv=seq_kv,
            **SFA_KW,
        )
        return result[0] if isinstance(result, tuple) else result

    def original():
        copy_stream.wait_stream(compute)
        with torch.npu.stream(copy_stream):
            gather(host, hot, src, dst, counts)
        out = sfa(kv)
        compute.wait_stream(copy_stream)
        return out, sfa(next_kv)

    def fused():
        out = torch.ops._C_ascend.FusedPrefetchSFA(
            q,
            kv,
            indices,
            seq_q,
            seq_kv,
            host,
            destination,
            src,
            dst,
            counts,
            scale,
            host_addr,
            pages * BLOCK,
            BLOCK,
            stride,
        )
        return out, sfa(next_kv)

    graphs = []
    outputs = []
    try:
        # Resolve vendor libraries, pageable workspace and any registered kernels outside capture.
        for op in (original, fused):
            upload(make_plan(rng, batch, topk, len(pool), "mixed"))
            slab.copy_(initial_device)
            op()
            torch.npu.synchronize()
            upload(make_plan(rng, batch, topk, len(pool), "empty"))
            slab.copy_(initial_device)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=compute):
                outputs.append(op())
            graphs.append(graph)
            check_bytes(f"B{batch} {op.__name__} dummy capture, zero counts", slab, initial)

        for step, (active, case) in enumerate(replay_cases(batch, topk, mtp)):
            label = f"B{batch} active={active} {case}"
            short_kv = case == "short-kv"
            plan = replay_plan(rng, batch, active, topk, len(pool), "empty" if short_kv else case)
            upload(plan)
            seq_q.fill_(active)
            seq_kv.fill_(1 if short_kv else kv.shape[0])
            q.neg_()
            slots = np.roll(physical, step, axis=0)
            if active < batch:
                # Padded queries would produce real attention if the captured
                # full endpoint leaked into replay. Leave a valid live row too.
                slots[0] = physical[0]
                slots[active:] = physical[0]
            if short_kv:
                # A short KV segment triggers full output initialization.
                # Keep a live row to check that QSFA still writes after the clear.
                slots.fill(-1)
                slots[0, 0] = 0
            indices.copy_(torch.from_numpy(slots[:, None, :]))
            # Make stale physical addresses/contents detectable even when the graph is re-used.
            pool[:, 0] ^= np.uint8(0x80)
            expected = expect_slab(initial, pool, plan, pages, stride)
            reference = {}
            for mode, graph, pair in zip(("original", "fused"), graphs, outputs):
                slab.copy_(initial_device)
                # Outputs are captured persistent buffers. Poison them each time
                # to detect skipped writes and stale output across shape changes.
                for value in pair:
                    value.fill_(float("nan"))
                graph.replay()
                for name, value in zip(("current", "next"), pair):
                    tag = f"{label} {mode} {name} QSFA"
                    raw = attention_bytes(value, batch, active, heads, tag)
                    if short_kv:
                        assert raw[0].any() and not raw[1:].any(), f"{tag}: expected one live output row"
                    if mode == "original":
                        reference[name] = raw
                    elif not np.array_equal(reference[name], raw):
                        index = tuple(np.argwhere(raw != reference[name])[0])
                        raise AssertionError(
                            f"{tag}: live byte {index} is {raw[index]}, expected {reference[name][index]}"
                        )
                check_bytes(f"{label} {mode} slab+guards", slab, expected)
        seq_q.fill_(batch)
        seq_kv.fill_(kv.shape[0])
        indices.copy_(torch.from_numpy(physical[:, None, :]))
        for case, metric in ((str(topk), "mean_replay_us"), ("empty", "zero_miss_mean_replay_us")):
            upload(make_plan(rng, batch, topk, len(pool), case))
            for label, graph in zip(("triton_qsfa", "fused_qsfa"), graphs):
                slab.copy_(initial_device)
                record_property(f"{label}_{metric}", mean_replay_us(graph, compute))
    finally:
        torch.npu.synchronize()
        for graph in graphs:
            graph.reset()


@pytest.mark.parametrize("rows,mtp", [(2, False), (32, False), (64, True)], ids=["b2", "b32", "b32-mtp1"])
def test_fused_prefetch_sfa_graph(rows, mtp, record_property):
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    if not torch.npu.is_available() or not is_950():
        pytest.skip("Requires an Ascend 950 device")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    import_module("vllm_ascend.vllm_ascend_C")
    stream = torch.npu.Stream(device=device)
    host = allocate_mapped_host((8192, WIDTH), torch.uint8)
    try:
        stream.wait_stream(torch.npu.current_stream())
        with torch.inference_mode(), torch.npu.stream(stream):
            check_graph(host, device, rows, record_property, mtp=mtp)
    finally:
        torch.npu.synchronize()
        host._hisparse_registration.close()
