# SPDX-License-Identifier: Apache-2.0
"""Exercise the single-participant shared runtime on an NPU with an O_DIRECT fixture."""

import errno
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.ascend_config import EngramSSDConfig
from vllm_ascend.models.deepseek_v41.engram.ssd.unified_runtime import UnifiedEngramSSDRuntime


@pytest.mark.parametrize("force_full_read", [False, True])
def test_layer_publication_lookahead_and_window_reuse(tmp_path, force_full_read):
    # Include a physical padding interval between the two packed tables.
    base, size, width = 4608, 4096, 24
    rng = np.random.default_rng(9317)
    codes = rng.integers(-120, 120, (base + size, 256), dtype=np.int8)
    scales = np.ones((base + size, 8), np.float32)
    packed = tmp_path / "weights.bin"
    np.concatenate((codes.view(np.uint8), scales.view(np.uint8)), 1).tofile(packed)
    try:
        direct_fd = os.open(packed, os.O_RDONLY | os.O_DIRECT)
    except OSError as error:
        if error.errno in (errno.EINVAL, errno.EOPNOTSUPP):
            pytest.skip("Run with TMPDIR on an O_DIRECT-capable filesystem")
        raise
    os.close(direct_fd)
    cfg = EngramSSDConfig(
        enabled=True,
        manifest="fixture",
        artifact_version="test",
        table_paths=[str(packed)],
        cache_payload_bytes=1024 * 288,
        total_host_budget_bytes=32 << 20,
        prefill_lookahead=True,
        force_full_read=force_full_read,
        threads_per_disk=2,
        queue_depth=16,
        io_setup_events=32,
    )
    specs = [
        SimpleNamespace(layer_id=layer_id, packed_global_base=b, logical_rows=size, codes_dtype="I8")
        for layer_id, b in [(1, 0), (14, base)]
    ]
    manifest = SimpleNamespace(specs=specs, row_bytes=288, intervals=lambda: [(0, size), (base, base + size)])
    device = torch.device("npu", torch.npu.current_device())
    rt = UnifiedEngramSSDRuntime(
        cfg, manifest, device=device, num_layers=2, total_hash_cols=width, col_start=0, col_count=width, max_tokens=128
    )
    buffers = {layer_id: torch.zeros((128, width * 256), dtype=torch.bfloat16, device=device) for layer_id in (1, 14)}
    mask = torch.zeros(128, dtype=torch.bool, device=device)
    rt.bind_outputs(buffers, mask)

    def inputs(n):
        h = rng.integers(0, size, (n, 2, width), dtype=np.int32)
        h[:, :, -1] = h[:, :, 0]
        h[0, :, 2:4] = [-1, size]
        keep = np.arange(n) % 4 != 2
        return torch.from_numpy(h).to(device), torch.from_numpy(keep).to(device), h, keep

    def check(layer_id, output, host_hashes, valid):
        index = (1, 14).index(layer_id)
        ids = host_hashes[:, index]
        ok = (ids >= 0) & (ids < size) & valid[:, None]
        expected = np.zeros((*ids.shape, 256), np.float32)
        expected[ok] = codes[ids[ok] + (base if index else 0)]
        actual = output[: len(ids)].view(*ids.shape, 256).cpu().float().numpy()
        np.testing.assert_array_equal(actual, expected)

    publish = rt.directory.publish
    entered, release = threading.Event(), threading.Event()

    def gated(lease, **kwargs):
        if lease.layer == 1:
            entered.set()
            assert release.wait(30), "L1 consumer never advanced while L14 publication was held"
        return publish(lease, **kwargs)

    try:
        # One decode batch, with one distinct row per layer. Repeat
        # on a fully warm directory and verify completed native reads and values.
        h, m, gold, keep = inputs(24)
        gold.fill(11)
        keep[:] = True
        h.copy_(torch.from_numpy(gold))
        m.copy_(torch.from_numpy(keep))
        for cold in (True, False):
            before = rt.directory.reader_counts()
            rt.prepare(h, m, output_buffers=buffers)
            rt.finish_execution()
            for layer_id in (1, 14):
                check(layer_id, buffers[layer_id], gold, keep)
            rows = 576 if force_full_read else int(cold)
            after = rt.directory.reader_counts()
            assert [end[1] - start[1] for start, end in zip(before, after)] == [rows, rows]
        rt.directory.publish = gated
        assert rt.take_prefill(None, wants_prefetch=True) is None
        h, m, gold, keep = inputs(24)
        rt.prepare(h, m, output_buffers=buffers)
        rt.consume_layer(1)
        assert entered.wait(30)
        check(1, buffers[1], gold, keep)
        release.set()
        rt.consume_layer(14)
        check(14, buffers[14], gold, keep)
        rt.directory.publish = publish
        # Queue two successive next-chunk predictions, alternating both banks.
        for key in (("req", 1, 24, 48), ("req", 1, 48, 72)):
            h, m, gold, keep = inputs(24)
            stream = torch.npu.current_stream()
            marker = torch.npu.Event()
            marker.record(stream)

            def stage(stream=stream, marker=marker, key=key, h=h, m=m):
                with torch.npu.stream(stream):
                    stream.wait_event(marker)
                    rt.queue_prefill(key, h, m, 27, stream)

            rt.defer_prefill(stage)
            rt.finish_execution()
            p = rt.take_prefill(key, wants_prefetch=key[-1] == 48)
            for layer_id in (1, 14):
                rt.consume_layer(layer_id)
                check(layer_id, p["engram_lookups"][layer_id], gold, keep)
                assert torch.count_nonzero(p["engram_lookups"][layer_id][24:]).item() == 0
        rt.finish_execution()
        # Larger local batches exercise bounded windows and the parallel L14 planner.
        h, m, gold, keep = inputs(96)
        rt.prepare(h, m, output_buffers=buffers)
        for layer_id in (1, 14):
            rt.consume_layer(layer_id)
            check(layer_id, buffers[layer_id], gold, keep)
        rt.finish_execution()
        # Reader failures wake every publisher and permanently fail the shared session.
        os.truncate(packed, 0)
        h, m, gold, keep = inputs(96)
        rt.prepare(h, m, output_buffers=buffers)
        with pytest.raises(RuntimeError, match="shared Engram publish") as exc_info:
            rt.finish_execution()
        assert isinstance(exc_info.value.__cause__, OSError)
        rt.prepare(h, m, output_buffers=buffers)
        with pytest.raises(RuntimeError, match="shared Engram (reserve|publish)"):
            rt.finish_execution()
    finally:
        release.set()
        rt.close()
