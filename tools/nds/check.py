# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Round-trip asymmetric KV pages on an Ascend 950 using a fresh scratch directory."""

import argparse
import tempfile
import time

import torch
import torch_npu  # noqa: F401
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    make_offload_key,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.factory import FSWorkerFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

from vllm_ascend.distributed.kv_transfer import register_nds_backend


def check(root: str, device: torch.device, chunks: int, threads: int) -> None:
    blocks_per_file = 4
    count = chunks * blocks_per_file
    sizes = (65536, 32768)
    expected = [torch.randint(-128, 128, (count, size), dtype=torch.int8) for size in sizes]
    tensors = [CanonicalKVCacheTensor(data.to(device), size) for data, size in zip(expected, sizes)]
    caches = CanonicalKVCaches(tensors, [[CanonicalKVCacheRef(i, n) for i, n in enumerate(sizes)]])
    mapper = FileMapper(
        root_dir=root,
        model_name="nds-check",
        tokens_per_hash=16,
        blocks_per_file=blocks_per_file,
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="int8",
        kv_cache_layout="NHD",
    )
    keys = FSLoadStoreSpec([make_offload_key(i.to_bytes(8, "big"), 0) for i in range(chunks)])
    worker = FSWorkerFactory.create_worker(
        {"fs_backend": "nds", "nds_max_io_threads": threads}, mapper, blocks_per_file, device, caches, root
    )

    def finish(job: int, start: float, n: int) -> None:
        worker.wait({job})
        elapsed = time.perf_counter() - start
        results = worker.get_finished()
        if len(results) != 1 or not results[0].success or results[0].transfer_size != n * sum(sizes):
            raise RuntimeError(f"Unexpected completion for job {job}: {results}")
        print(f"Job {job} transferred {n} blocks in {elapsed:.6f}s ({n * sum(sizes) / elapsed / 2**30:.3f} GiB/s)")

    try:
        src = resolve_device_pointers(GPULoadStoreSpec(list(range(count)), [count], [0]), caches)
        start = time.perf_counter()
        worker.submit_store(1, src, keys)
        finish(1, start, count)
        for job, skip in ((2, 0), (3, 1)):
            for cache in tensors:
                cache.tensor.zero_()
            n = count - skip
            dst = resolve_device_pointers(GPULoadStoreSpec(list(range(n)), [n], [skip]), caches)
            start = time.perf_counter()
            worker.submit_load(job, keys, dst)
            finish(job, start, n)
            for cache, data in zip(tensors, expected):
                actual = cache.tensor.cpu()
                if not torch.equal(actual[:n], data[skip:]) or actual[n:].count_nonzero():
                    raise RuntimeError(f"KV byte mismatch for job {job}")
    finally:
        worker.shutdown()
    print("Full and partial KV byte checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Existing directory on the target filesystem")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("chunks must be positive")
    torch.npu.set_device(args.device)
    register_nds_backend()
    with tempfile.TemporaryDirectory(dir=args.root) as scratch:
        check(scratch, torch.device("npu", args.device), args.chunks, args.threads)
