# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a repeated two-worker HiSparse unified-pool lifecycle validation.

Each iteration transfers selected rows from one worker's shared host KV region
to the other worker's NPU, recalls the block, and reuses the same stable block
ID in the next request. The owner alternates between the two workers so both
directions exercise acquisition, prefix lookup, row H2D, invalidation, and
reacquisition.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == _SCRIPT_DIRECTORY:
    sys.path.pop(0)

PREFIX_KEY = "shared-prefix"
BLOCK_COUNT = 2
ROWS_PER_BLOCK = 16
ROW_WIDTH = 128
SELECTED_ROWS = (0, 3, 15)


def wait_for(path: Path, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(0.02)


def marker(root: Path, name: str, iteration: int) -> Path:
    return root / f"{name}-{iteration}"


def run_worker(role: str, work_dir: str, iterations: int) -> None:
    import torch
    from vllm.v1.hisparse.shared_host_pool import SharedHostBlockAllocator
    from vllm.v1.kv_cache_interface import HostAllocationStatus
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    from vllm_ascend.hisparse.backend import AscendHiSparseBackend
    from vllm_ascend.hisparse.host_pool import MappedHostTensor
    from vllm_ascend.hisparse.unified_memory_pool import UnifiedMemoryPool

    rank = 0 if role == "writer" else 1
    root = Path(work_dir)
    dtype = torch.bfloat16
    row_bytes = ROW_WIDTH * torch.empty((), dtype=dtype).element_size()
    block_bytes = ROWS_PER_BLOCK * row_bytes
    allocator = SharedHostBlockAllocator(root, rank, 2, BLOCK_COUNT)
    region = SharedOffloadRegion(
        "umbp_hisparse_soak",
        BLOCK_COUNT,
        None,
        block_bytes,
        block_bytes,
        mmap_path=str(root / "kv.mmap"),
        populate=False,
    )
    canonical = region.create_next_canonical_view(block_bytes)
    host_cache = canonical.view(dtype).view(BLOCK_COUNT * ROWS_PER_BLOCK, ROW_WIDTH)
    mapping = MappedHostTensor(canonical)
    pool = UnifiedMemoryPool(BLOCK_COUNT)
    pool.register_tensor("indexer", host_cache, ROWS_PER_BLOCK)
    backend = AscendHiSparseBackend()
    backend.check_available()
    destination = torch.empty((len(SELECTED_ROWS), ROW_WIDTH), dtype=dtype, device="npu")
    element_size = dtype.itemsize
    destination_addresses = torch.tensor(
        [destination.data_ptr() + index * ROW_WIDTH * element_size for index in range(len(SELECTED_ROWS))],
        dtype=torch.int64,
    )
    sizes = torch.full((len(SELECTED_ROWS),), ROW_WIDTH * element_size, dtype=torch.int64)
    owns_block = False
    rows_h2d = 0
    started = time.monotonic()

    try:
        for iteration in range(iterations):
            owner = "writer" if iteration % 2 == 0 else "reader"
            is_owner = role == owner
            if is_owner:
                if not owns_block:
                    block_ids = allocator.try_acquire(1, 1)
                    if block_ids != [1]:
                        raise AssertionError(f"{role} received unexpected block IDs {block_ids}")
                    owns_block = True
                pool.activate_blocks([1])
                if pool.bind_block(PREFIX_KEY, 1) != 1:
                    raise AssertionError("stable prefix binding changed its block ID")
                values = torch.tensor(
                    [
                        [iteration * 1000 + 100 + row * ROW_WIDTH + column for column in range(ROW_WIDTH)]
                        for row in range(ROWS_PER_BLOCK)
                    ],
                    dtype=dtype,
                )
                host_cache[ROWS_PER_BLOCK : 2 * ROWS_PER_BLOCK].copy_(values)
                if pool.lookup_block(PREFIX_KEY) != 1:
                    raise AssertionError("prefix lookup did not retain the stable block ID")
                marker(root, "owner-ready", iteration).touch()
                wait_for(marker(root, "recall-requested", iteration))
                if allocator.reclamation_target() != 1:
                    raise AssertionError("shared allocator did not report the reader deficit")
                if allocator.respond_to_recall(1) != 1:
                    raise AssertionError("shared allocator did not accept the recall")
                pool.invalidate_blocks([1])
                if pool.lookup_block(PREFIX_KEY) is not None:
                    raise AssertionError("owner retained a stale prefix mapping")
                allocator.complete_reclamation([1])
                owns_block = False
                marker(root, "owner-released", iteration).touch()
            else:
                wait_for(marker(root, "owner-ready", iteration))
                pool.activate_blocks([1])
                if pool.bind_block(PREFIX_KEY, 1) != 1:
                    raise AssertionError("reader could not bind the shared prefix block")
                addresses = pool.lookup_tensor_rows("indexer", [1] * len(SELECTED_ROWS), SELECTED_ROWS)
                source_addresses = torch.tensor([item.address for item in addresses], dtype=torch.int64)
                with backend.host_to_device_dma():
                    backend.swap_blocks_batch(source_addresses, destination_addresses, sizes)
                torch.npu.synchronize()
                expected = torch.tensor(
                    [
                        [iteration * 1000 + 100 + row * ROW_WIDTH + column for column in range(ROW_WIDTH)]
                        for row in SELECTED_ROWS
                    ],
                    dtype=dtype,
                )
                if not torch.equal(destination.cpu(), expected):
                    raise AssertionError(f"row H2D mismatch at iteration {iteration}")
                rows_h2d += 1
                marker(root, "row-h2d-ok", iteration).touch()
                if allocator.try_acquire(1, 1) != HostAllocationStatus.DEFERRED:
                    raise AssertionError("expected shared block recall to be deferred")
                marker(root, "recall-requested", iteration).touch()
                wait_for(marker(root, "owner-released", iteration))
                pool.invalidate_blocks([1])
                if pool.lookup_block(PREFIX_KEY) is not None:
                    raise AssertionError("reader retained a stale prefix mapping")
                block_ids = allocator.try_acquire(1, 1)
                if block_ids != [1]:
                    raise AssertionError(f"reader received unexpected reacquired IDs {block_ids}")
                pool.activate_blocks([1])
                if pool.bind_block(PREFIX_KEY, 1) != 1:
                    raise AssertionError("reacquired block changed its stable ID")
                owns_block = True

            marker(root, "iteration-done", iteration).touch()

        if owns_block:
            pool.invalidate_blocks([1])
            allocator.rollback_grant([1])
            marker(root, "final-release", 0).touch()
        else:
            wait_for(marker(root, "final-release", 0))
        torch.npu.synchronize()
        elapsed = time.monotonic() - started
        print(
            f"HISPARSE_UMBP_SOAK_WORKER role={role} iterations={iterations} row_h2d={rows_h2d} elapsed={elapsed:.2f}s"
        )
    finally:
        mapping.close()
        del mapping, pool, host_cache, canonical
        region.cleanup()
        allocator.close()


def run_soak(iterations: int, writer_device: str, reader_device: str) -> None:
    work_dir = Path(f"/tmp/umbp_hisparse_soak_{os.getpid()}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    script = Path(__file__).resolve()
    processes: list[subprocess.Popen[bytes]] = []
    timeout = max(300.0, iterations * 5.0)
    try:
        base_env = os.environ.copy()
        for role, visible in (("reader", reader_device), ("writer", writer_device)):
            env = base_env | {"ASCEND_VISIBLE_DEVICES": visible}
            processes.append(
                subprocess.Popen(
                    [sys.executable, str(script), role, work_dir, str(iterations)],
                    env=env,
                )
            )
        for process in processes:
            return_code = process.wait(timeout=timeout)
            if return_code != 0:
                raise SystemExit(f"HiSparse unified-pool soak worker failed with code {return_code}")
        print(f"HISPARSE_UMBP_SOAK_RESULT PASS iterations={iterations} row_h2d={iterations}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
        shutil.rmtree(work_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--writer-device", default="1")
    parser.add_argument("--reader-device", default="2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    run_soak(args.iterations, args.writer_device, args.reader_device)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        run_worker(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        main()
