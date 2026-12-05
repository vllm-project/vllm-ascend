# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Round-trip one HiSparse Host Source page and one NPU Indexer page on a dedicated remote Store."""

import argparse
import os
import uuid

import torch
import torch_npu  # noqa: F401
from vllm.config import ParallelConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeStoreConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_memfabric import MooncakeMemFabricBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    DEVICE_BUFFER_ALIGNMENT,
    BufferDescriptor,
    MemoryLocation,
)
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.host_pool import allocate_mapped_host


def aligned_region(owner: torch.Tensor) -> torch.Tensor:
    alignment = DEVICE_BUFFER_ALIGNMENT
    return owner.narrow(0, (-owner.data_ptr()) % alignment, alignment)


def round_trip(backend, host: torch.Tensor, indexer: torch.Tensor) -> None:
    prefix = f"hisparse-memfabric-qualification/{uuid.uuid4().hex}"
    print(f"Qualification key prefix: {prefix}", flush=True)
    generator = torch.Generator().manual_seed(2026)
    transfers = []
    checks = []
    # A5 C8, one layer and 128 tokens. The Indexer key and FP32 scale are
    # separate physical ranges in a single slab and belong to one Store key.
    for name, location, region, sizes in (
        ("main", MemoryLocation.HOST, host, [128 * C8_ROW_BYTES]),
        ("indexer", MemoryLocation.DEVICE, indexer, [128 * 128, 128 * 4]),
    ):
        source, target = [], []
        offset = 128
        for size in sizes:
            src = region.narrow(0, offset, size)
            dst = region.narrow(0, region.numel() // 2 + offset, size)
            expected = torch.randint(0, 256, (size,), dtype=torch.uint8, generator=generator)
            src.copy_(expected)
            dst.copy_(expected.bitwise_not())
            source.append(src.data_ptr())
            target.append(dst.data_ptr())
            checks.append((f"{name}/{offset}", expected, dst))
            offset += size + 128
        transfers.append((f"{prefix}/{name}", location, sizes, source, target))

    torch.npu.synchronize()
    for key, location, sizes, src, _ in transfers:
        result = backend.put([key], [src], [sizes], memory_location=location)
        if not isinstance(result, list) or len(result) != 1 or result[0] is not True:
            raise RuntimeError(f"PUT failed for {key}: {result}")
    for key, location, sizes, _, dst in transfers:
        result = backend.get([key], [dst], [sizes], memory_location=location)
        if not isinstance(result, list) or len(result) != 1 or type(result[0]) is not int or result[0] != 0:
            raise RuntimeError(f"GET failed for {key}: {result}")
    torch.npu.synchronize()
    for part, expected, actual in checks:
        if not torch.equal(actual.cpu(), expected):
            raise RuntimeError(f"Byte mismatch in {part}")
    for key, *_ in transfers:
        if backend.store.remove(key, force=True) != 0:
            raise RuntimeError(f"Could not remove qualification key {key}")
    print("Verified Host Source, NPU Indexer keys and NPU Indexer scales byte for byte.")


def run(device: int) -> None:
    config = MooncakeStoreConfig.load_from_env()
    if config.global_segment_size != 0 or config.preferred_segment:
        raise ValueError("Use an isolated remote holder, global_segment_size=0 and preferred_segment=false.")
    if os.getenv("MC_STORE_MEMCPY") != "0" or "MC_FORCE_TCP" in os.environ:
        raise ValueError("Set MC_STORE_MEMCPY=0 and unset MC_FORCE_TCP.")
    torch.npu.set_device(device)
    # Keep ownership of the private OffloadService arena and its original
    # host/device mapping through Store teardown. Only register owned intervals.
    capacity = 2 * DEVICE_BUFFER_ALIGNMENT
    host_owner = allocate_mapped_host((capacity,), torch.uint8, memfabric=True)
    backend = None
    try:
        indexer_owner = torch.empty(capacity, dtype=torch.uint8, device="npu")
        host, indexer = aligned_region(host_owner), aligned_region(indexer_owner)
        backend = MooncakeMemFabricBackend(ParallelConfig())
        backend.register_buffer(
            [
                BufferDescriptor(
                    address=view.data_ptr(),
                    size_bytes=view.numel(),
                    memory_location=location,
                    alignment_bytes=DEVICE_BUFFER_ALIGNMENT,
                )
                for view, location in ((host, MemoryLocation.HOST), (indexer, MemoryLocation.DEVICE))
            ]
        )
        round_trip(backend, host, indexer)
    finally:
        if backend is not None:
            backend.close()
        host_owner._hisparse_registration.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--isolated-test-pool",
        action="store_true",
        required=True,
        help="Confirm that the master and remote segment holder are dedicated to this run",
    )
    parser.add_argument("--device", type=int, default=0, help="Local visible NPU index")
    run(parser.parse_args().device)
