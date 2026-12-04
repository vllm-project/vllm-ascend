# SPDX-License-Identifier: Apache-2.0
"""Two-host correctness smoke test using real HIXL and shared host mmap.

Run in an isolated matching vLLM/Ascend/CANN environment, not the CPU test
source loader. There is no benchmark timing or simulated transport fallback.
"""

import argparse
import mmap
import time

import msgspec
import torch
import zmq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["producer", "consumer"])
    parser.add_argument("--endpoint", required=True, help="Local HIXL host:port, unique per process")
    parser.add_argument(
        "--device",
        type=int,
        required=True,
        help="Logical ACL device after visibility mapping",
    )
    parser.add_argument("--control", required=True, help="Producer tcp://host:port for test control")
    parser.add_argument("--block-bytes", type=int, default=4096)
    parser.add_argument("--options", default="{}", help="HIXL string-to-string options as JSON")
    args = parser.parse_args()
    # Import in the NPU validation process after argument parsing.
    from vllm_ascend.ascend_config import HixlECConfig
    from vllm_ascend.distributed.ec_transfer.ec_connector.cpu.hixl import (
        HixlDataTransport,
    )

    if args.block_bytes <= 0:
        parser.error("block-bytes must be positive")
    size = args.block_bytes * 8
    shared = mmap.mmap(-1, size, flags=mmap.MAP_SHARED)
    region = torch.frombuffer(shared, dtype=torch.uint8)
    region.zero_()
    pattern = (torch.arange(size, dtype=torch.int64) % 251).to(torch.uint8)
    if args.role == "producer":
        region.copy_(pattern)
    options = msgspec.json.decode(args.options, type=dict[str, str])
    config = HixlECConfig(endpoint=args.endpoint, device=args.device, options=options)
    transport = HixlDataTransport(args.role, region, args.block_bytes, config)
    ctx = zmq.Context()
    control = ctx.socket(zmq.REP if args.role == "producer" else zmq.REQ)
    control.setsockopt(zmq.LINGER, 0)
    try:
        if args.role == "producer":
            control.bind(args.control)
            assert control.recv() == b"metadata"
            control.send(msgspec.msgpack.encode([transport.get_agent_metadata(), transport.get_mem_descriptor()]))
            # Keep source registration alive until consumer explicitly confirms
            # all native READs have completed. No timer unpins a live source.
            while not control.poll(timeout=10):
                transport.get_new_notifs()
            assert control.recv() == b"verified"
            control.send(b"ok")
            print("PASS: consumer verified registered host bytes")
        else:
            control.setsockopt(zmq.RCVTIMEO, 60000)
            control.connect(args.control)
            control.send(b"metadata")
            metadata, descriptor = msgspec.msgpack.decode(control.recv(), type=tuple[bytes, bytes])
            peer = transport.add_remote_peer(metadata, descriptor)
            # Contiguous merge, arbitrary order, repeated source, and concurrent
            # requests with disjoint destination blocks.
            batches = [([0], [7]), ([0, 1, 2, 3], [1, 2, 3, 4]), ([6, 0, 3], [2, 7, 2])]
            for local, remote in batches:
                handles = [
                    (
                        transport.post_read(local, peer, remote, b"component:read"),
                        local,
                        remote,
                    )
                ]
                verify(transport, region, pattern, handles, args.block_bytes)
            handles = [
                (
                    transport.post_read([0, 1], peer, [3, 4], b"component:a"),
                    [0, 1],
                    [3, 4],
                ),
                (
                    transport.post_read([4, 5], peer, [0, 0], b"component:b"),
                    [4, 5],
                    [0, 0],
                ),
            ]
            verify(transport, region, pattern, handles, args.block_bytes)
            control.send(b"verified")
            assert control.recv() == b"ok"
            print("PASS: HIXL Host mmap READ byte equality (not E->PD or performance acceptance)")
    finally:
        transport.deregister()
        control.close(0)
        ctx.term()
        if not transport.region_in_use():
            del region
            # The transport intentionally owns its tensor until it is dropped.
            del transport
            shared.close()


def verify(transport, region, pattern, handles, block):
    deadline = time.monotonic() + 20
    pending = list(handles)
    while pending:
        for record in list(pending):
            handle, local, remote = record
            state = transport.check_xfer_state(handle)
            if state.startswith("ERR"):
                raise RuntimeError(state)
            if state == "DONE":
                for dst, src in zip(local, remote, strict=True):
                    assert torch.equal(
                        region[dst * block : (dst + 1) * block],
                        pattern[src * block : (src + 1) * block],
                    )
                transport.release_xfer_handle(handle)
                pending.remove(record)
        if time.monotonic() > deadline:
            raise TimeoutError("READ did not settle; transport retains destination mmap if still in flight")
        time.sleep(0.001)


if __name__ == "__main__":
    main()
