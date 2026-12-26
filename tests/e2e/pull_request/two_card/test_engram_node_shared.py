# SPDX-License-Identifier: Apache-2.0
"""Two independent A5 workers read one owner-backed MXFP8 table."""

import json
import mmap
import multiprocessing
import os
import struct
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

import vllm_ascend.ops  # noqa: F401 - initialize operators before the device adaptor
from vllm_ascend import engram_node_shared as shared
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.engram import npu

# Two page-aligned chunks exercise both pointer arrays without a GiB fixture.
CHUNK = mmap.PAGESIZE
ROWS, WIDTH = 2 * CHUNK, 256
KEY = "layers.0.engram.embed.weight"
TIMEOUT = 180


def _write_checkpoint(root):
    scale_key = KEY.removesuffix("weight") + "scale"
    shard = "model.safetensors"
    config = {"engram_layer_ids": [0], "engram_num_embeddings": [ROWS], "engram_head_dim": WIDTH}
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {KEY: shard, scale_key: shard}}))
    # Distinct codes and decoded values catch wrong rows in either pointer array.
    codes = bytearray(ROWS * WIDTH)
    for row, code in ((0, 0x38), (CHUNK - 1, 0xC0), (CHUNK, 0xC8), (ROWS - 1, 0x40)):
        codes[row * WIDTH : (row + 1) * WIDTH] = bytes([code]) * WIDTH
    scales = bytes([126, 128]) * (CHUNK * WIDTH // 64) + bytes([127, 129]) * (CHUNK * WIDTH // 64)
    header = {
        KEY: {"dtype": "F8_E4M3", "shape": [ROWS, WIDTH], "data_offsets": [0, len(codes)]},
        scale_key: {
            "dtype": "F8_E8M0",
            "shape": [ROWS, WIDTH // 32],
            "data_offsets": [len(codes), len(codes) + len(scales)],
        },
    }
    payload = json.dumps(header).encode()
    payload += b" " * (-len(payload) % 8)
    (root / shard).write_bytes(struct.pack("<Q", len(payload)) + payload + codes + scales)


def _worker(rank, endpoint, fingerprint, pipe):
    npu.CHUNK_ROWS = CHUNK  # This worker is a dedicated spawned process.
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    indices = torch.tensor([0, CHUNK - 1, CHUNK, ROWS - 1], device=device, dtype=torch.int32).reshape(-1, 1)
    scale = torch.tensor([0.5, 2.0] * (WIDTH // 64), dtype=torch.bfloat16).repeat_interleave(32)
    expected = torch.tensor([1.0, -2.0, -8.0, 4.0], dtype=torch.bfloat16).unsqueeze(1) * scale
    config = shared.resolve_node_table(endpoint, fingerprint, timeout=TIMEOUT)
    lease = shared.NodeTableLease(key=KEY, **config)
    buffers = []
    try:
        buffers.append(npu.NodeUvaBuffer(lease.fds[0], (ROWS, WIDTH), torch.float8_e4m3fn, device))
        buffers.append(npu.NodeUvaBuffer(lease.fds[1], (ROWS, WIDTH // 32), torch.uint8, device))
        with pipe:
            while True:
                codes, scales = buffers
                actual = npu.gather_dequantize_host_uva(codes, scales, indices).cpu()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                pipe.send([os.fstat(fd).st_ino for fd in lease.fds])
                assert pipe.poll(2 * TIMEOUT), "parent did not request the next lookup or shutdown"
                if pipe.recv() == "exit":
                    break
    finally:
        for buffer in reversed(buffers):
            buffer.close()
        lease.release()


def _stop_worker(worker):
    if worker.is_alive():
        worker.kill()
        worker.join(10)
        assert not worker.is_alive()


def _lookup_result(pipe):
    assert pipe.poll(TIMEOUT), "worker did not complete its lookup"
    return pipe.recv()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="requires Ascend A5 host registration")
def test_surviving_worker_reads_same_node_backing():
    if torch.npu.device_count() < 2:
        pytest.skip("two visible NPUs required")
    ctx = multiprocessing.get_context("spawn")
    with TemporaryDirectory(prefix="engram-") as dirname, ExitStack() as stack:
        root = Path(dirname)
        _write_checkpoint(root)
        fingerprint = shared.checkpoint_layout(root)["fingerprint"]
        endpoint = str(root / "owner.sock")
        owner = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vllm_ascend.shared_engram",
                "--backend",
                "a5",
                "--model",
                dirname,
                "--endpoint",
                endpoint,
            ]
        )
        try:
            generation = shared.resolve_node_table(endpoint, fingerprint, timeout=TIMEOUT)["generation"]
            workers, pipes = [], []
            for rank in range(2):
                parent, child = ctx.Pipe()
                stack.enter_context(parent)
                with child:
                    worker = ctx.Process(target=_worker, args=(rank, endpoint, fingerprint, child))
                    worker.start()
                stack.callback(_stop_worker, worker)
                workers.append(worker)
                pipes.append(parent)
                inodes = _lookup_result(parent)
                status = shared.request(endpoint, {"op": "status"})
                assert status["generation"] == generation
                assert inodes == status["backing_inodes"][KEY]
                assert status["active_leases"] == rank + 1

            pipes[0].send("exit")
            workers[0].join(TIMEOUT)
            assert workers[0].exitcode == 0
            assert shared.request(endpoint, {"op": "status"})["active_leases"] == 1
            pipes[1].send("lookup")
            assert _lookup_result(pipes[1]) == inodes
            pipes[1].send("exit")
            workers[1].join(TIMEOUT)
            assert workers[1].exitcode == 0
            assert shared.request(endpoint, {"op": "drain_if_matches", "generation": generation})["active_leases"] == 0
            assert owner.wait(timeout=10) == 0
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=10)
