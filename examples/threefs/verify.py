# SPDX-License-Identifier: Apache-2.0
"""Verify a TP1 Qwen3-8B trace from three independent smoke.py invocations."""

import re
import sys
from pathlib import Path


def verify(log: str):
    generations = re.findall(r"THREEFS_RESULT (\d+) (baseline|cold|warm) (\[[\d, ]+\]) cached (\d+)", log)
    if [(mode, int(hit)) for _, mode, _, hit in generations] != [("baseline", 0), ("cold", 0), ("warm", 512)]:
        raise ValueError(f"Unexpected generation results: {generations}")
    if len({pid for pid, *_ in generations}) != 3 or len({tokens for _, _, tokens, _ in generations}) != 1:
        raise ValueError("Expected three processes with identical tokens")
    writes, reads = [], []
    for op, key, size, status, digest in re.findall(
        r"THREEFS_(PUT|GET) key=(\w+) bytes=(\d+) rc=(-?\d+) digest=([0-9a-f]{64})", log
    ):
        if int(status) or int(size) != 18 * 1024 * 1024:
            raise ValueError("Transfer failed or unexpected KV layout")
        (writes if op == "PUT" else reads).append((key, digest))
    if len(writes) != 4 or len({k for k, _ in writes}) != 4 or sorted(writes) != sorted(reads):
        raise ValueError("Missing or mismatched PUT/GET digests")
    if "THREEFS_CHECK 0/4" not in log or "THREEFS_CHECK 4/4" not in log or "3FS transfer failed" in log:
        raise ValueError("Unexpected lookup or transfer status")
    print("PASS: 3 processes, 512 cached tokens, 4 matched SHA-256 digests, 72 MiB each direction")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).read_text())
