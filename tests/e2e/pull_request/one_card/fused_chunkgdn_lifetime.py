# SPDX-License-Identifier: Apache-2.0
"""Check asynchronous input lifetime and allocator reuse on one NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.tilelang.gdn.compiler import load_specification
from vllm_ascend.ops.tilelang.gdn.runtime import get_runtime

from .fused_chunkgdn_validation import inputs


def check_lifetime(artifact_dir):
    spec = load_specification(artifact_dir)
    runtime = get_runtime(True, artifact_dir)

    def run(xs, stream_ordered=False):
        q, k, v, g, beta, state, z, weight, meta = xs
        output, final_state = runtime(
            q,
            k,
            v,
            g,
            beta,
            state,
            128**-0.5,
            meta,
            z=z,
            weight=weight,
            stream_ordered=stream_ordered,
        )
        return output.clone(), final_state.clone()

    expected = []
    for seed in range(16):
        xs = inputs([1024], "token", seed=seed, hv=spec.value_heads, hk=spec.key_heads)
        expected.append(tuple(t.cpu() for t in run(xs)))
    del xs
    torch.npu.synchronize()
    rows = []
    parent = torch.npu.current_stream()
    for cross_stream, stream_ordered in ((False, False), (False, True), (True, False)):
        stream = torch.npu.Stream() if cross_stream else parent
        outputs = []
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        for seed in range(16):
            xs = inputs([1024], "token", seed=seed, hv=spec.value_heads, hk=spec.key_heads)
            if cross_stream:
                stream.wait_stream(parent)
            with torch.npu.stream(stream):
                outputs.append(run(xs, stream_ordered=stream_ordered))
            del xs
            # Match the size of the interleaved QKV/Z parents and overwrite
            # a reusable allocation on the producer stream after enqueueing.
            scratch = torch.empty(
                (1024, 2 * (spec.key_heads + spec.value_heads) * 128), dtype=torch.bfloat16, device="npu"
            )
            scratch.fill_(123)
            del scratch
        queued = torch.npu.memory_allocated()
        peak = torch.npu.max_memory_allocated()
        parent.wait_stream(stream)
        torch.npu.synchronize()
        exact = all(
            torch.equal(o.cpu(), eo) and torch.equal(s.cpu(), es) for (o, s), (eo, es) in zip(outputs, expected)
        )
        rows.append(
            dict(
                cross_stream=cross_stream,
                stream_ordered=stream_ordered,
                requests=16,
                exact=exact,
                before_bytes=before,
                queued_bytes=queued,
                peak_bytes=peak,
            )
        )
        del outputs
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    rows = check_lifetime(args.artifact_dir)
    args.output_json.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows), flush=True)
    if not all(row["exact"] for row in rows):
        raise SystemExit("Asynchronous input lifetime regression")


if __name__ == "__main__":
    main()
