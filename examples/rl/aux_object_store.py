# SPDX-License-Identifier: Apache-2.0
"""Return routed experts through a shared filesystem instead of inline rows.

The engine writes every complete routed-experts block to
``VLLM_ASCEND_AUX_OBJECT_STORE`` and a per-request manifest that lists the
objects in position order.  Run on an Ascend node with the vLLM-Ascend image:

    VLLM_ASCEND_AUX_OBJECT_STORE=/tmp/aux-objects \
    VLLM_ASCEND_AUX_OBJECT_PREFIX=run1 \
    python examples/rl/aux_object_store.py --model Qwen/Qwen3-30B-A3B --tp 8
"""

import argparse
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def main() -> None:
    from vllm import LLM, SamplingParams

    from vllm_ascend.aux_output import read_aux_manifest, read_aux_rows

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--prompt", default="Hello, please introduce yourself. " * 80)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()

    store_root = os.environ["VLLM_ASCEND_AUX_OBJECT_STORE"]
    prefix = os.environ.get("VLLM_ASCEND_AUX_OBJECT_PREFIX", "aux")
    base = os.path.join(store_root, prefix)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        enable_return_routed_experts=True,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    )
    output = llm.generate([args.prompt], SamplingParams(max_tokens=args.max_tokens, temperature=0.0))[0]
    completion = output.outputs[0]
    inline = completion.routed_experts
    print("request:", output.request_id)
    print("inline rows:", None if inline is None else inline.shape)
    print("aux_objects:", getattr(output, "aux_objects", None))

    manifest = read_aux_manifest(base, output.request_id)
    rows = read_aux_rows(base, manifest)
    print("object rows:", rows.shape)
    if inline is not None:
        n = len(manifest["objects"]) * manifest["block_size"]
        print("equal to inline prefix:", bool((rows == inline[:n]).all()))


if __name__ == "__main__":
    main()
