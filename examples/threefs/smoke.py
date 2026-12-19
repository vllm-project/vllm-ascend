# SPDX-License-Identifier: Apache-2.0
"""Run baseline, cold and warm as separate invocations with the same model and table."""

import argparse
import json
import os
from pathlib import Path

import vllm
from vllm.config import KVTransferConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "cold", "warm"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    config = None
    if args.mode != "baseline":
        config = KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "backend": "threefs",
                "use_layerwise": False,
                "threefs_library": os.environ["THREEFS_LIBRARY"],
                "threefs_config": os.environ["THREEFS_LAUNCHER"],
                "threefs_table": os.environ["THREEFS_TABLE"],
                "threefs_namespace": os.environ["THREEFS_NAMESPACE"],
                "threefs_trace": True,
            },
        )
    llm = vllm.LLM(
        model=args.model,
        enforce_eager=True,
        seed=42,
        max_model_len=2048,
        max_num_seqs=2,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=True,
        block_size=128,
        kv_transfer_config=config,
    )
    try:
        params = vllm.SamplingParams(temperature=0, seed=42, max_tokens=8)
        out = llm.generate([{"prompt_token_ids": [1, 2, 3] * 171}], params, use_tqdm=False)[0]
        tokens = list(out.outputs[0].token_ids)
        print("THREEFS_RESULT", os.getpid(), args.mode, tokens, "cached", out.num_cached_tokens, flush=True)
        if not tokens or out.num_cached_tokens != (512 if args.mode == "warm" else 0):
            raise RuntimeError("Unexpected generation or prefix hit count")
        if args.mode == "baseline":
            with args.reference.open("x") as f:
                json.dump(tokens, f)
        elif tokens != json.loads(args.reference.read_text()):
            raise RuntimeError("Output differs from baseline")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=25)


if __name__ == "__main__":
    main()
