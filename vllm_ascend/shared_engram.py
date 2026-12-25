# SPDX-License-Identifier: Apache-2.0
"""Persistent shared Engram owner: python -m vllm_ascend.shared_engram."""

import argparse
import json
import signal
import threading
import time
from pathlib import Path


def load_tables(owner, model, stop):
    import torch
    from safetensors import safe_open

    from vllm_ascend.models.deepseek_v41.engram.shared_pool import shard_range

    root = Path(model)
    config = json.loads((root / "config.json").read_text())["text_config"]
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    width = config["engram_head_dim"]
    if width != 256:
        raise ValueError("Shared Engram currently supports width256/group32 INT8 tables")
    shapes = list(zip(config["engram_layer_ids"], config["engram_num_embeddings"], strict=True))
    # Reject incompatible checkpoint layouts before the first physical allocation.
    specs: list[tuple[str, int, int, torch.dtype]] = []
    for layer, rows in shapes:
        for suffix, columns, allowed, target in [
            ("weight", width, {"I8", "INT8"}, torch.int8),
            ("scale", width // 32, {"F32", "F8_E8M0"}, torch.float32),
        ]:
            key = f"layers.{layer}.engram.embed.{suffix}"
            with safe_open(root / index[key], framework="pt", device="cpu") as file:
                source = file.get_slice(key)
                if source.get_shape() != [rows, columns] or source.get_dtype() not in allowed:
                    raise ValueError(f"Unsupported shared Engram checkpoint layout: {key}")
            specs.append((key, rows, columns, target))
    packed = None
    if owner.shard_count > 1:
        packed = owner.add_packed(specs)
    for layer, rows in shapes:
        weight_key = f"layers.{layer}.engram.embed.weight"
        scale_key = f"layers.{layer}.engram.embed.scale"
        first, last = shard_range(rows, owner.shard_index, owner.shard_count)
        if packed is None:
            codes = owner.add(weight_key, rows, width, torch.int8)
            scales = owner.add(scale_key, rows, width // 32, torch.float32)
        with (
            safe_open(root / index[weight_key], framework="pt", device="cpu") as weights,
            safe_open(root / index[scale_key], framework="pt", device="cpu") as scale_file,
        ):
            weight = weights.get_slice(weight_key)
            scale = scale_file.get_slice(scale_key)
            for start in range(first, last, 65536):
                if stop.is_set():
                    raise InterruptedError("Shared Engram loading cancelled")
                end = min(start + 65536, last)
                if packed is None:
                    codes.publish(start - first, weight[start:end])
                    scales.publish(start - first, scale[start:end].float())
                else:
                    for key, source in ((weight_key, weight[start:end]), (scale_key, scale[start:end].float())):
                        source = source.contiguous().view(torch.int8).reshape(-1, 1)
                        meta = owner.manifest["tensors"][key]
                        row_bytes = meta["width"] * (1 if meta["dtype"] == "int8" else 4)
                        packed.publish(meta["byte_offset"] + (start - first) * row_bytes, source)
        print(json.dumps(dict(stage="LAYER_LOADED", layer=layer, rows=rows)), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="For other backends, use --backend a2 or a5 followed by --help."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", required=True, choices=("a3",))
    parser.add_argument("--endpoint", required=True, help="Reachable owner control host:port")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--store-url", help="MemFabric BM store URL; default: an available port on endpoint host")
    parser.add_argument("--max-consumers", type=int, default=64, help="Maximum simultaneous consumer workers")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--generation", help="Shared unique generation for sharded owners")
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401

    # Initialize the normal operator registry before Engram's DeviceOperator import.
    import vllm_ascend.ops  # noqa: F401
    from vllm_ascend.models.deepseek_v41.engram.shared_pool import (
        SharedPoolOwner,
        checkpoint_identity,
        has_ple_checkpoint,
        parse_endpoint,
    )

    parse_endpoint(args.endpoint)
    torch.npu.set_device(args.device)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    checkpoint = None
    if has_ple_checkpoint(args.model):
        if args.shard_count != 1:
            raise ValueError("Shared PLE does not support sharded owners")
        from vllm_ascend.models.qwen4_exp.ple_embedding import PLECheckpoint

        checkpoint = PLECheckpoint(args.model)
    identity = checkpoint.identity if checkpoint is not None else checkpoint_identity(args.model)
    owner = SharedPoolOwner(
        args.endpoint,
        identity,
        device=f"npu:{args.device}",
        store_url=args.store_url,
        world_size=args.max_consumers + args.shard_count,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        generation=args.generation,
    )
    try:
        if checkpoint is None:
            load_tables(owner, args.model, stop)
        else:
            checkpoint.load_bm(owner, stop)
        owner.ready()
        print(json.dumps(dict(stage="POOL_READY", endpoint=args.endpoint, generation=owner.generation)), flush=True)
        stop.wait()
    finally:
        # Do not free memory while consumers still hold mappings. SIGKILL is
        # deliberately not a graceful-stop mechanism; use a new generation after it.
        while not owner.closed:
            try:
                owner.close(timeout=5)
            except TimeoutError:
                print("POOL_DRAINING waiting for consumers", flush=True)
            except Exception as exc:
                print(f"POOL_CLEANUP_ERROR retrying: {exc}", flush=True)
                time.sleep(5)
        print("POOL_CLOSED", flush=True)


def dispatch():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--backend", choices=("a2", "a3", "a5"))
    parser.add_argument("--endpoint", default="")
    args, _ = parser.parse_known_args()
    if args.backend == "a5" and args.endpoint.startswith("/"):
        from vllm_ascend.engram_node_shared import run_cli

        run_cli()
    elif args.backend in ("a2", "a5"):
        from vllm_ascend.shared_engram_rdma import main as rdma_main

        rdma_main()
    else:
        main()


if __name__ == "__main__":
    dispatch()
