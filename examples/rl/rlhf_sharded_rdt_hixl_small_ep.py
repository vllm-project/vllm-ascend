# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM 24420b7a341a examples/rl/rlhf_sharded_rdt_small_ep.py
"""Four-NPU HIXL weight sync with two FSDP2 trainers and two expert-parallel workers.

Run python examples/rl/rlhf_sharded_rdt_hixl_small_ep.py with the verified vLLM revision
and repository Ray (legacy vLLM requires Ray >= 2.56).
RDT_MODEL selects the MoE checkpoint. By default the trainers initialize the
same seeded weights and the server starts with dummy weights. Generation must
change after the first update and remain stable after the second.

Set RDT_CHECKPOINT_VERIFY_DIR to a shared directory to start both sides from
the same BF16 checkpoint. Each of five updates clears the inference parameters,
then checks every local parameter hash. The final norm alternates sign to detect stale reads.
RDT_RESULT_PATH optionally records generation and shutdown checks.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import ray
import requests
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from ray.util.placement_group import placement_group, placement_group_table
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from rdt_hixl_vllm_serve import (
    http_generate,
    launch_vllm_serve,
    pause_generation,
    resume_generation,
    shutdown_server,
    wait_for_server,
)
from rdt_hixl_weight_source import CheckpointNameSource
from torch.distributed.fsdp import fully_shard
from transformers import AutoConfig, AutoModelForCausalLM
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.utils.network_utils import get_open_port

from vllm_ascend.distributed.weight_transfer.sharded_rdt_trainer import (
    ShardedRDTTrainerInitInfo,
)

# Weights are built, never loaded, so this costs a config fetch -- but every rank
# materializes the model before sharding, so the default wants a 40 GiB card.
MODEL_NAME = os.environ.get("RDT_MODEL", "Qwen/Qwen1.5-MoE-A2.7B")
RAY_NAMESPACE = "sharded_rdt_hixl_small_ep_example"
VLLM_PORT = int(os.environ.get("RDT_VLLM_PORT", "8100"))
VLLM_ENDPOINT = f"http://127.0.0.1:{VLLM_PORT}"

FSDP_WORLD_SIZE = 2
INFERENCE_TP_SIZE = 1
INFERENCE_DP_SIZE = 2
NUM_INFERENCE_CONSUMERS = INFERENCE_TP_SIZE * INFERENCE_DP_SIZE

PROMPTS = ["The capital of France is", "The future of AI is"]


class FSDPTrainWorker:
    """One FSDP2 rank per NPU. Identical to the 8-NPU example's worker: the
    sharded-RDT engine owns the HIXL serve surface, so this stays a plain Ray
    actor with no producer mixin."""

    def __init__(self, model_name, rank, world_size, master_addr, master_port):
        self.rank = rank
        self.engine = None
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        assigned = ray.get_runtime_context().get_accelerator_ids()["NPU"][0]
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        # When Ray leaves visibility untouched, IDs already index the whole
        # local device set. A per-actor mask instead needs a local index.
        device_index = visible.split(",").index(str(assigned)) if visible else int(assigned)
        torch.npu.set_device(device_index)
        print(f"[trainer] rank={rank} physical={assigned} logical={device_index}", flush=True)
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)

        # Same seed on every rank, so the shards compose into ONE model rather
        # than a blend of independent inits -- the second sync's stability check
        # is only meaningful against coherent weights.
        torch.manual_seed(0)
        if os.getenv("RDT_CHECKPOINT_VERIFY_DIR"):
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("npu")
        else:
            config = AutoConfig.from_pretrained(model_name)
            with torch.device("npu"):
                model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        for layer in model.model.layers:
            fully_shard(layer)
        fully_shard(model)
        self.model = model

    def get_rank(self):
        return self.rank

    def setup_engine(self, vllm_endpoint: str):
        from vllm_ascend.distributed.weight_transfer import _register_sharded_rdt

        _register_sharded_rdt()
        self.engine = WeightTransferTrainerFactory.trainer_init(
            ShardedRDTTrainerInitInfo(
                rank=self.rank,
                num_consumers=NUM_INFERENCE_CONSUMERS,
                trainer_actor_namespace=RAY_NAMESPACE,
                **({"buffer_bytes": 2 << 20, "num_buffers": 2} if os.environ.get("RDT_CHECKPOINT_VERIFY_DIR") else {}),
            ),
            client=HTTPVLLMWeightSyncClient(vllm_endpoint),
            source=CheckpointNameSource(self.model),
        )

    @torch.no_grad()
    def sync_weights(self, toggle_norm=False):
        if self.engine is None:
            raise RuntimeError("Set up the weight transfer engine before syncing")
        if toggle_norm:
            # Mutate the actual FSDP shards in place, keeping their addresses stable.
            self.model.model.norm.weight.neg_()
        self.engine.send_weights()

    def close(self):
        if self.engine is not None:
            self.engine.shutdown()
        dist.destroy_process_group()


def main():
    assert torch.npu.device_count() >= 4, "Select four NPUs before starting this example"
    verify_dir = os.environ.get("RDT_CHECKPOINT_VERIFY_DIR")
    if verify_dir:
        Path(verify_dir).mkdir(parents=True, exist_ok=True)
        verify_dir = tempfile.mkdtemp(prefix="hixl-", dir=Path(verify_dir).resolve())
        os.environ["RDT_CHECKPOINT_VERIFY_DIR"] = verify_dir
        print(f"[verify] per-rank checkpoint reports in {verify_dir}", flush=True)
    # Ship a minimal working_dir (this example dir) so Ray actors do NOT inherit
    # a workspace snapshot that shadows the editable vLLM install.
    runtime_env: dict[str, object] = {
        "py_executable": sys.executable,
        "working_dir": os.path.dirname(os.path.abspath(__file__)),
    }
    forwarded = {
        k: os.environ[k]
        for k in (
            "RDT_CHECKPOINT_VERIFY_DIR",
            "HCCL_CONNECT_TIMEOUT",
            "HCCL_EXEC_TIMEOUT",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
        )
        if k in os.environ
    }
    if forwarded:
        runtime_env["env_vars"] = forwarded
    if not ray.is_initialized():
        try:
            ray.init(address="auto", runtime_env=runtime_env, namespace=RAY_NAMESPACE)
        except (ConnectionError, RuntimeError):
            # No cluster to join (a bare CI runner): start one on this node.
            # `launch_vllm_serve` hands the child this cluster's address, which
            # it needs -- vLLM's ray DP backend would otherwise start its own.
            ray.init(
                address="local",
                resources={"NPU": 4},
                num_cpus=12,
                object_store_memory=512 << 20,
                runtime_env=runtime_env,
                namespace=RAY_NAMESPACE,
            )

    assert ray.available_resources().get("NPU", 0) >= 4, "Four idle NPUs required"
    print(f"[init] model {MODEL_NAME}, {FSDP_WORLD_SIZE} trainer + {INFERENCE_DP_SIZE} inference NPUs")

    # Reserve the trainer's NPUs BEFORE launching the server, so the server's DP
    # workers take the node's remaining two. STRICT_PACK keeps the trainer's
    # all-gathers on one node's HCCL -- here that is the only node anyway.
    trainer_pg = placement_group([{"NPU": 1, "CPU": 1}] * FSDP_WORLD_SIZE, strategy="STRICT_PACK")
    ray.get(trainer_pg.ready())
    pg_node_id = next(iter(placement_group_table(trainer_pg)["bundles_to_node_id"].values()))
    master_addr = next(n["NodeManagerAddress"] for n in ray.nodes() if n["NodeID"] == pg_node_id)

    @ray.remote(
        num_cpus=0,
        scheduling_strategy=PlacementGroupSchedulingStrategy(placement_group=trainer_pg),
    )
    def _free_port():
        return get_open_port()

    master_port = ray.get(_free_port.remote())

    worker_cls = ray.remote(resources={"NPU": 1})(FSDPTrainWorker)
    workers = [
        worker_cls.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=trainer_pg, placement_group_bundle_index=rank
            ),
        ).remote(MODEL_NAME, rank, FSDP_WORLD_SIZE, master_addr, master_port)
        for rank in range(FSDP_WORLD_SIZE)
    ]
    ray.get([w.get_rank.remote() for w in workers])
    print(f"[init] {FSDP_WORLD_SIZE} FSDP trainer workers ready (seeded weights).")

    server = launch_vllm_serve(
        MODEL_NAME,
        tensor_parallel_size=INFERENCE_TP_SIZE,
        data_parallel_size=INFERENCE_DP_SIZE,
        enable_expert_parallel=True,
        port=VLLM_PORT,
        load_format="auto" if verify_dir else "dummy",
        extra_args=[
            *(["--worker-cls", "rdt_hixl_checkpoint_worker.CheckpointWorker"] if verify_dir else []),
            "--max-model-len",
            "128",
            "--max-num-seqs",
            "8",
            "--max-num-batched-tokens",
            "128",
            "--kv-cache-memory-bytes",
            str(256 << 20),
            "--all2all-backend",
            "allgather_reducescatter",
            "--additional-config",
            json.dumps({"weight_nz_mode": 0}),
        ],
    )

    def disconnect():
        HTTPVLLMWeightSyncClient(VLLM_ENDPOINT).shutdown_weight_transfer_engine()
        ray.get([w.close.remote() for w in workers])

    connected = False
    try:
        wait_for_server(VLLM_ENDPOINT, server)

        before = http_generate(VLLM_ENDPOINT, MODEL_NAME, PROMPTS)
        print("[generate] BEFORE sync:")
        for p, t in zip(PROMPTS, before):
            print(f"  {p!r} -> {t!r}")

        print("[sync] building trainer engines...")
        t0 = time.perf_counter()
        connected = True
        ray.get([w.setup_engine.remote(VLLM_ENDPOINT) for w in workers])
        print(f"[sync] engine setup took {time.perf_counter() - t0:.2f}s")

        pause_generation(VLLM_ENDPOINT)
        t0 = time.perf_counter()
        ray.get([w.sync_weights.remote() for w in workers])
        print(f"[sync] iter 0 took {time.perf_counter() - t0:.3f}s")
        resume_generation(VLLM_ENDPOINT)

        after = http_generate(VLLM_ENDPOINT, MODEL_NAME, PROMPTS)
        print("[generate] AFTER sync (the trainer's weights):")
        for p, t in zip(PROMPTS, after):
            print(f"  {p!r} -> {t!r}")

        # The byte check also exercises the steady-state pipeline and ring wrap.
        rounds = 5 if verify_dir else 2
        changed_output = None
        recovered = False
        for iteration in range(1, rounds):
            pause_generation(VLLM_ENDPOINT)
            t0 = time.perf_counter()
            inject = iteration == 1 and os.environ.get("RDT_RESULT_PATH")
            if verify_dir and inject:
                (Path(verify_dir) / "inject-rank-1").touch()
            ray.get([w.sync_weights.remote(toggle_norm=bool(verify_dir)) for w in workers])
            if verify_dir and inject:
                directory = Path(verify_dir)
                response = requests.get(f"{VLLM_ENDPOINT}/is_paused", timeout=60)
                response.raise_for_status()
                assert response.json()["is_paused"], "generation resumed before all ranks agreed"
                failed = json.loads((directory / "failed-rank-1.json").read_text())
                assert list(failed) == ["model.norm.weight"]
                assert json.loads((directory / "rank-1.json").read_text())["round"] == 1
                (directory / "replay").touch()
                ray.get([w.sync_weights.remote() for w in workers])
                (directory / "replay").unlink()
                recovered = True
            if verify_dir:
                for rank in range(INFERENCE_DP_SIZE):
                    receipt = json.loads((Path(verify_dir) / f"rank-{rank}.json").read_text())
                    assert receipt["round"] == iteration + 1 and not receipt["mismatches"], receipt
            print(f"[sync] iter {iteration} took {time.perf_counter() - t0:.3f}s")
            resume_generation(VLLM_ENDPOINT)
            if verify_dir and iteration % 2:
                current = http_generate(VLLM_ENDPOINT, MODEL_NAME, PROMPTS)
                if changed_output is not None:
                    assert current == changed_output, "same updated checkpoint produced different outputs"
                changed_output = current
        again = http_generate(VLLM_ENDPOINT, MODEL_NAME, PROMPTS)

        if verify_dir:
            for rank in range(INFERENCE_DP_SIZE):
                report = json.loads((Path(verify_dir) / f"rank-{rank}.json").read_text())
                assert report["round"] == rounds and report["parameters"] > 0 and not report["mismatches"], report
                assert report["planned_read_bytes"] > 0, report
                assert not report["fallback_names"], report
                assert report["buckets"] > report["slots"] == 2 and report["slot_waits"] > 0, report
                print(f"[verify] rank={rank} {report}", flush=True)
                assert report["norm_direct"] and report["changed_rounds"] == [2, 4], report
            assert after == before, "checkpoint generation changed after transfer"
        else:
            assert after != before, f"generation did not change across the weight sync: {before!r}"
        assert again == after, f"repeated sync changed generation: {after!r} then {again!r}"
        # Disconnect consumers before deregistering the trainer's arenas.
        disconnect()
        connected = False
        print("[shutdown] consumers and producers released", flush=True)

        if result_path := os.environ.get("RDT_RESULT_PATH"):
            Path(result_path).write_text(
                json.dumps(
                    {
                        "before": before,
                        "after": after,
                        "again": again,
                        "changed": after != before,
                        "verified_rounds": rounds if verify_dir else 0,
                        "changed_rounds": report["changed_rounds"] if verify_dir else [],
                        "stable": again == after,
                        "shutdown": True,
                        "recovered": recovered,
                    },
                    indent=2,
                )
            )
    except Exception as error:
        if connected:
            try:
                disconnect()
            except Exception as cleanup_error:
                note = f"HIXL teardown incomplete, coordinated recovery required: {cleanup_error}"
                if sys.version_info >= (3, 11):
                    error.add_note(note)
                else:
                    print(note, file=sys.stderr)
        raise
    finally:
        shutdown_server(server)
        ray.shutdown()


if __name__ == "__main__":
    try:
        main()
    finally:
        ray.shutdown()
