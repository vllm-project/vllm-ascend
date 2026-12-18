# A3 whole-card sleep benchmark

This is an isolated research recipe for W10 in vLLM-Ascend issue #22572.
It compares the shipped sleep implementation, the worker-restart experiment
in PR #25780 and a cooperative HAL extension that keeps inference workers
alive. Start with the CPU-only summary.

```bash
python3 benchmarks/sleep_checkpoint/summarize.py
```

## Known limitations

- **Benchmark only.** Installing this branch or passing `--enable-sleep-mode`
  alone cannot activate the prototype. The launcher patches Worker and CaMem
  in a scratch copy of the pinned image package and preloads a user-space
  library. It leaves installed packages and the host driver unchanged.
  The adapter depends on private torch_npu and Triton interfaces.
- **Cooperative recovery.** Workers keep their PIDs, but device contexts,
  HCCL groups and graphs must be recreated. Drain all work first and use one
  dedicated device per worker. The adapter cannot discover arbitrary external
  handles. IPC, RDMA, external KV transfer, custom stream limits and queue
  mode 2 are outside the contract. If any rank fails, keep the devices out
  of service and do not resume the group.
- **Weights and KV.** Level 1 needs host RAM for CaMem to save current
  weights, including in-place updates. It drops KV contents. Level 2 can
  discard reloadable weights. Remapping their storage does not restore the
  values. The probe reloads the original disk shards while KV is paused.
  It cannot recover newer trainer updates from those files.
- **Model coverage.** Only DeepSeek-V4-Flash W4A8 was tested. Wake uses a
  model-specific QLI warmup. The Level 2 probe also needs a packed W4A8
  reload helper. Other models, speculative decoding (including MTP),
  multi-node execution and online trainer weight transfer are unverified.
- **Evidence.** The comparison covers single-host TP4 Level 1 only. Earlier
  DP2 × TP4/EP8 and TP4 Level 2 probes disabled the queue and cache. The
  packaged launcher still needs a fresh hardware run. We checked the
  patched file hashes and replayed the audit against the original logs.
  The 4 MiB maximum is a sampled increase over idle at three offsets.
  It gives no continuous bound on HBM usage or production latency.

## Results and scope

[Per-cycle measurements](measurements.csv) from one A3 host, two physical
cards, four dies, TP4, Level 1, ten cycles per method. Times are means of
local HTTP requests in seconds. HBM columns are mean / maximum extra MiB
per physical card, over 20 observations at each offset.

| Method | Sleep | Wake | Return | +3 s | +10 s | Samples ≤10 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 10.115 | 12.621 | 2320.20 / 5314 | 1245.10 / 1500 | 1245.20 / 1499 | 0/60 |
| Restart | 21.965 | 61.084 | 4.60 / 7 | 3.75 / 6 | 2.85 / 4 | 60/60 |
| Cooperative | 14.742 | 14.915 | 1.20 / 4 | 0.60 / 3 | 0.25 / 3 | 60/60 |

For each die use the positive part of HBM used minus its third pre-start
idle reading, then sum both dies. The first sample starts immediately
after the HTTP response. Native card 3 fell from 5314 to 1218 MiB in
cycle 4 by the next sample. Physical release and reporting lag have not
been isolated. The cooperative release gate is inside the timed request.
After an over-limit reading, the gate saves the sample and checks a
15-second retry budget. If time remains it waits 250 ms before polling
again. Each `npu-smi` call has its own 8-second timeout, so the budget
does not cap the HTTP request duration. No retries were needed here.

One container ran cooperative, native, then restart sequentially. Same
model, queue mode 1 and ACLNN cache limit 10000, verified from every
worker after warmup and each wake. The restart run created four new
workers per cycle. The other runs retained the same PIDs and start times.
All 66 serial greedy requests matched text, 24 token IDs and token
logprobs. The prompt was `The capital of France is`, seed 42, concurrency
one. This checks recovery on a short prompt. It does not measure saturated
throughput. Automatic warmup sizes varied with free HBM. Shutdown can
report Python resource tracker warnings, so check the final sample.

## Device recipe

Use a dedicated trusted Linux x86-64 A3 host with physical dies **4–7**
idle and assigned exclusively to this experiment. Verify ownership and
container bindings first. The container uses host networking, a loopback
development API on port 38612, a 640 GiB RAM limit and 320 GiB of shared
memory. Keep it off shared hosts. Use fresh names and directories. The
preload library is for dedicated worker processes only.

The image digest in [launch.sh](launch.sh) pins vLLM 62d4bc3c7e and
vLLM-Ascend 2bd343b559 with CANN 9.3.0.P253 and torch_npu 2.13.0.post1.
The host ran driver 26.2.rc1. The companion is a user-space experiment
in a personal fork of a driver mirror. It uses the installed HAL. Native
Feature 15 was unavailable on this system. Inside the container,
[run.sh](run.sh) requires `TASK_QUEUE_ENABLE=1`, an unset
`ACLNN_CACHE_LIMIT` (observed limit 10000) and no existing `LD_PRELOAD`.

Run from the checkout containing this benchmark. Set WEIGHTS to the
absolute host path containing all 38 DeepSeek-V4-Flash W4A8 shards.
Fetch the two external sources at the tested revisions. Inspect the
companion contract before building. The restart file is verified by hash.

```bash
set -eu
assets=$(mktemp -d)
git init -q "$assets/driver"
git -C "$assets/driver" fetch --depth=1 https://github.com/floatlibai/driver-mirror.git 8fe4c395cf624686b97803644a2b0a92be9a1356
git -C "$assets/driver" checkout --detach FETCH_HEAD
git init -q --bare "$assets/restart.git"
git -C "$assets/restart.git" remote add origin https://github.com/vllm-project/vllm-ascend.git
git -C "$assets/restart.git" fetch --depth=1 --filter=blob:none origin adfc86d46b0570b03d5736f51865b08483c4b3e9
git -C "$assets/restart.git" show FETCH_HEAD:vllm_ascend/device_allocator/checkpoint_executor.py > "$assets/restart.py"
hal="$assets/driver/src/ascend_hal/svm/checkpoint"
cat "$hal/README.md"
name=a3-sleep-trial
bash benchmarks/sleep_checkpoint/launch.sh "$name" "${WEIGHTS:?provide the model path}" "$hal" "$assets/restart.py"
for method in driver native rebuild; do
    docker exec "$name" bash /tmp/ckpt/run.sh "$method"
done
docker exec -w /tmp/ckpt "$name" python audit.py native rebuild driver
docker cp "$name:/tmp/ckpt/results" "$assets/results"
python3 benchmarks/sleep_checkpoint/summarize.py "$assets/results/cycles.csv"
docker stop "$name"
```

Each run records the actual process identities and runtime settings.
Keep raw logs private. On failure, inspect the run directory and stop the
dedicated container after saving logs. Its /tmp is volatile. Do not lend
devices or resume a failed group. Run with Python assertions enabled.

## What the experiment changes

- [prepare.sh](prepare.sh) builds the companion and submission-thread
  adapter, copies the pinned image package to scratch space and applies
  [worker.patch](worker.patch) there. Hash checks cover both modified files.
  Only the cooperative run adds the copy to its Python path. This packaging
  moves the original in-container edits into a private overlay.
- CaMem handles parameter backups and remaps. [resident.py](resident.py)
  checks ownership, coordinates ranks over Gloo, releases the HCCL lifecycle
  anchor and calls backup, release, restore and unlock. A successful device
  detach alone does not establish the card-wide HBM bound.
- [queue_context.cpp](queue_context.cpp) refreshes thread-local resource
  bindings on both the owner and submission threads at a drained boundary.
  Without this step both queue-enabled trials failed during graph recapture
  in HcclAllReduce, with and without ACLNN caching. The experiment also
  rebinds private events, streams and Triton kernels.

## Optional correctness probes

Before stopping the TP4 container, run `bash run.sh proof` followed by
`python audit_resident.py results/proof` from /tmp/ckpt inside the container.
This checks a staged Level 2 reload from disk followed by Level 1. It
temporarily flips a bit in one live parameter per rank for Level 1 and
checks storage hashes before restoring that bit. Level 2 uses a test-only
W4A8 packed-weight copy during an explicit reload RPC while KV is paused.
Never use these probes with client traffic.

For DP2 × TP4 with EP8, use a separate exclusive host allocation of dies
0–7 after releasing the TP4 container. Pass a fresh name and append
`dp` to the launch command (840 GiB RAM limit, 400 GiB shared memory).
Run `bash run.sh dp-proof` and `python audit_resident.py results/dp-proof`
inside /tmp/ckpt. This checks Level 1 full and staged wake. Earlier TP4
reload and DP checks used queue and cache disabled. Both need a new
hardware run with the packaged default-queue adapter. Neither is part
of the 30-cycle table.
