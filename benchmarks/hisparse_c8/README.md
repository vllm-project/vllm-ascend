# Replaying Qwen3.8 C8 Decode accesses on A5

Use this benchmark to measure Host traffic and estimate how much a persistent
cache could save. It runs two local TP2 Decode services on one four-NPU host.
Each service computes its own prompts. The measured window contains only
full-batch Decode. It does not require a Prefill service, a proxy or a KV
transfer connection.

## Prepare the environment

Check out the PR head directly. It contains the C8 prerequisites from
[PR #25586](https://github.com/vllm-project/vllm-ascend/pull/25586).
Use the Core revision in `.github/vllm-main-verified.commit` and build the
plugin and its CANN operators from this checkout. No Core source patch is
needed.

Use a Linux A5 environment prepared for Qwen3.8-Flash-Next with the matching
CANN, torch-npu, Triton-Ascend, MXFP8 GBSA and mapped Host memory support.
Use a calibrated MXFP8 KV checkpoint with one local QSA KV head per rank at
TP2 and a BF16 draft at layer 48. See the
[model guide](../../docs/source/tutorials/models/Qwen3.8-Flash-Next.md) for the
model and operator prerequisites. In an existing compatible environment,
from the repository root, with a separate clean vLLM checkout:

```bash
CORE=/path/to/vllm
git -C "$CORE" fetch origin "$(cat .github/vllm-main-verified.commit)"
git -C "$CORE" switch --detach "$(cat .github/vllm-main-verified.commit)"
VLLM_TARGET_DEVICE=empty python -m pip install -e "$CORE" --no-build-isolation
python -m pip install -e . --no-build-isolation
python -c 'import vllm, vllm_ascend; print(vllm.__file__, vllm_ascend.__file__)'
```

Source the toolkit, ATB and custom operator environments for this build.
Check that the plugin can load its native extension. Avoid stale plugin
copies on `PYTHONPATH`. If using a container, expose the chosen four NPUs,
their communication interface and adequate shared memory. Permit locked
memory for the Host pool. Budget 128 GiB of registered Host memory per
replica, plus about 1.2 GiB of pinned trace space per TP rank, model CPU
offload and the usual serving overhead. Allow at least 12 GiB of local disk
for three captures and logs.

## Capture and replay

Choose four idle devices on the same machine. Set the node's local
communication IP and matching interface. Only the two HTTP servers are
bound to loopback. The launcher reserves neither devices nor ports outside
its own child processes. Do not send other requests to these services.

```bash
MODEL=/path/to/Qwen3.8-Flash-Next-C8
NIC=eth0
IP=$(ip -o -4 addr show dev "$NIC" | awk 'NR==1 {split($4,a,"/"); print a[1]}')
OUT="$PWD/c8-traces"
BENCH=benchmarks/hisparse_c8
set -e
for n in 112 104 96; do
  python "$BENCH/capture.py" --model "$MODEL" --address "$IP" --interface "$NIC" \
    --devices 4 5 6 7 --concurrency "$n" --output "$OUT/$n"
  python "$BENCH/replay.py" "$OUT/$n" --output "$OUT/$n/main"
done
```

Each capture requires a new directory. Add `--dry-run` to print both
launch commands without starting services. Use `--port` to change the
first HTTP port (default 29122 and 29123), and `--rpc-port` to change the
DP RPC port (default 13389). Use `--trust-remote-code` only for a checkpoint
whose custom code you trust.

The default is one deterministic sequence of 131,072 token IDs repeated
across the batch, sent to the completions endpoint. For a chat workload,
add `--prompt-file /path/to/prompt.json` pointing to a JSON string that
produces exactly 131,072 input tokens **after** chat templating. The reference
run used a repeated chat prompt. The launcher records its fingerprint.
Different prompts, checkpoints and runtime versions change the selections,
acceptance rate, decode latency and traffic. The default reproduces the
procedure and shapes, not the exact reference numbers.

The launcher uses MXFP8 KV, two speculative tokens, full Decode graphs,
128 maximum sequences per service, 8,192 scheduled tokens, a 134,144-token
limit, 6,272 HiSparse rows and no prefix caching. Each request can generate
up to 3,072 tokens. After both services have completed local prefill it
keeps all streams open for nine seconds, trims the edges and drains the
requests before reading device counters. A short run, preemption, changed
request set, inconsistent layer counts or missing full graph fails the run.
See `server0/server.log` and `server1/server.log` for startup and capacity
issues. The capture needs enough memory to admit the complete batch.

| Concurrency | Per D | Cold pages per request | Persistent groups per layer and request | Slots per card |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 48 | 204 | 640 | 368640 |
| 104 | 52 | 324 | 1280 | 798720 |
| 112 | 56 | 426 | 1824 | 1225728 |

## Inspect the results

- `capture.json` reports measured mean streaming TPOT, output tokens/s,
  MTP acceptance, per-rank counts and Host traffic. Trace copies add overhead.
- `d0t0`, `d0t1`, `d1t0` and `d1t1` contain the per-card metadata, request
  IDs, positions, TopK and independent group counts. Keep these files private.
  The binary arrays use little-endian int32. TopK has shape
  `[steps, 12, 3 * local_batch, 515]`. The last three columns are residual
  token positions. The first 512 are four-token group IDs.
- `main/summary.csv` and `main/layers.csv` compare measured transfers against
  **offline** LRU, RPLRU and global Hot Pool estimates. Read `steady` for the
  window after the first 32 steps, `full` for an empty cache at the first
  measured step and `warmup` for just those initial steps. Each miss transfers
  2,080 bytes. `hit_rate` is a fraction of unique cold groups, after combining
  three validation rows per request and layer. `mb_per_rank_step` divides total
  bytes by the sum of valid card steps and by one million.

The cold interval starts at logical page 256. The live implementation
reuses temporary native pages across layers. Replay assumes that the
same space can be repacked to persist selected groups across steps.
Each device block holds six temporary pages. Reserve nine blocks per
request for the current layer and five for metadata and workspace.
Each remaining block supplies 32 groups per layer. This budget assumes
2,312 allocated bytes per slot including scale and padding. Validate
actual peak memory and remapping cost before deploying a persistent cache.

LRU and RPLRU reserve a separate queue per request and layer. RPLRU
defaults to four probation steps. The global pool shares the same total
slots within a card, with distinct keys per request and layer. One layer
is planned at a time with no pending reads from the previous layer.
If a local row or global plan cannot fit, replay counts its whole demand
as misses, preserves state and reports affected request rows as overflow.
A smaller equal-card budget can be tested without re-running inference:

```bash
for pair in 96:637 104:588 112:546; do
  n=${pair%:*}
  python "$BENCH/replay.py" "$OUT/$n" --capacity "${pair#*:}" --output "$OUT/$n/fixed"
done
```

These capacities each give 366,912 persistent slots per card. Inspect
overflow counts when comparing them. The offline policies do not change
the running model. Fewer transferred bytes alone cannot predict TPOT.

The local policies follow the CPU reference in
[PR #26443](https://github.com/vllm-project/vllm-ascend/pull/26443).
Per-layer accounting and global planning follow
[PR #25353](https://github.com/vllm-project/vllm-ascend/pull/25353).
Neither PR needs to be installed.
