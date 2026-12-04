# Kimi K3.1 Pro EP64 (`DP64 + localTP8`) Ascend 950DT Reproduction Kit

Self-contained build, 8-node EP64 (`64× Ascend 950DT`) benchmark/profiling, and 4-node EP32 Dual-Mode real-weight GSM8K accuracy verification scripts for the Ascend 950DT decode integration.

All paths, cluster IPs, container names, and ports are parameterized via environment variables with zero hardcoded user-specific directories.

---

## 1. Prerequisites & Shared Configuration

Export the following environment variables on your head node (or pass them inline to each script):

```bash
export REPO_DIR="/path/to/vllm-ascend"                        # Integration checkout (shared across nodes via NFS)
export MODEL_DIR="/path/to/K3_1-Pro_W4A8_MXFP"                # Main model checkpoint
export DRAFT_MODEL_DIR="/path/to/Kimi-K3.1-Pro-DSpark-C8"     # DSpark C8 draft checkpoint
export TILELANG_ROOT="/path/to/tilelang-ascend"               # Optional: TileLang-Ascend checkout for Mode A KDA
export DATASET_PATH="/path/to/GSM8K.jsonl"                    # GSM8K JSONL dataset (for 04_run_gsm8k_dual_mode.sh)
export WORK_DIR="/path/to/shared/repro_runs"                  # Shared output directory (logs, benchmarks, profiles)
export CONTAINER_NAME="vllm-ascend-a5"                        # Running container name on every node
export NET_IFNAME="data0.3001"                                # High-speed data-plane NIC name for HCCL/GLOO
export NODE_IPS="192.0.2.1,192.0.2.2,192.0.2.3,192.0.2.4,192.0.2.5,192.0.2.6,192.0.2.7,192.0.2.8"  # Replace with your eight decode-node addresses
```

---

## 2. Step-by-Step Reproduction

### Step 1 — Build Custom Operators (`_cann_ops_custom` + `vllm_ascend_C.so`)
```bash
bash scripts/kimi_k31_ep64_repro/01_build_ops.sh
# Fast incremental C++ rebuild after kernel edits:
# bash scripts/kimi_k31_ep64_repro/01_build_ops.sh --incremental
```

### Step 2 — 8-Node EP64 Mode A: Draft-7 (`T=8`, `L=128K+1K`, In-HBM, `< 16 ms` TPOT)
```bash
# Full launch + warm E2E benchmark (bs=4, GBS=256) + Rank 0 Ascend profiler capture:
bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh

# Or run individual stages:
# bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh --launch
# bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh --bench
# bash scripts/kimi_k31_ep64_repro/02_run_ep64_draft7.sh --stop
```

### Step 3 — 8-Node EP64 Mode B: Draft-3 + HiSparse UB Offloading (`T=4`, `L=128K+1K`, `bs=10..19`)
```bash
# Full launch + targeted sweep (bs=10,14,16,18,19) + Rank 0 Ascend profiler capture:
bash scripts/kimi_k31_ep64_repro/03_run_ep64_draft3_hisparse.sh

# Or stop cluster cleanly:
# bash scripts/kimi_k31_ep64_repro/03_run_ep64_draft3_hisparse.sh --stop
```

### Step 4 — 4-Node EP32 Dual-Mode Real-Weight GSM8K Accuracy Gate
Runs real weights, real MoE routing (`enable_force_eplb=False`), real KV cache (NO `DecodeBenchConnector`), and greedy decoding (`temperature=0.0`) for **both** Mode A (Draft-7 without HiSparse) and Mode B (Draft-3 with standalone `HiSparseConnector`):
```bash
# Run Mode A on first 4 nodes and Mode B on next 4 nodes (or sequential on 4 nodes):
MODE=both GSM8K_LIMIT=64 bash scripts/kimi_k31_ep64_repro/04_run_gsm8k_dual_mode.sh
```

### Step 5 — 8-Node EP64 Draft-3 Low-TPOT Tier Sweep (`16.7 / 20.0 / 25.0 / 33.3 ms`, User TPS `60 / 50 / 40 / 30`)
Sweeps Draft-3 (`T=4`, `L=128K+1K`) bottom-up across `bs=1..12` in **Pure-HBM** mode (default, NO HiSparse) and auto-tags tier winners for `16.7 / 20.0 / 25.0 / 33.3 ms`:
```bash
# Recommended: Pure-HBM (NO HiSparse) bottom-up sweep bs=1..12 + auto-profile tier winners:
bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh --profile-winners

# Optional fallback ONLY for 33.3 ms bs=11..12 if Pure-HBM caps at bs=11:
RUN_MODE=hisparse_33ms bash scripts/kimi_k31_ep64_repro/05_run_ep64_draft3_low_tpot_tiers.sh --profile-winners
```

#### Hardware-Calibrated Draft-3 Low-TPOT Tier Expectations (`acc = 2.80`, `L = 128K + 1K`)

| Target Tier (`User TPS`) | Recommended Mode | Candidate `bs / DP` (`GBS`) | Est. KV / NPU | Est. Step Wall | Est. Steady TPOT | Est. User TPS | Est. System Throughput | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`<= 16.7 ms` (`60 tok/s`)** | **Pure-HBM (NO HiSparse)** | **`bs=1` (`64`)** / `bs=2` (`128`) | `3.4` / `6.7 GiB` | `~44.0` / `~48.6 ms` | **`~15.7 ms`** / `~17.4 ms` | **`~63.6`** / `~57.6` | `~4,070` / `~7,370 tok/s` | `bs=1` estimated to meet target; `bs=2` boundary stretch |
| **`<= 20.0 ms` (`50 tok/s`)** | **Pure-HBM (NO HiSparse)** | **`bs=3` (`192`)** / `bs=4` (`256`) | `10.1` / `13.4 GiB` | `~53.2` / `~57.5 ms` | **`~19.0 ms`** / `~20.5 ms` | **`~52.6`** / `~48.7` | `~10,100` / `~12,470 tok/s` | `bs=3` estimated to meet target; `bs=4` boundary stretch |
| **`<= 25.0 ms` (`40 tok/s`)** | **Pure-HBM (NO HiSparse)** | **`bs=6` (`384`)** / `bs=7` (`448`) | `20.1` / `23.5 GiB` | `~66.1` / `~70.3 ms` | **`~23.6 ms`** / `~25.1 ms` | **`~42.4`** / `~39.8` | `~16,270` / `~17,840 tok/s` | `bs=6` safe pass; `bs=7` optimal boundary candidate |
| **`<= 33.3 ms` (`30 tok/s`)** | **Pure-HBM Preferred** (`HiSparse` fallback for `bs=12`) | **`bs=11` (`704`)** / `bs=12` (`768`) | `36.9` / `40.2 GiB` | `~86.3` / `~90.5 ms` | **`~30.8 ms`** / `~32.3 ms` | **`~32.5`** / `~31.0` | `~22,840` / `~23,760 tok/s` | `bs=11` fits `41.5 GiB` HBM cleanly; HiSparse `bs=10` (`30.09 ms`, `21,266 tok/s`) already measured; **`>= 40 ms` (`bs=14..19`) MUST use HiSparse** |

**Pure-HBM vs. HiSparse Decision Rule**: At `128K + 1K`, Pure-HBM requires `~3.35 GiB/req` aligned (supporting up to `bs=11..12` within `41.5 GiB` KV HBM) versus `~1.71 GiB/req` under HiSparse. For `<= 33.3 ms` (`bs <= 11`), disabling HiSparse eliminates `~1.1–2.8 ms/step` synthetic (`~4–7 ms/step` real `85%`-hit production) offload/meta overhead while staying 100% inside HBM. Enable HiSparse only as a fallback for `bs=12` (if Pure-HBM caps at `bs=11`) and unconditionally for `>= 40 ms` (`bs=14..19`, where Pure-HBM KV would exceed `47–64 GiB`).

```bash
# Or run the two modes individually:
# MODE=draft7   NODE_IPS="ip1,ip2,ip3,ip4" bash scripts/kimi_k31_ep64_repro/04_run_gsm8k_dual_mode.sh
# MODE=hisparse NODE_IPS="ip5,ip6,ip7,ip8" bash scripts/kimi_k31_ep64_repro/04_run_gsm8k_dual_mode.sh
```

---

## 3. Core Environment Variables & Runtime Parameters

| Variable / Flag | Mode A (Draft-7) | Mode B (Draft-3 + HiSparse) | Purpose |
|---|---:|---:|---|
| `HCCL_OP_EXPANSION_MODE` | `CCU_SCHED` | `CCU_SCHED` | Dispatches `< 4 MiB` intra-node collectives on hardware CCU engine instead of AICPU |
| `HCCL_BUFFSIZE` | `512` | `768` | Intra-node HCCL ring buffer (768 MiB prevents OOM at `bs=20, T=80`) |
| `VLLM_ASCEND_OPROJ_PIPE_MODE` | `hybrid` | `hybrid` | 0-HBM 2-chunk `N`-split `O_proj`: `AIC GEMM(c0) -> CCU RS(c0) \|\| [AIC GEMM(c1) -> 64-AIV Direct-UB RS v2(c1)]` (auto-switches to `pipe2` above `M=512`; set `off` to disable) |
| `VLLM_ASCEND_ASYNC_KDA_COMMIT` | `1` (default) | `1` (default) | Overlaps async KDA `RecoverSSM` state commit (`48` AIVs, deferred past `QmlaFastMetaKernel`) with DSpark draft forward |
| `VLLM_ASCEND_KDA_COMMIT_MAX_BLOCKS` | `48` (default) | `48` (default) | Caps async KDA commit to 48/64 AIVs so concurrent DSpark AIV kernels never starve |
| `VLLM_ASCEND_HISPARSE_META_DEDUP` | `1` (default) | `1` (default) | Deduplicates `69×` KDA + `5×` DSpark 1-layer metadata builds in HiSparse mode (`-32 to -37 ms/step`) |
| `embedding_tensor_parallel_size` | `1` | `8` | Eliminates over-padded `1024`-row Embed `RS_Aicpu` on Draft-7 (`-0.23 ms`); keeps `8` on HiSparse to save `1.91 GiB` HBM |
| `--block-size` | `1536` | `128` | Mode A paged block size vs Mode B HiSparse 128-token shared-slab (`6.606 MiB/blk`) |
| `--kv-cache-memory-bytes` (`KV_GIB`) | `31.0 GiB` | `34.0 GiB` | GPU KV pool budget (`34.0 GiB` gives `> 20x` concurrency @ 128K with 656B LCM slab fix) |
| `host_pool_gib` | N/A | `72 GiB` | Host pinned KV pool per rank for HiSparse UB offloading |
| `device_buffer_size` | N/A | `8192` | Must be `>= max_decode_query_len * index_topk = 4 * 2048 = 8192` for Draft-3 |
| `--cudagraph-capture-sizes` | `8 16 24 32 40 48 56 64` | `4 32 40 48 56 64 72 80` | FULL ACLGraph decode buckets (`bs * (1 + num_spec)`) |
| `TASK_QUEUE_ENABLE` | `1` | `1` | Enables async Ascend host dispatch queue |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` | `expandable_segments:True` | Reduces NPU HBM fragmentation across ACLGraph capture & KV allocation |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | `1` | Required V2 model runner for Kimi K3.1 Pro + DSpark + HiSparse |
| `VLLM_SSM_CONV_STATE_LAYOUT` | `SD` | `SD` | Matches packed KDA `causal_conv1d` kernel layout |
| `VLLM_RANDOMIZE_DP_DUMMY_INPUTS` | `0` | `0` | Deterministic DP dummy padding across ranks |

---

## 4. Expected 8-Node EP64 (`64× Ascend 950DT`, `L=131,072+1,024`) Reference Metrics

| Scenario | BS/rank (GBS) | Avg Acc | Steady Step Wall | **Steady TPOT** | Client TPOT | Steady Throughput | tok/s/NPU | NPU Busy | Errors / Preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mode A: Draft-7 (`T=8`, In-HBM)** | **4 (256)** | `3.99` | `63.07 ms` | **`15.81 ms`** | `14.67 ms` | `16,188 tok/s` | `252.9` | `99.1%` | `0 / 0` |
| **Mode B: Draft-3 + HiSparse (`T=4`)** | **10 (640)** | `2.80` | `84.25 ms` | **`30.09 ms`** | `33.59 ms` | `21,266 tok/s` | `332.3` | `91.6%` | `0 / 0` |
| **Mode B: Draft-3 + HiSparse (`T=4`)** | **14 (896)** | `2.80` | `102.71 ms` | **`36.75 ms`** | `40.31 ms` | `24,382 tok/s` | `381.0` | `97.7%` | `0 / 0` |
| **Mode B: Draft-3 + HiSparse (`T=4`)** | **16 (1,024)** | `2.80` | `111.34 ms` | **`39.77 ms`** | `41.42 ms` | `25,745 tok/s` | `402.3` | `98.5%` | `0 / 0` |
| **Mode B: Draft-3 + HiSparse (`T=4`)** | **18 (1,152)** | `2.80` | `122.98 ms` | **`44.00 ms`** | `47.95 ms` | `26,182 tok/s` | `409.1` | `98.8%` | `0 / 0` |
| **Mode B: Draft-3 + HiSparse (`T=4`)** | **19 (1,216)** | `2.79` | `132.03 ms` | **`47.39 ms`** | `48.40 ms` | `25,659 tok/s` | `400.9` | `98.8%` | `0 / 0` |

### Verified Dual-Mode Real-Weight GSM8K Results (`4 Nodes / 32 NPUs, TP=8 × DP=4, EP=32`)

Reference runs used real W4A8 MXFP weights and real MoE routing. These runs predate the upstream main migration and have not been repeated on the current revision.

| Mode | Parallelism & KV Path | Questions | Exact Match | Errors | Garbled | Spec-Decode & KV Verification (`/metrics`) |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **Mode A: Draft-7 (Pure HBM)** | `TP8 × DP4`, `T=8`, Pure HBM | `64` | **`64 / 64 (100.0%)`** | `0` | **`0`** | `4,609` drafts / `32,263` draft tokens (`7.0/step`), full `T=8` verification & KDA rollback exercised every step |
| **Mode B: Draft-3 + HiSparse** | `TP8 × DP4`, `T=4`, Standalone `HiSparseConnector` (`24 GiB` host / `20 GiB` GPU, `top_k=2048`, `device_buffer_size=8192`) | `32` | **`32 / 32 (100.0%)`** | `0` | **`0`** | `2,644` drafts / `7,932` draft tokens (`3.0/step`), live host KV offload + full `T=4` verification & KDA rollback exercised every step |

*(Note: On base checkpoints without a trained speculative draft head, `accepted_tokens=0` exercises worst-case full-window rejection and KDA state rollback on every single decode step, providing a strict end-to-end correctness check of the target model, custom kernels, and HiSparse KV path.)*
