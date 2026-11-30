# Offline Prefill / Decode Single-Side Benchmark

This directory contains an offline benchmark for measuring **prefill-only** and
**decode-only** performance of vLLM on Ascend NPUs without launching a server.
It mirrors the serving-oriented PD-disaggregation baseline (for example,
`vllm serve` with a Mooncake KV connector driven by `aisbench`), but runs the
engine in-process through `vllm.LLM`, so prefill and decode can be measured in
isolation on a single node.

## How it works

Everything is driven by a YAML config file. `vllm_infer.py` builds the
`vllm.LLM(...)` kwargs from the config, generates a batch of fixed-length
prompts, runs `llm.generate()` once and prints a report.

| Mode | How to select | What is measured |
| --- | --- | --- |
| `prefill_only` | `test_mode: prefill_only` (or `max_new_tokens: 1`) | Prefill runs normally; `max_new_tokens=1` makes the decode loop empty. Reports prefill latency / TTFT and prefill throughput. |
| `decode_only` | `test_mode: decode_only` (or `skip_prefill: true`) | Prefill is skipped: `DecodeBenchSharedConnector` dummy-fills the KV / KDA caches so every request enters decode directly with a fake history of `input_max_len` tokens. Generated text is garbage; only decode timing is meaningful. |
| `decode_shared_prefix` | `test_mode: decode_shared_prefix` | One real prefill populates the prefix cache, then the measured batch (identical prompts) decodes at full `input_max_len` context while sharing the prefix blocks. Requires `enable_prefix_caching`. |
| `full` | `test_mode: full` | Normal prefill + decode; both phases are reported. |

### Why `decode_bench_shared.py`

The upstream `DecodeBenchConnector` only hash-registers the full-attention
group's external blocks. For hybrid models (FA + Mamba/KDA, e.g. Kimi K3) the
align-mode mamba blocks carry no hash, the scheduler's prefix lookup collapses
to zero, and identical requests cannot share a prefix. Each request then holds
a full copy of the KV cache, the pool overflows and the batch is split into
waves.

`DecodeBenchSharedConnector` sets `supports_divergent_local_hybrid_hits = True`
(the same capability the online `MooncakeConnectorV2` relies on) so the
scheduler accepts the FA-group local hit and the connector fills the suffix plus
the recurrent state. It also re-fills requests that come back after preemption
instead of forcing a real full-length re-prefill.

## Prerequisites

- vllm and vllm-ascend installed in an NPU container (see
  [quick_start](../../docs/source/quick_start.md)).
- A model that vllm-ascend supports with the DCP / speculative options used in
  the configs (the shipped configs target Kimi K3 with TP=8 + DCP=8 on one
  8-die node).
- `PyYAML` (`pip install pyyaml`).

## Quick start

Run from the host. The script `docker exec`s into `$CONTAINER`; if it is
already inside a container (`/.dockerenv` exists) it runs locally.

```bash
cd benchmarks/offline_pd_benchmark

# 1. Point the configs at your model / draft weights
#    config/kimi_k3_decode_only_8p.yaml : model_path, draft_model_path, VLLM_CACHE_ROOT
#    config/kimi_k3_prefill_only_8p.yaml : model_path

# 2. Decode-only baseline (45 reqs x ISL 131072 x OSL 1024, single wave)
CONTAINER=<your-container> bash run_bench.sh decode

# 3. Prefill-only baseline
CONTAINER=<your-container> bash run_bench.sh prefill

# 4. Both, sequentially
CONTAINER=<your-container> bash run_bench.sh all
```

Extra arguments after the mode are forwarded to `vllm_infer.py`:

```bash
bash run_bench.sh decode --batch-size 16 --input-max-len 4096 --max-new-tokens 128
```

Override the NIC used by HCCL / Gloo if your node names it differently:

```bash
HCCL_SOCKET_IFNAME=enp161s0f0 GLOO_SOCKET_IFNAME=enp161s0f0 bash run_bench.sh decode
```

### Running the Python entry point directly

Inside the container, `vllm_infer.py` can be used on its own:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml
python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml \
    --batch-size 16 --input-max-len 4096 --max-new-tokens 128
python3 vllm_infer.py --config config/kimi_k3_decode_only_8p.yaml --dry-run   # validate config only
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `--config` | YAML config file (required). |
| `--model` / `--draft-model` | Override `model_path` / `draft_model_path`. |
| `--tp` | Override `tensor_parallel_size`. |
| `--batch-size` / `--input-max-len` / `--max-new-tokens` | Override `data_config`. |
| `--skip-prefill` / `--no-skip-prefill` | Force decode-only / normal mode. |
| `--dry-run` | Resolve the engine config through vllm without loading weights or claiming NPU memory. |
| `--profile` | Wrap the measured run in the torch profiler. |
| `--output-dir` | Where to write `result.json`. |

## Config reference

```yaml
model_name: "kimi_k3"
model_path: "/path/to/kimi_k3_amct_model"
draft_model_path: "/path/to/Kimi-K3-DSpark-Block5"   # "" disables speculative decoding
devices: "0,1,2,3,4,5,6,7"
test_mode: "decode_only"        # auto | prefill_only | decode_only | decode_shared_prefix | full
output_dir: "results"
warmup: false                   # run one unmeasured round first

env:                            # exported before importing vllm
  VLLM_USE_V2_MODEL_RUNNER: "1"
  ...

engine_config:                  # free-form kwargs passed to vllm.LLM(...)
  tensor_parallel_size: 8
  decode_context_parallel_size: 8
  enable_prefix_caching: true
  additional_config: { ... }
  compilation_config: { ... }

decode_bench:                   # DecodeBenchConnector fill options (decode_only)
  fill_mean: 0.015
  fill_std: 0.0

speculative_config:             # used only when draft_model_path is set
  method: "dspark"
  num_speculative_tokens: 3
  ...

data_config:
  dataset: "default"            # "default" or path to a .txt / .json ({"text": ...})
  input_max_len: 131072
  max_new_tokens: 1024
  batch_size: 45
  temperature: 0.0
  ignore_eos: true              # guarantee max_new_tokens decode steps
```

With `test_mode: auto` the mode is derived from the other keys:
`skip_prefill` -> `decode_only`, otherwise `max_new_tokens == 1` ->
`prefill_only`, otherwise `full`.

## Output

The report is printed to stdout and written to
`<output_dir>/<model_name>_<mode>_isl<ISL>_bs<BS>_osl<OSL>_<timestamp>/`:

- `result.json` – full per-request timings and the aggregate report.
- `config_used.json` – the resolved config for reproducibility.

Key metrics for `decode_only`:

```text
[decode]  per-token latency mean/min/max      : TPOT over the measured steps
[decode]  throughput (window)                 : tokens/s in the decode window
[decode]  per-token latency incl. 1st step    : TPOT including the first step that
                                               reads the dummy-filled history
```

A reference result on one 8 x Ascend950DT node (Kimi K3, 45 reqs x ISL 131072 x
OSL 1024, single wave, speculative decoding with synthetic acceptance 3.4):

```text
[decode]  per-token latency mean/min/max : 62.88 / 61.74 / 78.39 ms/token
[decode]  throughput (window)            : 571.1 tok/s
```

## Notes

- On a shared node, submit the benchmark through your site's scheduler (for
  example `qrun-next run --num-cards 8 -- ...`) rather than occupying the
  devices directly.
- The compile cache (`VLLM_CACHE_ROOT`) persists across runs; the first run pays
  the graph-capture cost.
- `gpu_memory_utilization: 0.91` was chosen because `0.94` overflows on the
  reference node (pool + weights + graphs exceed the budget, see the comments in
  the decode config).
