# MiniMax M3 Flash prefill kernels on A3

The standard A3 build compiles all six libraries from the installed CANN
operator sources. Both editable installs and wheels include them in the
`vllm_ascend` package. There is no separate kernel package to install.

## Build and verify

For a source installation, use the A3 build environment with Bisheng, PyTorch
and torch_npu. Run the standard plugin build from the repository root.

```bash
source /usr/local/Ascend/cann/set_env.sh
SOC_VERSION=ascend910_9391 python3 -m pip install -v --no-build-isolation -e .
```

With custom kernel compilation enabled (the default), `vllm_ascend_C` builds
`minimax_m3_a3_prefill` on A3. CMake uses the active toolkit under
`ASCEND_HOME_PATH`. It does not require a particular CANN version or file
digest. If required MSA, GBSA or MegaMoE sources are absent, the build
prints `Skipping MiniMax M3 A3 prefill` and the missing path. Leave
`enable_a3_fused_prefill` off when using a wheel without these libraries.

[MSA and GBSA](specialize.py) and [MegaMoE](megamoe/specialize.py) locate
C++ statements in private copies of the headers. The SDK stays unchanged.
If a new SDK changes a required code pattern, specialization reports the
unmatched pattern and stops the build. After an SDK upgrade, rebuild the
plugin and run the device checks below before enabling the fast path.
CMake installs these libraries alongside the main extension.

| Library | Entry point | Role |
| --- | --- | --- |
| `libminimax_m3_msa_c8.so` | [launch_msa](msa/index_score.asc) | INT8 query and key with FP32 scales |
| `libminimax_m3_msa_bf16.so` | [launch_msa](msa/index_score.asc) | BF16 query and key with FP32 accumulation |
| `libminimax_m3_gbsa.so` | [m31_launch](gbsa/attention.asc) | Paged C8 sparse attention |
| `libminimax_m3_fc3.so` | [m31_fc3 and m31_info](megamoe/fc3.asc) | Layers 3–56 with W4 routed and W8 shared experts |
| `libminimax_m3_fc8.so` | [m31_fc3 and m31_info](megamoe/fc3.asc) | Layers 57–59 with W8 routed and shared experts |
| `libminimax_m3_submit.so` | [submit_m, submit_g, submit_f and submit_i](queue/submit.cpp) | Submit work to the current torch_npu stream |

Run the optional device checks with `cann_ops_transformer` on an available A3.
The verifier imports the installed worker queue. The CPU check needs only PyTorch.

```bash
python3 -B csrc/minimax_m3/a3_prefill/verify.py --cpu
python3 -Bu csrc/minimax_m3/a3_prefill/verify.py --device 0 --steps {0..12}
```

Each step packs two or three requests into 16,384 query rows. The test uses a
117,760-token shared prefix and 13,312-token suffixes. It compares visible scores,
ordered page IDs, counts and BF16 attention outputs with the installed operators
through the submission queue. It also exercises tied scores. Each query page has
128 rows and selects 16 pages from a table with 1,040 columns.

The single-device test checks only the exported MegaMoE symbols. Numerical
validation of the expert kernels requires the worker's four-rank EP group and
symmetric memory. Compare active BF16 rows, finite values and expert counts with
the regular path on all four ranks.

## Enable on a dedicated prefill worker

Leave the flag off for decode, mixed batches and deployments with KV transfer.
Add `"enable_a3_fused_prefill": true` to the existing `--additional-config` object.
Use eager TP4 × PP4, DP1, EP4, FC3, 16,384-token chunks, a maximum context
of 131,072 tokens and no context parallelism. The tested C8 configuration
keeps layers 0, 1, 2, 57, 58 and 59 in BF16.

Dynamic EPLB can use the MSA and GBSA kernels. Expert dispatch stays on
native FC3 so the load balancer can move weights between ranks. The custom
MegaMoE kernels require static EPLB with 33 routed slots per rank and one
shared expert.

The W4 path keeps transposed weights and workspace addresses for the worker's
lifetime. Use at most 4,096 rows per rank. Restart the worker before changing the
weights, placement or libraries. Weight reload and sleep/resume are unsupported.

## Pipeline scheduling and send buffers

For dedicated MiniMax M3 prefill with async scheduling, select these
classes from the installed plugin. They work independently of
`enable_a3_fused_prefill` and require no extra Python files.

```bash
--async-scheduling \
--scheduler-cls vllm_ascend.core.pipeline_prefill_scheduler.PipelinePrefillAsyncScheduler \
--worker-cls vllm_ascend.worker.minimax_m3_prefill.MiniMaxM3PrefillWorker
```

The scheduler rounds the longest active or next waiting prompt up to a
multiple of 4,096 tokens and caps the step at the configured budget.
On non-final pipeline ranks with sharded MiniMax M3 activations, the
worker copies outgoing tensors into private storage. It can then run the
next forward before waiting for the send to finish. Each sending rank
needs one extra set of activation buffers. Omit both class options for
decode or to use the default scheduling and send order.
