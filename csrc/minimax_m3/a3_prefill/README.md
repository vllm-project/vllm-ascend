# MiniMax M3 Flash prefill kernels on A3

The regular vLLM Ascend build includes these six libraries on A3 with the
matching CANN 9.3.0.P253 operator headers. A wheel built in this environment
contains the kernels. Install the wheel as usual on a compatible A3 host.
No separate kernel package or manual library installation is needed.

## Build and verify

For a source installation, use the A3 build environment with Bisheng, PyTorch
and torch_npu. Run the standard plugin build from the repository root.

```bash
source /usr/local/Ascend/cann/set_env.sh
SOC_VERSION=ascend910_9391 python3 -m pip install -v --no-build-isolation -e .
```

The `vllm_ascend_C` target builds `minimax_m3_a3_prefill` when custom kernel
compilation is enabled (the default). CMake checks the operator headers under
`ASCEND_HOME_PATH` against the P253 digests. Other SoCs bypass this target.
Missing or mismatched inputs produce a `Skipping MiniMax M3 A3 prefill`
message. Leave `enable_a3_fused_prefill` off for these builds and for wheels
built without these libraries.

[MSA and GBSA](specialize.py) and [MegaMoE](megamoe/specialize.py) use private
copies in the build tree. The SDK stays unchanged. A generated digest mismatch
or compiler error fails the build. CMake installs the following libraries in
the `vllm_ascend` package alongside the main extension.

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
Use eager TP4 × PP4, DP1, EP4, FC3 and static placement with 33 routed slots per
rank and one shared expert. Use 16,384-token chunks, a maximum context of 131,072
tokens, and no context parallelism. The tested C8 configuration keeps layers
0, 1, 2, 57, 58 and 59 in BF16.

The W4 path keeps transposed weights and workspace addresses for the worker's
lifetime. Use at most 4,096 rows per rank. Restart the worker before changing the
weights, placement or libraries. Weight reload and sleep/resume are unsupported.
