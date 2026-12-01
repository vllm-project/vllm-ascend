# GLM-5.3-Flash CT W4A8 on A2: main migration

This change serves the existing **MLP-only INT compressed-tensors checkpoint**:
routed experts use per-channel symmetric W4 with per-token dynamic A8; dense
and shared MLPs use per-channel symmetric W8 with per-token dynamic A8.
Attention, indexer projections, router, mHC, vision and MTP `eh_proj` remain
floating point. Dynamic C8 is selected at serving time, independently of the
checkpoint's weight quantization.

The code and CPU regressions are prepared locally. **NPU startup, ACL graph
replay and MMMU-Pro accuracy have not been run on this branch.** The commands
below are the hardware acceptance steps, not recorded passing results.

## Pinned sources

| Component | Revision |
| --- | --- |
| This repository base | `524f36dcc81901da84c5b395006a1e02c9dfd064` (`origin/main`, rebased 2026-12-02) |
| Migration source | `A2-vllm-ascend-0.32.0`, `releases/v0.32.0rc`, `069566eb7` |
| Paired upstream vLLM main | `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`, from `.github/vllm-main-verified.commit` |
| Supported release lane recorded at this base | `v0.34.0`, from `.github/vllm-release-tag.commit` |
| FLA A2 dependency recorded in the Dockerfile | `flash-linear-attention-npu-a2==26.11.0.dev20261126` |

Use the dependencies/build instructions of this pinned main revision, including
the matching CANN, torch_npu, Triton and `cann_ops_transformer` operators. An
editable install of this repository does not upgrade those runtime components.
For main validation, pair it with the recorded upstream main SHA; do not assume
an older `v0.32.0rc1` container's installed vLLM APIs match main.

## Migration decisions

| Area | Action and reason |
| --- | --- |
| CT scheme detection | Parse `pack-quantized` A8 metadata, select `W4A8_DYNAMIC` and mark compact expert storage. Group names are arbitrary; matching uses `targets`, `ignore` and fused mappings. |
| CT storage boundary | Recognize `weight_packed/weight_shape/weight_scale`; convert K-axis offset-binary nibbles to output-axis signed INT4 bytes. Preserve codes and scales exactly. Metadata may arrive in a later shard. |
| Native TP/EP loader | Reuse current upstream `RoutedExperts` slicing and scale loader. Do not transplant the old MoE adapter or its removed arguments. |
| GLM-owned loader | Connect the stream adapter at main model and MTP loading entries because these bypass `RoutedExperts.load_weights`. Preserve current PP, FP8 pending buffers, MTP embedding/head checks and rotation handling. |
| Dense/shared fusion | Add the model's `gate_up_proj` mapping, preserving inherited vision mappings. Native W8A8 methods create and load weight/scale parameters. |
| Loading memory | For packed CT, keep resident expert weights compact and compute correction bias one expert at a time. Retain the native bias expression, scale bit encoding, forced NZ conversion and GMM calls. Legacy expanded CT retains its original post-loading implementation. |
| CT SiLU dispatch | Disable fused SiLU only for packed CT: its correction assist is incompatible with the per-token fused SwiGLU contract. Reuse native GMM1, activation/clamp, dynamic A8 and GMM2. Legacy expanded CT and other quantization formats retain their activation capabilities. |
| FLA interface | Supply `max_query_len=1` for decode and `num_spec+1` for verification when supported. Resolve the optional keyword once; no device tensor reads are added to decode. |
| Main SFA INT8 cache | Already present; reuse it without changing quantization or attention kernels. |
| KPool indexer INT8 cache | Already native in this base (`536f084cc`, #22191): reuse managed INT8 keys/queries, FP16 descales and CANN `quant_mode=2`, including native TP/PCP handling. No custom hardware capability or duplicated indexer implementation. |
| MoE routing entry | Already calls `torch_npu.npu_moe_gating_top_k(..., bias=...)` in the new router; no `device_op.py` change. |
| Existing GLM support | Keep native floating attention/KDA, mHC, vision, MTP rotation and cache planning. Do not reintroduce the historical broad-range CT projection or KV-b recovery adaptations. |
| A5 and diagnostic patches | Do not migrate A5 K-CG, generic Triton Mamba patches, old worker/profile patches or startup tracing. |

The native KPool implementation manages the fused cache writer. Keys and their
FP16 scales share managed physical pages, including
padding and invalid-slot handling. The incomplete pool and KDA/SSM states retain
their native floating types; C8 does not mean every model state becomes INT8.
The INT8 operator must be present in the deployed CANN operator stack.

The existing W4A8 scheme handles both formats. The compressed-tensors config
marks packed W4A8 MoE instances after construction; activation dispatch reads
that mark when queried. No model-name check, additional scheme subclass or
global activation override is required. Existing expanded CT checkpoints keep
their original loading allocation, post-loading and fused-activation selection;
their legacy memory requirements and operator compatibility remain unchanged.

Old broad-scope checkpoints containing integer attention/router/mHC/vision
weights or their quantization parameters are rejected explicitly. This avoids
silently interpreting integer codes as floating weights or dropping scales.
The floating KPool gate accepts both a bare parameter key and a `.weight` alias.

## Install and run hardware acceptance

Run inside an A2 container with the paired software stack. Set paths to the
actual source and existing checkpoint; no re-quantization is part of migration.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL=/path/to/GLM-5.3-Flash-MLP-W4A8-CT
cd /path/to/vllm-ascend
python -m pip install -e . --no-build-isolation --no-deps

# Real GMM1 -> native clamp/SiLU -> dynamic A8 -> GMM2 vs CPU integer reference.
# Also compares the original CT bias/repack expression with bounded processing.
python -m pytest -q \
  tests/e2e/pull_request/one_card/test_w4a8_a2_numeric.py \
  tests/e2e/pull_request/one_card/test_ct_w4a8_loading.py \
  tests/e2e/pull_request/one_card/test_glm5next_ct_linears.py

# Managed KPool INT8 key/scale page writes and operator reads, eager + graph.
python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5next_int8_kpool_cache.py
```

These are one-card tests: if a test runner selects a different visible NPU,
restrict `ASCEND_RT_VISIBLE_DEVICES` to one card for the test invocation. A skip
or a missing CANN operator is not an acceptance pass. Both numerical suites must
pass before treating a successfully started service as correct.

Basic eager startup, TP4 with EP enabled:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MODEL=/path/to/GLM-5.3-Flash-MLP-W4A8-CT

vllm serve "$MODEL" \
  --served-model-name glm53-ct \
  --host 0.0.0.0 --port 9900 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --quantization compressed-tensors \
  --dtype bfloat16 \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 16384 \
  --max-num-seqs 4 \
  --enforce-eager
```

The two C8 flags are independent: `--kv-cache-dtype int8` enables main SFA C8;
`--attention-config.indexer_kv_dtype int8` enables KPool indexer C8. If the old
MMMU-Pro baseline used indexer `auto`/BF16, keep that same value for accuracy
comparison rather than silently changing cache precision. TP8 uses eight
visible cards and `--tensor-parallel-size 8`; loading shortcuts support both
TP4 and TP8.

For graph validation, replace `--enforce-eager` with:

```bash
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

Validate text, image requests and repeated decode/graph replay first. To test
MTP, add the official speculative configuration to a separate run using a
checkpoint that contains its MTP layer weights and, when required, `rot.weight`:

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Do not enable MTP solely for this migration's accuracy comparison if the old
baseline disabled it. Missing MTP weights still fail the native checks.

## Automatic CPU loading acceleration

`quantization/compressed_tensors_packed.py` owns common CT loading, INT4 layout
conversion and bounded-memory expert post-processing. Model-specific mappings,
checkpoint validation and indexed lookup live in `models/glm5next/ct_loader.py`;
the common quantization module does not import GLM model code. The
compressed-tensors unpacker is imported only when expanded output is requested.

Compact CT INT4 weights are directly repacked on CPU without materializing the
expanded INT8 matrix. GLM indexes compatible expert mappings instead of scanning
every expert. Both optimizations apply automatically; no environment variable is
required. Expanded-code output retains ordinary unpacking, and unsupported
mapping layouts or non-expert names retain the original full scan. Native TP/EP
slicing, scale values, correction bias and execution kernels remain the same.
These optimizations do not accelerate checkpoint reads or graph capture.

## Local regression evidence and manual accuracy comparison

CPU validation after the 2026-12-02 rebase:

- 130 pytest cases passed: CT pack/unpack/direct repack, metadata ordering,
  bounds on temporary allocations, unchanged bias/scale bits and forced NZ
  dispatch, FLA old/new signatures, KPool BF16/FP8/INT8 with and without TP row
  slicing and cache-only updates. NPU/distributed launches are isolated in
  these CPU tests. The upstream SiTU hardware gate remains in force; only
  packed INT CT disables fused SiLU.
- The actual paired vLLM `RoutedExperts` source passed 34 TP/EP subcases
  (expanded + compact storage, TP1/2/4/8 where supported by the fixture).
  Four additional subcases execute this branch's real GLM main/MTP loader
  methods against native expert loaders, with shared weight/scale fusion and
  indexed lookup and full-scan fallback. Distributed placement and initialization
  and the refit-aware copy dispatcher are isolated; these do not substitute
  for NPU kernels.
- Twenty configuration type tests passed by executing the real source methods
  with runtime imports and scheme registration isolated on CPU. They cover
  standalone/mixed packed metadata, compact MoE selection, rejection of packed
  W4A8 dense linears/static activations, and native MXFP detection. Full runtime
  configuration UTs still require the paired development stack.
- Ruff check/format, Python AST parsing and `git diff --check` passed for the
  changed sources. Full `format.sh ci` could not run locally because pre-commit
  is not installed.

Portable CPU subset:

```bash
python -m pytest --noconftest -q \
  tests/ut/quantization/test_compressed_tensors_packed.py \
  tests/ut/quantization/test_compressed_tensors_fast_load.py \
  tests/ut/quantization/test_w4a8_loading_memory.py \
  tests/ut/models/test_glm5next_conv_length_cpu.py \
  tests/ut/models/test_glm5next_int8_dispatch_cpu.py

python tests/ut/quantization/test_ct_native_loader_source.py \
  --vllm-root /path/to/paired-vllm-checkout
```

Run the standard configuration/model UTs in the complete development stack:

```bash
python -m pytest -q \
  tests/ut/quantization/configs/test_compressed_tensors_config.py \
  tests/ut/models/test_glm5next_conv_dispatch.py \
  tests/ut/models/test_glm5next_int8_kpool.py \
  tests/ut/models/test_glm5next_kpool_model_backend.py \
  tests/ut/models/test_glm5next_kv_cache.py \
  tests/ut/device/test_hardware_profile.py
```

For MMMU-Pro, retain the existing ais_bench 3.1.20260630 model/dataset configs,
same checkpoint, tokenizer/chat template, image processing, sampling, output
limits, C8 flags, TP/EP and MTP setting. Change only the API endpoint/model name
if required. The 16384 context/4-sequence startup example above is for smoke
validation; use the original evaluation's context/output limits for the scored
comparison. Compare multiple rounds and per-question details against the old
repository with the same weights. Successful health checks, CPU bit equality
and a single text response do not establish MMMU-Pro accuracy parity.

The five local feature commits were rebased onto this upstream main. Their
original head is retained as `backup/glm53-origin-rebase-20261202-fafd8fd0e`;
no rewritten branch was pushed. The merge preserves upstream redundant-expert
loading, MTP cache-scale mapping and native MXFP detection. Before opening a PR,
assign its number and add the required release fragment using
`release_notes/TEMPLATE.yaml`. Suggested entries: support GLM CT packed W4A8
on A2/A3; retain bounded FLA decode lengths; enable automatic CT CPU loading
acceleration. KPool INT8 is already an upstream feature at this base.
