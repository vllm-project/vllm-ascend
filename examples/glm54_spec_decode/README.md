# GLM-5.4 DFlash2 and DSpark on Ascend (experimental)

This branch includes the GLM-5.4 target from [#28115](https://github.com/vllm-project/vllm-ascend/pull/28115)
at `3fd0b273`. With this checkout installed, run the offline examples directly
from the repository root, replacing `/pr` with the checkout path. Use colocated inference with PP=1 or PP=4. PCP and DCP default to 1. The decoder captures committed residuals
inside the loop pass context. The public target accepts DFlash2 and DSpark.

### Experimental layerwise PD (native checkout only)

Use the [section 5.2 deployment layouts](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/GLM5.4.html#52-pd)
with PP1 and DCP1. Keep the documented DP, EP and TP settings, packed target
KV, PCP8/16 on Prefill and PCP1 on Decode. Keep the existing MultiConnector
order and use layerwise MooncakeConnectorV2 with MemFabric. Prefill pairs it
with AscendStore, Decode puts HiSparse first. Do not enable PP4 here.

Replace the MTP configuration on **both** roles with the same draft checkpoint
and method. For DFlash2, a Prefill example is

```json
{"method":"dflash","model":"/models/GLM-5.4-DFlash2","num_speculative_tokens":7,"prefill_context_kv_only":true,"kv_cache_dtype":"auto","enforce_eager":true}
```

For Decode use `prefill_context_kv_only=false` and `enforce_eager=false` with
`FULL_DECODE_ONLY`. For DSpark use `method=dspark`, a compatible DSpark
checkpoint and its proposal count. Keep draft KV in BF16. Use separate Store
namespaces when changing draft checkpoints so a prefix hit cannot reuse
incompatible draft pages.

The native speculator projects the restored Prefill features into draft KV.
Mooncake transfers the resulting pages, not raw hidden states. The runner
defers finalization until the draft has written its context. The window
uses its own device pages while Decode reads the first pass's HiSparse Hot
selection again. Overlapped C8 refill is disabled for GLM Loop.

The image core at `65ada0c4` has the context-only and deferred-finalization
interfaces. Its bundled GLM-5.4 plugin restricts speculation to MTP. The
legacy image patch below remains for local eager runs. Multi-node PD needs
hardware validation, including cold and warm prefixes, cancellation, short
final chunks, TP1 to TP4 redistribution and graph replay. Compare greedy
tokens against a colocated run before measuring throughput or acceptance.

### Experimental ACL Graph decode (native checkout only)

With Model Runner V2, add `--acl-graph` to the offline example for either
`--method dflash` or `--method dspark`. This requests `FULL_DECODE_ONLY`.
Prefill and mixed batches run eagerly. Legacy A3/A5 image patches remain eager.
PP4 uses one verification batch per pass with DP=1 and EP disabled.
For C8, use `--w8a8c8` and keep the draft cache in its native dtype.

On hardware, compare against an eager run with the same topology and weights.
Check the profiler for both target and draft capture and repeat replays as
requests finish. A resolved graph configuration alone cannot prove either
graph ran. Unsupported draft backends may fall back to eager execution.
NPU capture, HCCL replay and numerical parity are pending validation.

### Experimental context parallelism

Use the public checkout with Model Runner V2. For example,
add `--tp 8 --pcp 2 --dcp 2` to a DFlash2 or DSpark run (16 devices at PP=1).
With PCP=1, DCP must divide TP. With PCP enabled, use DCP=1, PCP or TP × PCP.
For a fixed TP, adding DCP does not increase the device count.

The example sets `draft_decode_context_parallel_size=1` under a sharded
target. DFlash2 keeps replicated draft pages. DSpark can also shard its
draft at target DCP when the backend supports it and PCP is disabled or
DCP equals PCP. The replicated loop window uses a separate block table.
The final stage restores PCP token order before the draft consumes features.
Validate greedy parity and memory use on your devices before benchmarking.
The CPU tests use simulated SFA statistics and do not validate CANN or HCCL.

### Experimental four-stage pipeline

Add `--pp 4` to the offline example for either draft. Use four times the
requested TP width in devices, DP=1 and EP disabled. Both loop halves must
be equal, with independent indexers at the prelude and coda cuts. The runner
executes the draft on the last stage. Keep the target checkpoint accessible
there so it can load the embedding shard. The two middle ranks process one
whole verification batch and exchange features in execution order. This
path reuses the PP routing primitive from [#28164](https://github.com/vllm-project/vllm-ascend/pull/28164)
without requiring its split-batch scheduler. Validate greedy parity on NPUs
before measuring acceptance or throughput. The legacy image patch is PP1 only.

## Legacy A3 and A5 images only

Use the patch below only with the [Ascend deployment images](../../docs/source/tutorials/models/GLM5.4.md)
on vLLM `65ada0c4`. Keep the installed image plugin and core together.
The patch was checked against the A3 openEuler ARM64 and AMD64 index
`sha256:39691c60c544355a353f52a9f503516c97aa66e135d58b6927d9ff91a170c974`
and the ARM64 A5 manifest
`sha256:2fc4bb1fffc36057961dd758e791707f57318d35b23b2270ee9b4c63d0f6180f`.
NPU generation and performance are unverified.

### Apply in a disposable container

Mount this PR checkout at `/pr`. Use the editable image source directory and check that Python imports it.
Run the patch once, before starting the engine or any workers.

```bash
set -e
cd /vllm-workspace/vllm-ascend
python -c 'import pathlib, vllm_ascend; assert pathlib.Path(vllm_ascend.__file__).resolve().parent == pathlib.Path.cwd() / "vllm_ascend"'
git apply --check /pr/examples/glm54_spec_decode/target.patch
speculator=vllm_ascend/worker/v2/spec_decode/dflash2/speculator.py
echo "ddd0f4e189d85e80c3b8131c7fdc9213c5922ccbf93c5343b6a8e0bdbf9fa852  $speculator" | sha256sum -c -
test ! -e vllm_ascend/models/glm54_spec_decode.py
cp "/pr/$speculator" "$speculator"
cp /pr/vllm_ascend/models/glm54_spec_decode.py vllm_ascend/models/
git apply /pr/examples/glm54_spec_decode/target.patch
```

The model still uses its original target, indexers, loop windows, quantization and gates.
DFlash2 requests coda boundaries 82, 88, 94, 100 and 106. The first is the committed second
cycle output. The last is the residual before the final RMSNorm. The draft owns
its own logical block tables. Plain decoding and MTP retain the original forward path.

### Draft cache placement

The image patch groups compatible draft layers separately from target MLA,
indexers and loop windows. Different manager policies or window sizes keep
separate groups. The hybrid manager assigns disjoint live block IDs across
groups. Layers in one group must use distinct physical slots.

Dense BF16 drafts can reuse an unpacked BF16 MLA latent buffer. K and V
share each kernel page with the original latent block stride. The target
RoPE buffer stays separate. MLA DSpark can reuse both components only with
matching latent and RoPE dimensions. Packed C8 targets, incompatible layouts
and excess draft layers use private draft allocations.

For five layers with three BF16 KV heads of size 64 and 128 tokens per block,
private K/V storage adds 480 KiB per pool block per rank. Five compatible
slots eliminate that increment. Draft requests still consume block IDs.
This is layout accounting. Validate actual memory use and strided cache
reads and writes on the intended NPU before deployment.

The plugin uses the shared GLM Loop draft validator when installed. The
image's pinned vLLM lacks that module, so a local validator supports the
same boundary conventions. The image owns its decoder and captures residuals
locally. Each new loop cycle sees the previous gate's committed output.
Apply the patch only to the matching image source.

The checksum verifies the original A5 DFlash2 speculator before copying the
chunked projection implementation. For five separate 6,144-wide BF16 features,
each eager concatenation holds at most 2,048 rows (120 MiB per rank), compared
with 960 MiB for a single 16,384-row concatenation. These are tensor sizes.
Measure peak device memory and prefill latency separately.

## Run the DFlash2 comparison

Use the matched OPD-MXFP8 verifier and the complete Inferact GLM-5.4 DFlash2 draft.
The candidate selector requires an unquantized LM head. Start with local eager execution,
PP=PCP=DCP=1 and sufficient HBM. HiSparse and KV transfer are excluded.
The example uses text prompts and compares greedy outputs, without testing multimodal generation.

The target has 64 query heads. For the original BF16 DFlash2 weights (96 query
heads, 12 KV heads, head dimension 64), the upstream DFlash loader selects the K and V rows needed by each TP rank. The checkpoint stays unchanged.
The five attention layers each use three local KV heads on TP8 and TP16. Each
layer requires 768 bytes per cached token per rank for unpadded BF16 K and V.
The sliding window is 2,048 tokens. Cache allocation also depends on block size
and retention policy.

| Draft TP | Query heads per rank | Physical KV heads | Copies per original KV head |
| --- | --- | --- | --- |
| 8 | 12 | 24 | 2 |
| 16 | 6 | 48 | 4 |

Use the original draft with either TP degree. On the pinned image without upstream `DFlashKVLayout`, the compatibility loader
materializes repeated projections before partitioning. On newer builds the adapter
passes the original configuration and weights through unchanged. To prepare them once offline,
`prepare_dflash2.py` remains available for single-file checkpoints with
separate BF16 K/V projections. Already expanded heads bypass runtime expansion.

```bash
python /pr/examples/offline_glm54_spec_decode.py --target /weights/GLM-5.4 --draft /weights/dflash2 --tp 8
python /pr/examples/offline_glm54_spec_decode.py --target /weights/GLM-5.4 --draft /weights/dflash2 --tp 16
```

Each command first starts a baseline engine in a separate process and checks for
nonempty outputs. After it exits, the speculative run requests seven proposals per step
and checks for nonzero draft and accepted token counts and exact greedy token equality.
This is a smoke test. Verify the baseline independently against a reference model before
interpreting parity as evidence of model accuracy.

### Probabilistic DFlash2 smoke test

Add `--probabilistic` to either command for the OPD-MXFP8 verifier.
The original GLM-5.4 MXFP8 files on ModelScope matched all 282 published
Hugging Face weight hashes at revision `e123c583`. Recheck converted weights.
The runtime checks that every draft layer maps to its local KV layout and that
the verifier receives replicated FP32 proposal logits. Do not enable entropy
verification with block verification. For a kernel-only check on NPU, run
`pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_rejection_sample_v2.py -k glm54_dflash2`
from the PR checkout in a compatible environment.
The script checks seven proposals, the checkpoint's top-16 selector and block
verification. It uses chat prompts with temperature 1.0, top-p 0.95 and maximum
reasoning effort. Prefix caching is disabled. Acceptance length includes the
bonus token and equals `1 + sum(accepted tokens) / sum(drafts)`.
Zero accepted tokens give a length of one. Stochastic runs skip greedy parity.

This two-prompt smoke test uses Ascend attention and local eager execution.
The published GB300 benchmark uses a different runtime, parallel layout, cache
format and workload. Compare results only under matched conditions.

## Eco-Tech GLM-5.4 W8A8C8

Use a complete [ModelSlim export](https://modelscope.cn/models/Eco-Tech/GLM-5.4-w8a8c8)
with the global rotation declared in `quant_model_description.json`.
DFlash2 and Qwen3 DSpark pass `fc` to the shared `align_draft_weights` hook.
GLM MLA DSpark passes `context_proj`. As for GLM-5.3, the hook rotates the
projection blocks and applies the transpose of the same global rotation to
borrowed embedding and LM head shards. Draft-owned layers stay unchanged.
This leaves the exported RMSNorm scale in the borrowed head. Validate acceptance
with the intended draft before deployment.

On an NPU configuration supporting INT8 MLA and indexer caches, add
`--w8a8c8` to either offline comparison. This selects Ascend quantization,
128-token blocks and INT8 target caches. The BF16 draft uses a separate auto
cache. The adapter checks draft page dtypes. Start with PP=PCP=DCP=1 and
enough local memory. The example excludes PD transfer and HiSparse. Use the
same quantized target for the baseline and the speculative run.

```bash
python /pr/examples/offline_glm54_spec_decode.py --w8a8c8 --tp 16 \
    --target /models/Eco-Tech-GLM-5.4-w8a8c8 --draft /models/GLM-5.4-DFlash2
```

For the optional CPU weight check, set `GLM54_QUAROT_TARGET` and
`GLM54_DFLASH2_DRAFT` to the two model directories and run
`python -m pytest -q --noconftest tests/ut/models/test_glm54_quarot.py -s`.
This tests the shared rotation on all five Inferact FC blocks with synthetic
feature rows. It does not load the full target or measure token acceptance.

## Core compatibility

Keep the image's Ascend model registration and config hooks when testing an
updated core. Upstream CUDA and ROCm decoders cannot run the NPU target.
The image adapter checks the physical layer marker on expanded configs
(78 physical layers and 106 execution slots for GLM-5.4). It accepts a
physical config before expansion or an already expanded one with the marker.
The image patch is specific to the pinned plugin revision. Test a newer
core with a matching Ascend plugin before deployment.

Qwen3 DSpark and DFlash2 use the upstream rank-local loader if available.
On the pinned core the adapter expands BF16 K/V projections for compatible
TP8 and TP16 layouts, preserving Q, Markov and confidence weights. The
legacy adapter also splits packed QKV tensors before expansion. GLM MLA
DSpark retains its separate latent cache and projection loader.

## DSpark

Supply a separate checkpoint trained for the same GLM-5.4 verifier. The image
supports two draft backbones. `Qwen3DSparkModel` uses dense K/V heads.
`Glm5DSparkForCausalLM` uses the image's GLM MLA model and DSpark context
writer. It needs positive Q/KV LoRA ranks and head dimensions, and its query
head count must divide evenly across TP ranks. Its cache group is independent
of the target's MLA and loop windows. The image-specific validator handles
this architecture even when the shared Qwen3 validator is installed.

```bash
python /pr/examples/offline_glm54_spec_decode.py --method dspark \
    --target "$TARGET" --draft "$DSPARK_DRAFT" --tp "$TP" --tokens "$PROPOSALS"
```

Set `--method dspark --tokens N` on the comparison script, using the positive
proposal count from that draft. Choose a TP size compatible with both models.
The preparation tool above only handles DFlash2. DSpark uses the draft's own
layer list and can request features before, inside and after the repeated block.
Only use a draft trained on GLM Loop residuals. A checkpoint requesting a
different feature representation is rejected. Native draft cache groups keep
different sliding-window policies separate, even for identical tensor shapes.

The script checks the resolved engine method and draft architecture before
reading the shared speculation counters. It also rejects a speculative baseline.

DSpark coverage so far uses synthetic features and mocked cache writers.
The image supplies the existing DSpark loader and speculator. Loading a matching
GLM-5.4 draft, generating proposals, and verifying acceptance on NPU remain untested.
