# GLM-5.4 DFlash2 and DSpark image integration (experimental)

This example needs the GLM-5.4 model shipped in the [Ascend deployment image](../../docs/source/tutorials/models/GLM5.4.md).
The public source tree currently lacks that target. Keep the image's vLLM and Ascend installation.
The small patch is temporary until the target and config files are available on main.
It was checked against the ARM64 A5 manifest
`sha256:2fc4bb1fffc36057961dd758e791707f57318d35b23b2270ee9b4c63d0f6180f`.
NPU generation and performance are unverified.

## Apply in a disposable container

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
test ! -e vllm_ascend/models/glm54_quarot.py
cp /pr/vllm_ascend/models/glm54_quarot.py vllm_ascend/models/
cp /pr/vllm_ascend/models/glm54_spec_decode.py vllm_ascend/models/
git apply /pr/examples/glm54_spec_decode/target.patch
```

The model still uses its original target, indexers, loop windows, quantization and gates.
DFlash2 requests coda boundaries 82, 88, 94, 100 and 106. The first is the committed second
cycle output. The last is the residual before the final RMSNorm. The draft owns separate
dense K/V pages or MLA latent and RoPE pages. Plain decoding and MTP retain the original forward path.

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
with both `optional/quarot.safetensors` (global_rotation) and `rot.safetensors`
(rot.weight). These files are not interchangeable. The [GLM-5.4 exporter](https://gitcode.com/kexin_zheng/MindStudio-ModelSlim_zkxdev/blob/5c9cfb035ce49d63436c664765cdee79507aeff4/msmodelslim/model/glm_5_4/model_adapter.py#L598)
saves `M = R.T @ diag(gamma) @ R` using the original final RMSNorm scales.
The [fusion and rotation map](https://gitcode.com/kexin_zheng/MindStudio-ModelSlim_zkxdev/blob/5c9cfb035ce49d63436c664765cdee79507aeff4/msmodelslim/model/glm_5_4/quarot.py)
folds these scales into the target output head.

For the exported scaled Hadamard matrix, `R @ R.T = s² I`. Apply the inverse
transpose `R / s²` to each context projection block on the right. A borrowed
embedding uses its transpose. A borrowed LM head additionally needs the inverse
RMSNorm scale. Estimate `s² gamma` from the row factors of `R @ M` against
`R`. BF16 rounding limits recovery accuracy. A draft with its own head keeps it.
This applies to DFlash2, dense Qwen3 DSpark and GLM MLA DSpark context projections.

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
This tests the two matrices and all five Inferact FC blocks with synthetic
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
