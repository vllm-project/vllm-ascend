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
The compatibility patch applies only to this decoder.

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

The target has 64 query heads. The draft has 96 query heads and 12 KV heads.
TP1, TP2 and TP4 can partition both directly. For TP8 or TP16, prepare a **new** draft
directory from the single-file BF16 checkpoint with separate K and V projections.
Replication preserves each query head's KV assignment while increasing draft projection
storage and cache use. TP8 expands 12 KV heads to 24 and TP16 expands them to 48.
Use a fresh output directory. Leave the original checkpoint intact.

```bash
python /pr/examples/glm54_spec_decode/prepare_dflash2.py /weights/dflash2 /work/dflash2-tp16 --tp 16
python /pr/examples/offline_glm54_spec_decode.py \
    --target /weights/GLM-5.4-OPD-MXFP8 --draft /work/dflash2-tp16 --tp 16
```

The second command first starts a baseline engine in a separate process and checks for
nonempty outputs. After it exits, the speculative run requests seven proposals per step
and checks for nonzero draft and accepted token counts and exact greedy token equality.
This is a smoke test. Verify the baseline independently against a reference model before
interpreting parity as evidence of model accuracy.

### Probabilistic DFlash2 smoke test

Add `--probabilistic` to the offline command for the OPD-MXFP8 verifier.
The script checks seven proposals, the checkpoint's top-16 selector and block
verification. It uses chat prompts with temperature 1.0, top-p 0.95 and maximum
reasoning effort. Prefix caching is disabled. Acceptance length includes the
bonus token and equals `1 + sum(accepted tokens) / sum(drafts)`.
Zero accepted tokens give a length of one. Stochastic runs skip greedy parity.

This two-prompt smoke test uses Ascend attention and local eager execution.
The published GB300 benchmark uses a different runtime, parallel layout, cache
format and workload. Compare results only under matched conditions.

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
