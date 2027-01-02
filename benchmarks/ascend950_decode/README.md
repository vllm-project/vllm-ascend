# Ascend 950DT decode operator experiment

This directory reproduces the source changes for an isolated, single-node decode
experiment. It does not change the installed plugin. The integration patches
target the r402 benchmark baseline with the packed QFA preparation and Ascend C
RecoverSSM prototypes, including ops/recover_a5/verify.py. They are not patches
against stock main. Keep the same base checkout and model configuration for both runs.

| Directory | Change |
| --- | --- |
| moe | Keep the original router. Use TP-local BF16 activations, direct MX quantization into the EP workspace, a 28-Cube DeepGEMM build and a BF16 shared-expert gate/up projection. |
| qfa | Build the dense MXFP8 verify kernel from the installed CANN sources. Specialize the QK/PV traversal and KV cache reads. Pad inactive rows before planning on fixed-width graphs. |
| gdn | Pass packed Q/K/V views to supported Verify calls. Restore contiguous tensors on fallback. |
| norm | Cache the shifted BF16 RMSNorm weight during eager warmup for immutable inference weights. |

## Scope

Use an isolated environment with eight 28-Cube Ascend 950DT devices, CANN 9.3,
torch_npu, the r402 benchmark packages, fmt headers and a matching C++ toolchain.
This prototype assumes DP4, TP2, EP8, local virtual prefill, 300 batched tokens,
35 sequences per DP, a six-token verify graph, the reserved dummy page at index
zero, 512-token attention pages, a 260-column page table and a 133120-token limit.
Use a fresh graph cache and restart between variants. Do not reuse the transformed
weights with a different communication backend or with live weight reload.
The generated copy is for this workload only. The build checks the local CANN
source hashes before specialization. CANN sources and compiled binaries are not bundled.

## Prepare a scratch copy

Use DeepGEMM-Ascend at fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7 with the
matching deep-jit and magic_enum submodules. Keep its license and submodule
notices with the build. The patch includes toolchain adaptations for fmt.
Run from this directory with absolute paths for the three inputs below.
The output directory must not exist. The base plugin path ends in vllm_ascend.

```bash
python qfa/check_padding.py
python prepare.py "$BASE_PLUGIN" "$DEEPGEMM_CHECKOUT" "$SCRATCH"
bash build.sh "$SCRATCH"
export PYTHONPATH="$SCRATCH/pkg:${PYTHONPATH:-}"
```

Use the same vLLM core, weights and serving flags for the two processes.
Start the baseline before exporting the scratch path. Run the variant after
stopping the baseline. Verify which plugin was imported before timing.
The output copy requires the baseline's compiled RecoverSSM extension.
If preparation fails, inspect the mismatched source and use a new directory.

## Validation scope

The original combined prototype used Qwen3.5-397B W4A8, MXFP8 KV, DFlash5,
synthetic acceptance length 4.6, one shared 131072-token prompt, 1024 output
tokens, 140 clients, unlimited request rate and two rounds of 560 requests.
There was no remote prefill server or network transfer. Track successful
lengths, preemptions, active requests and average TPOT alongside output rate.
Check mixed valid lengths and inactive rows against CANN before relying on
new builds. The CPU check covers offsets, placeholder lengths, input
immutability and reuse of the prepared metadata within a step. It cannot
establish NPU correctness or model quality. The experimental MegaGate
replacement is excluded because it trapped during batch turnover.
