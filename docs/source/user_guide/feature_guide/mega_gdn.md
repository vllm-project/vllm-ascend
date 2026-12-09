# Experimental FlashInfer Mega GDN on A3

Enable the fused prefill and speculative decode operators with
`--additional-config '{"enable_mega_gdn": true}'`, `--enforce-eager`, TP1 and
RecoverSSM (`--use-replayssm` in the validated vLLM build).
The default is disabled. Existing GDN configuration selects recurrence paths;
this switch selects full input-projection-through-output-projection fusion.

## Dependencies and scope

Install a compatible FlashInfer Ascend A3 wheel containing both
`mega_gdn_prefill` and `mega_gdn_decode`, including CPU INT32 prefill index
metadata support. The tested build uses FlashInfer PRs
[29](https://gitcode.com/Ascend/flashinfer-ascend-private/pull/29),
[31](https://gitcode.com/Ascend/flashinfer-ascend-private/pull/31) and
[35](https://gitcode.com/Ascend/flashinfer-ascend-private/pull/35).
These dependencies are not installed by vllm-ascend.
At worker startup both AOT packages are registered for Ascend910C before the
first custom call. The current loader intentionally requires the validated
wheel containing exactly two operator packages.

The validated model geometry is hidden size 2048, 16 key heads, 32 value heads,
flat QKVZ layout and TP1. Graph capture and internal prefill checkpoints are
unsupported. Other model geometries and TP configurations raise an error.
A2/A5, other quantizers, model weight reload and prefix-cache scenarios remain
unqualified; keep the switch disabled for those scenarios.

## Cache and metadata handling

The adapter gathers global request caches into batch-local buffers and writes
updates back to their original slots. Prefill uses two gathers and two scatters;
RecoverSSM decode uses three gathers and two scatters. Decode state commitment
remains with RecoverSSM. These operations move local NPU memory and are not
collective communication.

Pure ordered prefill reuses owned CPU INT32 offsets and local slot indices
across layers, avoiding per-layer NPU-to-CPU metadata copies. Pure ordered
speculative decode directly consumes and returns token rows, and shares a fresh
local slot mapping within each batch metadata object. Indexed, mixed, padded
and non-contiguous decode inputs retain the generic indexed path.

## Validation scope

A3 PD-disaggregated testing used physical NPUs 0/1 for four P instances
(one die per instance), and physical NPU 2 for a TP1/DP2 D service
(one die per DP rank). Workload: input 16384, output 1024, concurrency 130,
520 requests, eager, MTP3, FP32 RecoverSSM state and INT8 QFA KV cache.
All 520 requests completed. This is serving validation, not a model-quality
benchmark or a demonstrated end-to-end throughput improvement.

Matched 244-token D samples reduce per-layer GDN device kernel sum from
1.113686 ms without Mega to 0.940122 ms after adapter optimization (15.58%).
CPU stage wall time did not improve (1.398 to 1.465 ms); profiling coverage and
cross-run scheduling differ. Do not interpret kernel savings as service speedup.
Historical measurements were made on the validated deployment branch;
the isolated integration on current upstream main still needs full model
accuracy and end-to-end hardware qualification before merge.
