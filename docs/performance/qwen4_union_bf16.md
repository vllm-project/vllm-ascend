# A3 BF16 Union GBSA

Status: draft port to current main; NPU compilation and qualification are pending.

This is a source-only adaptation of the Union Attention design: persistent KKVV
striped cache views, device-side Union masks/metadata, raw LI consumption without
an independent group-pack launch, BF16 Cube Attention, and a guarded G=1 Decode
reader. It is not the A5 MXFP8 peak kernel and does not claim 88.43% MBU on A3.
No quantization, reverse quantization or second persistent KV cache is added.

## Build and enable

Build on the target Ascend software stack before launching a service:

```bash
python csrc/qwen4_union_bf16/build.py \
  --cann "$ASCEND_HOME_PATH" \
  --catlass-include "$CATLASS_INCLUDE_DIR" \
  --output "$UNION_BUILD_ROOT" --soc ascend910_9391
```

Use the generated directory as `qsa_union_bf16_assets` and opt in with
`enable_qsa_union_bf16=true` in additional config. The default is false.
The backend verifies all generated binary hashes, namespaces and ABIs before
library registration. Handles are initialized after weight loading and before
capture; inference never compiles or shells out. A rebuild on another CANN stack
produces a new manifest rather than requiring a historical binary hash.

The current guarded scope is A3, BF16, one local KV head, D256, ratio-four LI
compression and token_topk=2048. PCP, DCP, HiSparse, quantized weights/indexer,
LoRA, speculative decoding, top-k selection reuse, microbatching and KV connectors are rejected when
this representation is explicitly requested. They keep main's unchanged paths
when the option is off. KV layout cannot safely fall back after writes: readers
and writers must agree from initial cache binding until shutdown.

The local-head restriction preserves page-internal adjacency under main's cache
component allocator. Singleton head strides are canonicalized without copying.
Page strides remain allocator-owned; gaps are not removed by contiguous copies.

## Historical evidence (not results for this main port)

- Representative Decode KKVV writer: 83.16 to 11.58 microseconds (86.1%).
- G=1 local Attention: 68.42 to 32.06 microseconds (53.1%).
- Independent pack was absent in four-rank sampled Prefill/Decode profiles.
- The historical first native 100x500 model result was TTFT P90 892.2 ms and
  TPOT P90 15.8 ms; later complete optimized models reached about 480-492 ms
  and 9.25-9.51 ms. Those versions also changed GDN, MoE, HC and graph execution;
  their full gain must not be attributed only to Union GBSA.

All above observations are workload-specific. Local operator timings cannot be
summed into full-model latency. Lookahead2 plus fused SIMD Prefill metadata is a
separate dependent PR in the series, so it can be reviewed independently.

## Validation

CPU resource tests cover manifest/build role agreement, initialization reuse,
ABI mismatch, path escape and binary changes before registration. Python syntax
and formatting checks run locally. Before ready-for-review, build on A3 and
validate real cache views, negative slots, request boundaries, tails, aliased
pages, non-contiguous page stride, graph padding, empty/masked groups, eager and
ACLGraph replay. Then measure matched TTFT/TPOT and model accuracy on current
main. Prior experimental-kernel tests do not qualify the adapted integration.
