# BF16 Union Prefill: Lookahead2 plus SIMD metadata

Status: draft main port. Depends on the complete A3 BF16 Union backend in #28998.
Both PRs target main; this branch contains the prerequisite commit. Review the
incremental commit after #28998, then rebase after the prerequisite merges.

## Implementation

Adds the source implementations of fused logical Union metadata and the N128
pieces reader. The metadata kernel generates exact masks/counts and 64-bit
continuous segment descriptors on-device, leaving the reserved physical output
unwritten. The reader consumes the descriptors directly: it must never read
that reserved physical array. The vector pipeline prepares two steps ahead,
keeps FP32 alpha history in three slots, and accumulates contributions in the
original tile order. This is data prefetch/softmax scheduling, not speculative
token prediction and not a change in the attention equation.

The A3 BF16 implementation uses its own buffer sizes, queue-owned native launch
bridges and explicit synchronization. It does not assume the A5-only on-chip
transfer interfaces or reproduce the A5 MXFP8 88.43% pure-kernel measurement.

## Build and enable

Add `--lookahead2` to `csrc/qwen4_union_bf16/build.py` to generate all 14 resource
roles. Build outputs stay outside the source tree. Enable both
`enable_qsa_union_bf16=true` and `enable_qsa_union_bf16_lookahead2=true` with the
resulting `qsa_union_bf16_assets` directory. The default Prefill dispatch floor
is 768 rows and may be configured with `qsa_union_bf16_prefill_min_rows`.

The decision uses shape and capture state, never request order or tensor values.
Smaller shapes and capture retain the native baseline/G=1 path. A live process
cannot change native asset ownership, reader selection or the dispatch floor.
The optional manifest schema is checked as a complete pair of metadata/reader
families; partial sets and mismatched ABI sizes are rejected before loading.

## Historical observations

| Local scope | Before | After | Reduction |
|---|---:|---:|---:|
| First-layer metadata encoding SIMD | 3.752 ms | 2.986 ms | 20.4% |
| First-layer Lookahead2 chain | 14.112 ms | 12.172 ms | 13.75% |
| Joint SIMD + Lookahead path, matched local comparison | 12.154 ms | 11.400 ms | 6.2% |

These measurements cover different, overlapping local chains and cannot be
summed. They are historical evidence, not benchmarks of this port on current
main and not full-model TTFT reductions.

## Validation

Seven standalone CPU tests pass, covering baseline and optional manifest plans,
resource initialization/reuse, hashes, paths, ABI rejection and dispatch/capture
fallback. Syntax, formatting, lint and diff whitespace checks pass. The native
build and actual current-main Prefill path still need A3 validation: numerical
comparison including tails/masks/aliased pages, repeated cold/hot cache calls,
slot reuse/synchronization, full TTFT and TPOT plus model accuracy.
