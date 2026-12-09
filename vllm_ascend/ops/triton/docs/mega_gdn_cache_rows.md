# Mega GDN cache row adapter

## Functionality and callers

`attention/mega_gdn.py` uses `_gather` and `_scatter` around the FlashInfer
prefill/decode operators. This adapter is model-specific to the opt-in A3
Qwen3.6-35B TP1 path. Other paths do not import the adapter.

## Algorithm and interface

The Triton `_rows` kernel copies one request row across tiled blocks of 1024
elements. `ids` maps each batch row to a global cache row. Gather reads global
rows into batch-local rows; scatter writes local rows back in place. Inner row
dimensions must be contiguous; the outer row stride may include padding.
Gather can convert dtype through the destination (prefill SSM uses FP32).

`shift=0` is used for prefill. Decode uses `shift=1` to reserve local slot zero;
the native operator must not dereference that reserved uninitialized row for
masked requests. Gather masks negative global IDs to zero. Scatter writes only
positive global IDs, preserving sentinel slot zero. IDs must otherwise be
within the allocated global cache. Callers own the indices and enforce bounds.

## Side effects and origin

This is a new integration adapter, not a change to an upstream FLA kernel.
Gather allocates output. Scatter mutates the supplied global cache and leaves
row padding unchanged. Decode scatters history and replay only; accepted SSM
state commitment belongs to the existing RecoverSSM lifecycle.

## Specialization and compilation

Row widths/strides, direction, shift and block size are constexpr values.
Pointer dtypes also specialize the kernel. Batch size controls the grid, not an
explicit constexpr. The three cache layouts and gather/scatter directions
require separate variants. There is no explicit JIT warmup in this adapter;
initial variants compile on first use. Compiler-cache invalidation and changed
cache layouts may compile new variants. Compilation counts across model-quality
workloads have not been measured and remain a qualification item.

## Accuracy and tests

Copies must be exact for unchanged dtype. Test with the torch indexed-copy
reference in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mega_gdn_cache_rows.py`.
Coverage includes both shifts, FP32/BF16, non-contiguous outer row stride,
negative gather IDs and zero-slot scatter masking. Metadata tests live in
`tests/ut/models/test_mega_gdn_metadata.py`.
Historical A3 adapter tests also covered pure, mixed, reordered, padded,
non-contiguous, invalid-slot and output-buffer execution; new/old optimized
adapter outputs and caches were bit-identical. These tests do not establish
model-level accuracy on an evaluation dataset.
