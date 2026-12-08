# A3 INT64 Index input materialization

CustomIndexSlice copies the logical elements of a 2D INT64 view into a new
contiguous tensor. Unit inner stride and nonnegative row stride are required.
Input storage, row/column sizes, stride and storage offset are passed to ACLNN.
One AIV core performs tiled DMA via DataCopyPad; no INT64-to-float conversion.
The existing cache Index retains its bounds checks, negative-index semantics
and lookup behavior. Unsupported layouts use the original contiguous fallback.

Build from csrc with `bash build.sh --pkg --ops=custom_index_slice --soc=ascend910_93`.
Install the resulting OPP package into `vllm_ascend/_cann_ops_index_slice`, then run
`python build_index_slice_extension.py`. The Python entry point is
`vllm_ascend.ops.index_slice.index_slice(positions)`; the attention lookup uses
`cache[index_slice(positions)]`. The existing core extension is retained.

Kernel: op_kernel/custom_index_slice.cpp. Host: op_host/ (registration, shape,
tiling). Torch adapter: custom_index_slice_torch_adpt.h; separate extension:
csrc/index_slice_extension/. Meta dispatch supports graph tracing.
