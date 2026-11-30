# Token-row padding before reduce-scatter

On small sequence-parallel outputs, `ascend_pad_rows_for_reduce_scatter`
returns a new, contiguous matrix. The leading rows are copied bit for bit and
the remaining rows contain positive zero. The TP collective consumes the same
shape, dtype, layout and rank order as the original zero-padded tensor.

The Triton kernel reads only the contiguous live prefix, substitutes zero for
masked input lanes, and writes the destination in 4,096-element blocks. The
output and live element counts are runtime arguments. There is no zero-tensor
cache or mutable workspace. A3 inference supports ND FP16 or BF16 inputs with
a nonempty matrix, a positive tail, at most 32 padded rows and a width of
1,024–8,192. Other inputs use ordinary padding.

The shared expert calls the wrapper before its normal sequence-parallel
reduce-scatter. The compiler also recognizes row-tail zero padding when the
input is a view of an allocated output buffer with another user and the only
consumer is a dim-0 reduce-scatter. This preserves existing GEMM/collective
fusion opportunities. Neither path adds a serving option.
