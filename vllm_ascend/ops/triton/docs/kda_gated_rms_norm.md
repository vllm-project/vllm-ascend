# KDA gated RMS normalization with padded output

Kimi KDA calls `rms_norm_gated` with live attention results, an output gate, and
a preallocated output buffer before the output projection. The output buffer
can have extra token rows for sequence parallelism.

## Supported layouts

The inputs use `[T, H, D]` or `[1, T, H, D]` with contiguous attention results.
The optional output has the same head and feature dimensions and may have more
token rows. It must be contiguous and match the input dtype and device.

The direct Triton path supports feature dimensions up to 512 and uses neither
residual nor prenorm mode. With padded output it can read a packed gate whose
features and heads are contiguous within each token even if consecutive tokens
have gaps. The gate's actual token stride is passed as a runtime scalar. Layouts
outside the direct path use the existing fallback.

## Writeback and validation

The kernel applies RMS normalization and the output gate to the live rows,
then writes the results and zero tail directly to the supplied output buffer.
An input that starts at the same position as the output can be updated in place.

The nightly test `test_kimi_norm_gate_padded_qkvg_view` in
`test_kimi_kda_fused_norm_gate.py` compares a packed QKVG view with a contiguous
gate reference for 40 live rows and 48 output rows. It checks that graph replay
produces identical live results and overwrites the tail with exact zeros.
