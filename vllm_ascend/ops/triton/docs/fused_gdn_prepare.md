# Fused GDN projection preparation

Both prepare operators copy dense QKV, B and A and zero the GDN output buffer
in one Triton launch. Z remains a view of the QKVZ projection. Zeroing the full
output buffer preserves deterministic padding during graph replay, where the
GDN core writes only the actual tokens. Empty batches launch no kernel.

For `T` tokens, `Q` QKV features, `H` local V heads and head dimension `D`:

| Tensor | Shape | Layout |
| --- | --- | --- |
| Packed QKVZ input | `[T, Q + H * D]` | QKV followed by Z |
| Packed BA input | `[T, 2 * H]` | B followed by A |
| QKV output | `[T, Q]` | Contiguous, QKVZ dtype |
| Z output | `[T, H, D]` | View of the QKVZ suffix |
| B and A outputs | `[T, H]` each | Contiguous, BA dtype |
| Core output | `[T, H, D]` | Contiguous, QKVZ dtype, initialized to zero |

## Shared FLA prepare

[`fla/fused_gdn_prepare.py`](../fla/fused_gdn_prepare.py) provides
`fused_gdn_prepare` and `supports_gdn_prepare`. The support predicate checks
matching token counts and devices, projection widths, FP16/BF16/FP32 dtypes
and unit feature strides. The input token stride may include padding.
QKV, B, A and core output are allocated inside a functional custom op.

The shared GDN caller uses this path for supported non-interleaved
projections with more than one token and a matching QKVZ and hidden-state
dtype. A single token or unsupported inputs use the caller's split path.
The kernel uses one-, two- or four-token tiles according to the token count,
dtype and maximum of the QKV and core widths. Wide or FP32 inputs use one
token and a 1024-feature tile. The token count is a runtime argument.

## Qwen4Exp packed prepare

[`qwen4_exp/fused_gdn_prepare.py`](../qwen4_exp/fused_gdn_prepare.py) is
enabled explicitly by Qwen4Exp for its non-interleaved packed projections.
Both inputs must be on the same device with unit feature strides. Padding
between tokens is supported. The wrapper accepts an optional caller-owned
contiguous core buffer with matching shape, dtype and device. A task covers
up to eight tokens and 1024 features.
The launcher caps the program count at the number of vector cores and
distributes contiguous task ranges evenly over the launched programs. The
first feature block of each token tile also copies B and A. The token and
task counts are runtime arguments, so startup warmup uses one representative per
shape and dtype configuration.

[`qwen4_exp/gdn_layer_norm_scatter.py`](../qwen4_exp/gdn_layer_norm_scatter.py)
contains the separate gated RMSNorm and PCP token permutation used after the
GDN recurrence.
