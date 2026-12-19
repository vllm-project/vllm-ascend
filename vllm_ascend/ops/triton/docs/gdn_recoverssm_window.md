# Projected GDN RecoverSSM windows

## Description

Paged speculative verification reads a checkpoint, returns the output of each
candidate and writes compact replay records. Only the commit step modifies
checkpoints, after the sampler selects the accepted prefix. The public calls
remain [verify](gdn_recoverssm_verify.md) and [commit](gdn_recoverssm_commit.md).

## Parameters

- Q and K have shape `[1, T, HK, 128]`. V and output use `[1, T, HV, 128]`.
  BF16 heads are packed, but token strides may differ. HV must be a positive
  multiple of HK. Gate inputs have one entry per token and value head.
- The FP32 or BF16 checkpoint has shape `[pages, HV, 128, 128]`. The FP32
  replay tensor has shape `[pages, HV, W, 257]`. Page and head strides may
  include padding. The checkpoint matrix and each replay record are contiguous.
- Offsets partition the logical tokens into rows of length zero through W.
  The request page vector may be strided. Empty rows leave storage untouched.
  Null and negative pages produce zero output and no records.
- Commit uses the existing page plan and layer address table. Requests must
  own independent destinations. Final and boundary writes may alias the
  source within a request.

## Constraints

A2, A3 and A5 share the Triton projection capability. When an adapter selects
TileLang, its existing priority and implementation are unchanged. Triton dispatch depends on the
local shapes, independent of model name or draft method. W ranges from 2
through 8, with up to 128 local value heads. At least 128 row and value-head pairs amortize the extra launches.
The verify wrapper also checks packed layouts, unit-stride offsets and gate
parameters, in-kernel Q/K normalization and default softplus settings.
Other calls use the existing recurrence.

The Triton FP32 workspace holds `rows * (2304 * HK + 2048 * HV) + 2 * T * HV`
elements. At 32 rows, 192 tokens and 8/32 heads it uses 10.30 MiB.
Requests needing over 32 MiB use the original verify path. No persistent
pages are added. Head counts, window, strides and the packed grid shape
specialize the JIT kernels. Row lengths, page IDs and acceptance stay on device.

## Ascend C on A3

An A3 build includes two optional native operators. The public wrappers
select them independently. Both require a six-position window, 32 local
value heads, FP32 checkpoint and replay pages with dense heads, and
INT32 request metadata. Inter-page padding is allowed.

- Verify uses 8 local key heads, BF16 Q/K/V with a token stride of 6144,
  the default scale and BF16 gate inputs. Each Cube handles a key head and
  four value heads. Two Vector subblocks pack K and Q, compute gates and
  solve for two value heads each. The three stages share one launch per
  layer. The stream-local workspace holds 10496 FP32 elements per row and
  key head, or 20.5 MiB for the maximum 64 rows. Empty rows still complete
  the Cube/Vector handshake. Null pages produce zero output and no records.
- Aligned commit processes 2 to 64 requests. One Vector launch consumes
  the existing layer address table and plan. A task owns a 64-row tile of
  one head and holds the source until it has computed both destinations.
  It does not change how the scheduler orders commit and draft execution.

Builds without these operators and unsupported layouts use the existing
Triton dispatch. The TileLang selection policy is unchanged.

## Origin and Differences

The original recurrence adds a rank-one correction after each decay.
For an arbitrary vector x, update its projection directly:

    S_t x = d_t (S_{t-1} x) + c_t (k_t^T x)
    c_t = beta_t (v_t - d_t S_{t-1} k_t)
    y_t = S_t q_t

1. Pack normalized keys and scaled queries as X, padding each half to eight rows.
   Compute decay and update gates once per token and value head.
2. Compute X times the transposed initial state in FP32. Share the Gram matrix
   X times X transpose across the value heads of each key head.
3. Apply earlier corrections in order and emit output, correction, key and decay.
   This avoids intermediate dense states and division by small decays.
   Floating-point reduction order differs from the original recurrence.

Aligned 128-wide Triton commits use two launches only when the ordinary tile can grow
within the device UB budget. The ordinary launch skips requests requiring a
second write. The boundary launch handles both destinations for the remaining
requests. Matching destinations and prefix lengths require only one write.
On A5 the grouped kernel still owns two heads per program and budgets UB for
both. Unaligned commits keep a single launch.

## Test Cases

Run the nightly `test_gdn_recoverssm_{verify,commit,window}_npu.py` suites
under `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/`.
The window suite compares outputs, replay records and committed pages with
the FP64 recurrence and checks mixed row lengths, page aliasing, graph
replay for commit, non-power-of-two head counts and fallback dispatch.

## Example

For a batch of 32 rows with 8 key heads, 32 value heads and five proposed
tokens, call `gdn_recoverssm_verify` with `spec_query_len=6` and the existing
page metadata. After sampling, pass the accepted lengths and page plan to
`gdn_recoverssm_commit`. No additional caller options are required.
