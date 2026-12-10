# W2A8 activation and route validation

## Description

- **Function**: prepare or validate routed MXFP8 activations, validate expert
  counts, and define excluded output rows for the mixed W2/MXFP4 complete FFN.
  The public wrappers are in `ops/fused_moe/w2a8_activation.py` and
  `ops/fused_moe/w2a8_routes.py`; callers must use these wrappers rather than
  launching the Triton kernels directly.
- **Formula**: for each group of 32 BF16 values, select the E8M0 scale code
  from the group's maximum absolute value. Round the scaled values to BF16,
  clamp them to `[-448, 448]`, then round to E4M3. A zero group uses scale code
  127. Nonfinite source values become zero and invalidate the row. Already
  quantized inputs retain their finite E4M3 bytes and E8M0 scales without
  requantization. Prefix sums become counts by taking adjacent differences.
- **Algorithm flow**:
    1. Validate host-visible shape, dtype, device, contiguity, and storage
       overlap without transferring device values to the host.
    2. For identity routing, validate counts or prefixes on device and derive
       `[live_rows, valid]`. Invalid metadata produces zero safe counts.
    3. Gather and quantize BF16 inputs, or sanitize existing routed MXFP8
       inputs. Small routed batches can fuse counts validation and preparation.
    4. A capacity-aware FFN consumes the live prefix. The optional finishing
       wrappers clear excluded output rows and, when requested, reduce validity
       flags over live inputs and outputs.
- **Supported modes**: the integration targets Ascend950 mixed-precision FFN
  execution, in eager mode and NPU graph capture/replay. A2/A3 compatibility
  has not been established for this integration.

The production `W2A8ExpertWeights` default (`strict_validity=False`) passes
the dispatcher-produced E4M3 activations and K32 E8M0 scales directly to the
FlashInfer native FFN. It does not launch these Triton validation kernels.
Eager execution can use the resolved native runner; graph execution retains
the registered Torch custom operator. Both consume the same resident weight
bank and counts ABI.

The optional `strict_validity=True` runtime path uses identity metadata and
in-place sanitization before the native FFN, then clears output padding.
The diagnostic wrappers additionally expose BF16 quantization and the full
output-validity reduction. These are diagnostic/operator entry points,
not extra unconditional stages in normal serving.

## Parameters

Optional arguments retain their wrapper defaults.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `hidden` | Input; optionally in-place output | BF16 inputs or dispatched E4M3 values | BF16 / E4M3 | Contiguous `[R, K]` |
| `scales` | Input; optionally in-place output | One E8M0 byte per 32 activation values | One-byte storage | Contiguous, `R * K / 32` elements |
| `source_rows` | Optional input | Source row index; `-1` denotes padding | INT64 | `[R]` |
| `group_list` | Input | One count or cumulative prefix per local expert | INT32 / INT64 | `[E]` |
| `group_type` | Attribute | `0` for prefixes, `1` for counts | Python int | Scalar |
| `route_flags` | Input/output by wrapper | Aggregate route validity | INT32 | `[1]` |
| `route_metadata` | Input/output by wrapper | Live row count and route validity | INT64 | `[2]` |
| `input_flags` | Output/input by wrapper | Per-row or aggregate input validity | INT32 | `[R]` or `[1]` |
| `output` | Input/output | Complete-FFN result to sanitize or clear | BF16 | Contiguous `[R, D]` |
| `validity` | Output | Standalone full-FFN validation result | bool | Scalar tensor |
| `allow_padding` | Attribute | Permit live counts below physical row capacity | bool | Scalar |
| `initialize_padding` | Attribute | Initialize excluded input rows | bool | Scalar |
| `in_place` | Attribute | Sanitize input bytes/scales in their existing storage | bool | Scalar |

## Constraints

- Every tensor must be contiguous on the same explicit NPU device. Public
  preparation wrappers require positive `K` divisible by 32. The native FFN
  integration separately requires its stricter weight geometry, including K64.
- `source_rows` and identity `route_metadata` are mutually exclusive. Invalid
  source indices fail validity; inactive rows do not read the source tensor.
- Identity counts support 1 through 256 local experts. Counts must be
  nonnegative, prefixes must be nondecreasing, and their total must fit the
  physical capacity. With `allow_padding=False`, the total must equal capacity.
- Fused small-batch preparation accepts 1 through 32 rows, widths from 32
  through 4096, and 1 through 256 experts. Larger shapes use the general path.
- `initialize_padding=False` leaves excluded input bytes, scales, and flags
  unspecified. A consumer must obey `live_rows`/counts and never read them.
- In-place preparation requires skipping padding initialization. Writable
  activation and scale storage must not overlap each other or read-only
  metadata. Finite live values remain unchanged; nonfinite bytes/scales may
  be overwritten. In-place preparation omits input status flags.
- Finishing writes `output` and optionally `validity`; these tensors must not
  overlap the inputs being checked. The native single-output ABI cannot expose
  nonfinite intermediate values that become finite after clipping.
- Capture owners must retain returned scratch tensors throughout graph use.
  Dynamic route values remain device-side. Width, tile geometry, and mode
  flags are JIT specialization inputs; distinct variants can compile separate
  kernels. CPU tests do not establish device compilation counts or UB usage.
- This refactor adds no warmup-registry entry. Native FFN startup/warmup is
  separate from the diagnostic Triton wrappers. Hardware validation must warm
  the same public wrappers that it subsequently captures or replays.

## Origin and Differences

- **Origin**: Ascend mixed-precision FFN integration; these operators were
  renamed from the previous mixed-precision implementation without changing the
  quantization mathematics.
- **Differences**: device-side count validation, capacity-aware handling of
  padding, small-batch fused preparation, and persistent tile layouts avoid
  host reads and overlapping 32-byte writes. They are separate from the
  FlashInfer complete-FFN compute operator.

## Test Cases

This internal-review branch retains the following CPU tests under
`tests/ut/quantization/`:

| Test file | Coverage and limits |
| --- | --- |
| `test_w2a8_device_routes.py` | Wrapper arguments, metadata ownership, counts and overflow handling, and route arithmetic checked against a Python reference. Host evaluation of kernel expressions does not execute compiled Triton kernels. |
| `test_w2a8_full_ffn_runtime.py` | Routing, padding contracts, prequantized input reuse, and capture-buffer ownership using CPU test doubles. Capture flags in these tests do not establish NPU graph capture or replay correctness. |
| `test_w2a8_grouped_operator.py` | Operator schema and dispatch checks, tensor reinterpretation, and public-operator fallback using mocked native bindings. These checks do not execute the FlashInfer NPU operator. |
| `test_w2a8_triton_jit_globals.py` | Static detection of unsupported module-global references in JIT bodies. It does not compile device code. |

This branch does not include W2A8 NPU acceptance test entry points or hardware
validation evidence. The retained CPU tests do not establish activation-byte
accuracy on device, compiled-kernel memory behavior, model accuracy, NPU graph
replay correctness, or performance. Those checks remain required on the target
hardware before upstream merge.
