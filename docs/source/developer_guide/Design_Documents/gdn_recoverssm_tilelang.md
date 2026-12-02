# Next RecoverSSM on Ascend A5

This integration is scoped to Qwen4Exp (Flash Next). Existing main support for
other Qwen GDN models is unchanged. Model policy, backend binding and recovery
graphs live in `models/qwen4_exp`; shared metadata, cache and Mooncake code remain
in their existing modules. TileLang kernels accept tensors and numerical layout
descriptors and do not import model or worker objects.

## Configuration

```text
--use-replayssm
--additional-config '{"gdn_recoverssm_backend":"tilelang","gdn_recoverssm_execution_config":{"capture_commit":true}}'
```

`gdn_recoverssm_backend` defaults to `triton`, preserving the existing path.
`capture_commit` defaults to `false`. Selecting TileLang requires an A5 build of
TileLang with Ascend support; missing dependencies fail during model setup.
The capture option requires the V2 runner. It is independent of static kernels.
There are no async, cross-group merge or user-facing core-limit switches.

## Precision and ownership

State remains in the configured FP32 or BF16 dtype; replay records are FP32.
Four-token aligned BF16 Verify uses the mixed Cube/vector kernel. FP32, other
windows and strided state use TileLang SIMT without silently changing precision
or falling back to Triton. Existing BF16 activation, MTP, TP-divisibility,
PP/PCP/DCP=1 and connector constraints still apply.

Each GDN cache group owns its page table, pointer tables and reusable plan buffer.
The Next constructor selects Verify and a commit binder once per GDN layer;
metadata construction binds tensor descriptors only after KV allocation. PLE and
QSA-only MTP keep independent recovery flags. Mooncake transfers convolution and
checkpoint only; replay remains decoder-local. APC align retains boundary
snapshots and postprocessing after Commit.

## Synchronous graph lifecycle

Plan, Compact and Commit finish on the caller's stream before MTP Draft. There
is no recovery side stream or event handshake. A graph contains all target GDN
groups in order, keeping their physical page tables independent.

Before real KV allocation, startup captures against a disposable NULL cache,
measures graph allocations and reserves that amount plus 150 MiB. Temporary
bindings are released even if capture fails. Both explicit and automatic cache
budgets deduct the reserve before physical multi-group budget conversion.
After normal target/draft warmup, recovery graphs are captured with real cache
addresses. Only int32 accepted-count buckets are captured. Accepted counts are
staged once per replay; group-specific metadata stays separate. A new signature
or dtype falls back to the same backend on the same stream, never online capture.
Rebinding/shutdown releases graphs before page owners can be discarded.

## Validation and PR boundary

#22552 supplies standalone TileLang kernels, tensor dispatch, numerical tests and
its release note. #23310 supplies Next binding, configuration, shared-cache/PD
fixes, CPU-length consumer registration and synchronous recovery graphs. The
retained synchronous functionality from #23335 is included in #23310.

CPU tests validate configuration, pooled views, MTP/PLE isolation, PD descriptors,
padding, independent groups, graph reuse/misses, budget subtraction and failure
cleanup. Offline A5 binary compilation validates the toolchain, not device
numerical accuracy or speed. NPU tests cover Verify/Commit/Compact, FP32/BF16,
empty rows, boundary snapshots, physical strides, graph replay and repeated steps.
The Next integration still needs NPU output/MTP/PD and performance acceptance.
Historical measurements are not measurements of this refactor.
