# TileLang GDN RecoverSSM on Ascend A5

The optional TileLang implementation shares the existing GDN RecoverSSM
metadata and commit lifecycle. Select it with:

```text
--use-replayssm
--additional-config '{"gdn_recoverssm_backend":"tilelang"}'
```

The default backend remains Triton. TileLang with Ascend support is an optional
dependency and is loaded only when selected. Missing dependencies or unsupported
hardware fail during initialization; they do not silently select another backend.

## Models and precision

The shared implementation covers the GDN geometry used by Qwen4Exp (Flash Next),
Qwen3.6-35B-A3B, and Qwen3.5-397B-A17B: K/V head dimensions 128, with value/key
head ratios 3, 2, and 4 respectively. Actual head counts are obtained after TP
partitioning, not from model names.

Checkpoint state remains in the configured FP32 or BF16 dtype. Replay records
are FP32. Four-token, aligned BF16 verification uses a mixed Cube/vector kernel.
FP32, other windows, and strided state use TileLang SIMT verification and commit;
they do not cast checkpoint state to BF16 or fall back to Triton. This dispatch
choice does not imply equal performance for the two precisions.

Current framework constraints still apply: BF16 activations, an enabled MTP
window, TP divisibility, PP/PCP/DCP equal to one, and supported Mooncake connectors.
The implementation does not enable additional parallel modes.

## Execution and cache ownership

Verify reads a checkpoint and writes output and replay records. After sampling,
the existing RecoverSSM commit hook receives accepted counts and submits Plan,
Compact and Commit on the caller's stream before MTP Draft. No dedicated recovery
stream, event handshake, cross-group merge, or runtime graph capture is added.

Each cache group owns its physical page table, pointer tables and reusable plan
storage. Immutable commit descriptors are bound once with that context. Different
groups are never merged by comparing pointer identities. Accepted counts stay
on device and are not copied to a staging buffer for each group.

Qwen4Exp retains its pooled convolution/checkpoint/replay layout. PLE and the
QSA-only draft model do not inherit the target's recovery flags. Mooncake V2
transfers the persistent convolution and checkpoint views; replay remains local
to the decoder. APC align mode retains its boundary snapshot/postprocess rules.

Experimental draft-stack controls for asynchronous commit, cross-group merging,
private AscendC package roots, and core limits are not part of this interface.
A separate synchronous recovery graph is intentionally not included in this
refactor; compare same-stream eager and capture before deciding whether its
additional code and memory budget are justified.

## Validation

CPU tests cover metadata dispatch, cache descriptors, physical page strides,
model geometry, state precision, PLE/draft isolation and transfer descriptors.
Offline binary compilation validates the A5 kernel toolchain but does not
establish NPU numerical accuracy, MTP acceptance or end-to-end performance.

The NPU tests are:

- `tests/e2e/nightly/single_node/ops/singlecard_ops/test_tilelang_gdn_recoverssm.py`
- `tests/e2e/nightly/single_node/ops/singlecard_ops/test_tilelang_gdn_commit.py`

They cover padded rows, state precision, GQA ratios, multiple accepted-state
updates, boundary snapshots, physical page strides, compaction and graph replay.
Before reporting model gains, run each model against its own Off/Triton baseline
with identical state precision and data, and check MTP acceptance separately.
