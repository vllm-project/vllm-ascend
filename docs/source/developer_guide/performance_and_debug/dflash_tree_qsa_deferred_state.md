# Deferred QSA state for Qwen4 DFlash tree verification

Status: experimental draft; latest-main device validation is pending.

This draft includes the prerequisite Qwen4 tree-verification and DFlash PD
framework. The optimization described here is the separate opt-in QSA change.

## State representation

For a main chain with one final side leaf, keep the main segment's final cache
rows and their writer-node mapping, then the side leaf's final rows. Reconstruct
the required parent prefix before the side-leaf verification and the accepted
path at commit. This avoids retaining a full cache snapshot for every node while
keeping two native QSA calls per eligible transaction.

The main chain must have consecutive logical positions and unique physical row
writers. Existing guards remain active. Unsupported topologies use the existing
transaction before writes; an unsupported condition after mutation begins is
an error rather than a replay. Initial cache state is restored after verification.

QSA metadata staging also supplies `output_size=len(flat_rows)` to
`repeat_interleave`, avoiding output-size inference from device tensors.

## Configuration

Enable the following entries within the existing `tree_spec_config`:

```json
{
  "qsa_chain_segments": "enabled",
  "qsa_deferred_state": true
}
```

The new flag defaults to false and requires enabled chain segments. Validation
mode retains the existing per-node snapshot reference. Proposal selection,
verification budget, draft weights and sampling are unchanged by this patch.
There is no new environment variable or runtime dependency on hot-reload tools.

## Evidence and limits

CPU reference tests cover ratio-4/128 completion boundaries, raw-ring wrapping,
different branch parents per request, every main-chain acceptance length, side
leaf commits and cache restoration. They use a stateful per-node snapshot oracle.

The experimental NPU observation used disaggregated Qwen4 W4A8 inference with a
BF16 DFlash2 draft, 8 requests at concurrency 8, 16K input and 1024 output tokens.
Combined deferred state and metadata sizing measured 85.4 ms mean TPOT and
44.953 output tokens/s. The saved tree reference measured 204.0 ms and 22.3615
output tokens/s; the historical K7 chain reference measured 75.2 ms and 72.7638
output tokens/s. The tree used K15/B16, so the chain is a workload reference,
not a same-depth tree ablation.

These are single-run historical comparisons with different generated output
trajectories and acceptance lengths. They do not establish stable, lossless
speedup or improvement over the chain. Full 1024-token equivalence, quality
benchmarks, graph mode, 128K input and concurrency 64 remain unvalidated.
