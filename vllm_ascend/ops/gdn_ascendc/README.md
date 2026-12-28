# Ascend 950 GDN RecoverSSM

This optional source build enables Ascend C verification and state commit for six-token windows (one target token and five draft tokens). The verifier is adapted from [#27137](https://github.com/vllm-project/vllm-ascend/pull/27137). The commit kernel composes accepted records in reverse order before a single checkpoint update.

From an editable checkout, source the CANN environment and run

```bash
bash vllm_ascend/ops/gdn_ascendc/build.sh
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_gdn_ascendc_recovery.py
```

Build before starting workers. The libraries are loaded as a pair and cached per process. For a baseline, move both generated libraries out of the package and restart all workers. Use a fresh compilation cache when changing backends.

The fast path uses BF16 checkpoint pages with 128 × 128 states and FP32 replay records of width 257. Verification expects four value heads per key head and a multiple of 16 value heads. Commit only handles unaligned plans with in-place destinations. Each live row must own its page. Page zero is reserved for padding. Single groups retain the existing planner. Groups with identical physical layer slots batch their device page IDs, query offsets and sampler mappings into a single plan. Each active page must have a unique owner across those groups. Convolution compaction still runs. Unsupported shapes, missing builds and other devices use the existing implementation. Do not reuse these local artifacts across CANN versions or devices.

The unaligned RecoverSSM backend advertises device-only commit length support to compatible draft runners. Runners must check all target and draft builders before skipping a host copy. Aligned prefix caching retains CPU token counts.
