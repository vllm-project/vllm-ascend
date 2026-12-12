# QSA GBSA caller-owned output

The CANN Python extension allocates an attention output, then the QSA
adapter copies it into a stable graph buffer. `npu_qsa_gbsa_out` instead
passes that buffer to `aclnnGenericBlockSparseAttention`.

The entry supports the QSA contract: TND FP16/BF16 query, PA_BBND KV,
layout_sparse_pattern=4, unquantized inputs, softmax_precision=0, no window,
no returned LSE, residual_block_mode=0 and is_consistent_topk=false. It
supports both stock and Union masks. Output is contiguous with matching
query shape, dtype and device, and cannot alias Q/K/V. It is mutated in
place and the C++ schema explicitly declares this mutation. Meta dispatch
performs no device work.

The generic Python wrapper preserves the existing allocating interface.
When `out` is supplied but the extension or attribute combination does not
support the direct path, the wrapper retains the allocating implementation
and copy. No `contiguous()` is applied to the output because that would
replace the caller's buffer rather than populate it.

CPU wrapper/adapter tests: `tests/ut/ops/test_gbsa_out.py` and
`tests/ut/models/qwen4_exp/test_gbsa_adapter.py` (87 cases passed in the
development environment). These tests mock the device entry and do not
validate the C++ build, ACLNN numerical result or graph replay.

The independent C++ binding build and NPU tests in
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_qsa_gbsa_out.py`
passed on PR200: FP16/BF16, 1/32 query tokens, caller-owned output and replay
after Q contents change. With the production b050 CANN environment, both
stock and Union masks passed (8 cases). The older `1126_PR200_gdn_qsa_opt`
test container requires that environment for Union. The intended
`1127_PR_main_refactor` container also passed all 8 cases with its default
CANN environment, without sourcing the shared b050 installation. Full-model
integration remains to be validated before reporting the TensorMove as
eliminated in the model profiling.
