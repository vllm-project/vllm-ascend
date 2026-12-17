# Patching Requirement

Explain new patches in the PR for architectural review.

When adding or changing a patch, read the [patch strategy](../../docs/source/developer_guide/Design_Documents/patch.md) for lifecycle, registration, and removal-plan requirements. A new patch has four concrete steps:

1. Create `vllm_ascend/patch/platform/patch_{module}.py` or `vllm_ascend/patch/worker/patch_{module}.py`.
2. Import it in that sub-package's `__init__.py`.
3. Add a description block to [`vllm_ascend/patch/__init__.py`](__init__.py) with `Target`, `Why`, `How`, `Related PR` and `Future plan`. No test catches a missing block.
4. Add unit and E2E tests.

Your PR must explain:

- Which upstream component the patch targets and why
- How the patch stays minimal and focused
- The performance implications
- The long-term plan for upstream contribution
