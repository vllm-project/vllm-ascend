# Contributing

## Building and Testing

It's recommended to set up a local development environment to build vllm-ascend and run tests
before you submit a PR.

### Set up a development environment

Theoretically, the vllm-ascend build is only supported on Linux because
`vllm-ascend` dependency `torch_npu` only supports Linux.

But you can still set up a development environment on Linux/Windows/macOS for linting and running basic
tests.

#### Run lint locally

```bash
# Choose a base dir (~/vllm-project/) and set up venv
cd ~/vllm-project/
python3 -m venv .venv
source ./.venv/bin/activate

# Clone vllm-ascend and install
git clone --branch main https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend

# Install lint requirement and enable pre-commit hook
pip install -r requirements-lint.txt

# Run lint (You need to install pre-commits deps via proxy network at first time)
bash format.sh
```

#### Run CI locally

After completing "Run lint" setup, you can run CI (Continuous integration) locally:

```bash
cd ~/vllm-project/

# Install the vLLM commit verified by the main-branch plugin checkout.
VLLM_COMMIT=$(tr -d '[:space:]' < vllm-ascend/.github/vllm-main-verified.commit)
git init vllm
git -C vllm fetch --depth 1 https://github.com/vllm-project/vllm.git "$VLLM_COMMIT"
git -C vllm checkout --detach FETCH_HEAD
cd vllm
VLLM_TARGET_DEVICE="empty" pip install .
cd ..

# Install requirements
cd vllm-ascend
# For Linux:
pip install -r requirements-dev.txt
# For non-Linux:
cat requirements-dev.txt | grep -Ev '^#|^--|^$|^-r' | while read PACKAGE; do pip install "$PACKAGE"; done
cat requirements.txt | grep -Ev '^#|^--|^$|^-r' | while read PACKAGE; do pip install "$PACKAGE"; done

# Run ci:
bash format.sh ci
```

#### Submit the commit

Use `-s` to add the DCO sign-off and write the [commit message](#commit-message-content) in your editor.

```bash
git commit -s
```

🎉 Congratulations! You have completed the development environment setup.

### Testing locally

You can refer to [Testing](./testing.md) to set up a testing environment and running tests locally.

### Local native build cache

When a source build compiles native csrc actions, their reusable local entries are
stored in the ignored `csrc/build_cache` directory. Set
`VLLM_ASCEND_BUILD_CACHE_DIR` to an absolute path to use a different directory.
This is local build state, not a remote OBS snapshot; deleting it while no
build is running only makes the next relevant source build cold. Builds that
disable custom-kernel compilation do not exercise the custom-operator action
cache.

If you change a generated operator input, compiler command, or toolchain
dependency, review the [cache identity and CMake integration contract](../Design_Documents/persistent_csrc_build_cache.md#cmake-integration-contract)
in the design document.

## DCO and Signed-off-by

When contributing changes to this project, you must agree to the DCO. Commits must include a `Signed-off-by:` header which certifies agreement with the terms of the DCO (Developer Certificate of Origin).

Using `-s` with `git commit` will automatically add this header.

## Commit message content

Keep the commit body brief.

- **Problem** — Describe when the issue occurs and how it affects users or developers.
  For a feature, explain which capability is missing.
- **Fix** — Explain what this commit changes and why it addresses the problem.
- **Validation** — Summarize what you checked and the outcome in one sentence. Mention any relevant check still pending.

Put detailed accuracy and performance results under **How was this patch tested?** in the
[PR template](https://github.com/vllm-project/vllm-ascend/blob/main/.github/PULL_REQUEST_TEMPLATE.md#how-was-this-patch-tested).

## PR Title and Classification

Only specific types of PRs will be reviewed. Include one change-type tag in the PR title. The [CI title check](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/pr_test.yaml) accepts exactly these tags, case-insensitively; a title without one of them fails the check:

- `[Feature]` for new capabilities, including new model, hardware, and operator support.
- `[Performance]` for performance optimizations.
- `[BugFix]` for bug fixes.
- `[Refactor]` for refactors that do not change behavior.
- `[Test]` for tests (such as unit tests).
- `[CI]` for build or continuous integration improvements.
- `[Doc]` for documentation fixes and improvements.
- `[Community]` for community processes such as committer and code-owner nominations.
- `[Misc]` for PRs that do not fit the above categories. Please use this sparingly.
- `[Revert]` for revert PRs.

!!! note

    If the PR spans more than one category, a second bracketed tag naming the module may follow the change-type tag, as in `[BugFix][KV Pool] ...`.

## Release Notes

If users can notice your change, include a release note fragment in the same PR:
`release_notes/fragments/<PR number>.yaml`. This covers new model, hardware, or operator
support, new features, changes to user-facing APIs, parameters, or configuration, behavior
or default changes, dependency and toolchain updates, performance improvements, and
important bug fixes. Internal changes, such as refactors, tests, CI, tooling, and
documentation edits, do not need a fragment.

The fragment is reviewed together with the code. Decide by writing the user sentence
("Users can now ...", "Users no longer ..."); if you cannot write it, the PR needs no
fragment and the PR body should say so. Being unsure is not a reason to add one. See
`release_notes/README.md` in the repository root for the principles, the format, and the
template.

## Others

You may find more information about contributing to vLLM Ascend backend plugin on [<u>docs.vllm.ai</u>](https://docs.vllm.ai/en/latest/contributing).
If you encounter any problems while contributing, feel free to submit a PR to improve the documentation to help other developers.
