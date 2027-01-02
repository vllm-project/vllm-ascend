# Dependency version management

vLLM Ascend pins its dependencies in several places, because a package is installed differently in an image, in a CI job, and in a source build. This page lists where each pin lives, so that a version change updates all of them.

For the versions of a release and the compatibility between them, see the [Versioning Policy](../../community/versioning_policy.md#software-dependency-management). This page is about the pins on the development branch.

## Where each pin lives

By default, update every file listed for a component in the same change.

| Component | Pinned in | Notes |
| --- | --- | --- |
| torch | `requirements.txt`, the `[build-system]` section of `pyproject.toml`, `TORCH_REQUIRED_VERSION` in `CMakeLists.txt` | The three files must agree. The native build stops when the installed PyTorch differs from `TORCH_REQUIRED_VERSION`. |
| torchvision, torchaudio | `requirements.txt` | Use the versions that match the pinned torch. |
| torch-npu | `requirements.txt`, the `[build-system]` section of `pyproject.toml` | |
| triton-ascend | `requirements.txt`, the `[build-system]` section of `pyproject.toml`, `.github/workflows/_selected_tests.yaml`, `.github/workflows/schedule_main2main.yaml` | Install the release wheel from [PyPI](https://pypi.org/project/triton-ascend/). |
| memfabric-hybrid, memcache-hybrid, mindie-motor-coord | `requirements.txt`, the `[build-system]` section of `pyproject.toml` | |
| flashinfer-ascend-a2, flashinfer-ascend-a3 | `ARG FLASHINFER_ASCEND_VERSION` in `Dockerfile`, `Dockerfile.openEuler`, `Dockerfile.a3`, `Dockerfile.a3.openEuler`<br>`.github/workflows/_selected_tests.yaml`, `_selected_tests_upstream.yaml`, `schedule_e2e_upstream_test.yaml`, `schedule_main2main.yaml` | Linux aarch64 and x86_64 wheels from the Ascend nightly mirror. |
| flashinfer-ascend-a5 | `ARG FLASHINFER_ASCEND_VERSION` in `Dockerfile.a5`, `Dockerfile.a5.openEuler`<br>`.github/workflows/_selected_tests.yaml` | Linux aarch64 and x86_64 wheels from the Ascend nightly mirror. |
| flash-linear-attention-npu (FLA) | `ARG FLA_VERSION` in the six Dockerfiles listed below; `.github/workflows/_selected_tests.yaml`, `_selected_tests_upstream.yaml`, `schedule_e2e_upstream_test.yaml`, `schedule_main2main.yaml` | One package per chip: `flash-linear-attention-npu-a2`, `-a3`, and `-a5`. Each has its own pin. |
| flash_attn_npu | `ARG FLASH_ATTN_NPU_VERSION` in the six Dockerfiles listed below; `.github/workflows/_selected_tests.yaml` | In `_selected_tests.yaml`, A2/A3 Gemma 4 jobs pin the exact `+npu910...` wheel with `===`, and A5 Gemma 4 jobs skip reinstallation when `flash_attn_npu_3` is already preinstalled in the image (otherwise pinning the `+npu950...` wheel) to match the CI CANN, `torch`, and `torch-npu` versions. |
| mooncake-transfer-engine-npu | `ARG MOONCAKE_VERSION` in the `Dockerfile*` files for A2 and A3, and a literal in `Dockerfile.a5` and `Dockerfile.a5.openEuler`; `.github/workflows/_selected_tests.yaml`, `schedule_main2main.yaml` | It is never added to `requirements.txt`, because its wheels require Glibc 2.35. |
| cannbotdsl, cannbot-arena-net-ops | The two `Dockerfile.a5*` files | Both Dockerfiles install these packages on aarch64 and x86_64. |
| tilelang, apache-tvm-ffi | `tilelang_packages` in the two `Dockerfile.a5*` files, `.github/workflows/_selected_tests.yaml` | The TileLang wheel bundles TVM. |
| deep-gemm-ascend, deep-gemm-pod, deep-ep-ascend, deep-select-ascend, flash-mla-ascend, tile-kernels, deep-jit-cache-a5 | The two `Dockerfile.a5*` files, `.github/workflows/_selected_tests.yaml` | Pinned with `===` to match the CANN base image tag in each Dockerfile. `deep-jit-cache-a5` also tracks the `tilelang` version. Installed on aarch64 and x86_64 in these builds. |
| CANN | The `FROM` line of the eight `Dockerfile*` files; `release_cann_version`, `cann_image_tag`, and `main_cann_version` in `mkdocs.yml` | The documentation variables follow after a release is validated with the new version. |
| vLLM | `.github/vllm-main-verified.commit`, `.github/vllm-release-tag.commit`, `ARG VLLM_TAG` and `ARG VLLM_COMMIT` in the eight `Dockerfile*` files | See [vLLM pins](#vllm-pins). |

The six Dockerfiles that pin FLA and `flash_attn_npu` are `Dockerfile`, `Dockerfile.openEuler`, `Dockerfile.a3`, `Dockerfile.a3.openEuler`, `Dockerfile.a5`, and `Dockerfile.a5.openEuler`. The last two target 950DT products by default (`SOC_VERSION=ascend950dt_9582`). Neither Dockerfile for Atlas 300I Duo installs the per-chip packages.

The workflow files reinstall packages over the image that a CI job starts from. Their pins must match the Dockerfiles, otherwise a test does not run against what the image ships.

## vLLM pins

Two files in `.github/` decide which vLLM a branch is tested against:

- `vllm-main-verified.commit` holds the vLLM main commit that the branch is verified against.
- `vllm-release-tag.commit` holds the vLLM release tag that the branch is matched to.

The PR workflow, the PR bot, the `/ci e2e` command, the main2main schedule, the daily test, and the coverage schedule read them. The Dockerfiles carry the same two values in `VLLM_TAG` and `VLLM_COMMIT`.

Change a pin only together with the changes that make the branch work with the new vLLM. The [Versioning Policy](../../community/versioning_policy.md) explains how a branch, a release, and a vLLM version relate.

## Change a version

1. Find every place the package is pinned. Search for the package name and for the name of the `ARG` that holds its version:

    ```bash
    grep -rnE "flash-linear-attention-npu|FLA_VERSION" \
      Dockerfile* requirements.txt pyproject.toml .github/workflows
    ```

2. Update every hit in the same change. A package with a name per chip has one pin per chip.
3. Check that `requirements.txt` and the `[build-system]` section of `pyproject.toml` still pin the same version of each package they both list.
4. For a new dependency, add a row to the table above.

The versions of torch, torch-npu, torchvision, torchaudio, and triton-ascend that the documentation shows for the development branch are read from `requirements.txt` at build time. They need no separate update.

### Check the pins before building

Run these checks in Bash from the repository root. The diff should be empty for
the shared pins below. Check that `TORCH_REQUIRED_VERSION` matches the torch
pin. Compare the CANN base image and FLA version across the
Ubuntu and openEuler Dockerfiles for each chip. Both Dockerfiles for Atlas 300I Duo omit FLA.

```bash
pins='(torch|torch-npu|triton-ascend|memcache-hybrid|memfabric-hybrid|mindie-motor-coord)==[^",[:space:]]+'
diff -u <(grep -Eo "$pins" requirements.txt | sort) \
        <(grep -Eo "$pins" pyproject.toml | sort)
git grep -nE '^(FROM |ARG FLA_VERSION=)' -- 'Dockerfile*'
git grep -nE '^(torch==|set\(TORCH_REQUIRED_VERSION)' -- requirements.txt CMakeLists.txt
git diff --check HEAD
```

For a PR that changes an image, [build and test a presmoke image](./nightly_ci_test.md#trigger-tests-from-your-pr)
before merging. After the change lands, [rebuild the nightly images and run a test](./nightly_ci_test.md#rebuild-images-after-a-dependency-change)
to verify the published versions.

### Pin nightly builds with ==

A nightly build is published as `<version>+<commit>`, for example `1.0.0.dev20260101+abcdef`. Pin it with `==<version>`. PEP 440 ignores the local part after `+` for `==`, so pip selects the wheel for `<version>`. The `===` operator compares the whole string and would require the `+<commit>` part.

## Special cases

- `mooncake-transfer-engine-npu` is installed in the images and by the CI jobs only. Its wheels require Glibc 2.35, so it cannot go into `requirements.txt`.
- The `tilelang` wheel bundles TVM. Only `Dockerfile.a5`, `Dockerfile.a5.openEuler`, and the selected-test jobs install it.
- The version variables in `mkdocs.yml` belong to two groups. The released stack is updated after a release and its compatible stack are published. The development stack is updated when the verified main build image changes.
