# Building and publishing images

This page explains how the vLLM Ascend container images are built, which tag carries
which build, and how to start a build yourself.

Related pages:

- [Dependency Version Management](./dependency_version_management.md) lists the file
  that holds each dependency version.
- [Nightly CI Test](./nightly_ci_test.md) explains how to run the nightly hardware
  tests against a published image.
- [Slash Commands](../../community/slash-commands.md#image-build-image-nightly)
  explains how to verify the images of a pull request.

## The two image layers

A published image is built in two layers. Each layer has its own tag, and the
nightly test image is built on top of the runtime image.

| Layer | Built from | Adds | Tag |
| --- | --- | --- | --- |
| Runtime image | The eight root `Dockerfile*` files | The dependency stack (CANN, PyTorch, torch-npu, Triton Ascend, memcache, memfabric, FLA, Mooncake), vLLM, and the vLLM Ascend source of the built branch | `nightly-<branch>[-<suffix>]` |
| Nightly test image | `.github/workflows/dockerfiles/Dockerfile.nightly.<target>` | The runtime image, the nightly test requirements, and the AISBench benchmark | `nightly-ci-<branch>-<target>[-<openeuler>]` |

The runtime image carries the dependency stack, and the nightly test image
inherits it. The versions live in `requirements.txt` and in the root
`Dockerfile*` files, and no build workflow accepts a version input. Changing a
version therefore means editing the files listed in
[Dependency Version Management](./dependency_version_management.md) and rebuilding
both layers.

## Tags

### Runtime image

The runtime image tag is `nightly-<branch>[-<suffix>]`. A `/` in the branch name
becomes a `-`, so the branch `releases/v0.30.0` is published as
`nightly-releases-v0.30.0`. The suffix selects the chip and the operating system:

| Dockerfile | Chip | OS | Suffix | Example tag on `main` |
| --- | --- | --- | --- | --- |
| `Dockerfile` | A2 | Ubuntu | none | `nightly-main` |
| `Dockerfile.a3` | A3 | Ubuntu | `a3` | `nightly-main-a3` |
| `Dockerfile.310p` | 310P | Ubuntu | `310p` | `nightly-main-310p` |
| `Dockerfile.a5` | A5 | Ubuntu | `a5` | `nightly-main-a5` |
| `Dockerfile.openEuler` | A2 | openEuler | `openeuler` | `nightly-main-openeuler` |
| `Dockerfile.a3.openEuler` | A3 | openEuler | `a3-openeuler` | `nightly-main-a3-openeuler` |
| `Dockerfile.310p.openEuler` | 310P | openEuler | `310p-openeuler` | `nightly-main-310p-openeuler` |
| `Dockerfile.a5.openEuler` | A5 | openEuler | `a5-openeuler` | `nightly-main-a5-openeuler` |

Pushing a PEP 440 version tag such as `{{ vllm_ascend_version }}` publishes the
release image `vllm-ascend:{{ vllm_ascend_version }}` with the same suffixes. A
tag that is not PEP 440 compliant is ignored.

### Nightly test image

The nightly test image tag is `nightly-ci-<branch>-<target>`, where `<target>` is
`a2`, `a3`, `310p`, or `a5`. The branch follows the same `/` to `-` rule as the
runtime image. The openEuler variant adds the `-openeuler` suffix.

A full build publishes two tags. The stable tag is overwritten by every build:

```text
nightly-ci-main-a2
```

The unique tag keeps the history of every build:

```text
nightly-ci-main-a2-cann<version>-<YYYYMMDD>-r<run number>
```

The CANN version in the unique tag is parsed from the `FROM` line of the root
`Dockerfile` of the branch that produced the runtime image, so a CANN bump needs
no workflow change. A build in the release shape, which covers one operating
system and one architecture, publishes the stable tag only.

### Registries

| Layer | Repository |
| --- | --- |
| Runtime image | `swr.cn-north-12.myhuaweicloud.com/ascend/vllm-ascend`, mirrored to `quay.io/ascend/vllm-ascend` |
| Nightly test image | `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend`, which is the repository the test workflows pull from, and `swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend`. The Ubuntu variant is pushed to both repositories, the openEuler variant only to the second one. |

## Build the runtime image

The **Image Build and Push** workflow
([`schedule_image_build_and_push.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/schedule_image_build_and_push.yaml))
builds the runtime image of all eight chip and OS variants.

Start it from the Actions page: **Actions** -> **Image Build and Push** ->
**Run workflow**. The only input is `docker_ref`, the branch to build:

```bash
gh workflow run schedule_image_build_and_push.yaml \
  --repo vllm-project/vllm-ascend --ref main \
  -f docker_ref=main
```

The workflow also runs in two other situations:

| Trigger | What it does |
| --- | --- |
| The `image-build` label on a pull request that targets `main` or a `releases/*` branch | Builds the pull request images for verification. Nothing is published. |
| A push of a `v*` tag | Builds and publishes the release image. |

## Build the nightly test image

The **Nightly Image Build (with base)** workflow
([`schedule_nightly_image_build_with_base.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/schedule_nightly_image_build_with_base.yaml))
builds both layers in one run. Every (chip, OS) pair is an independent pipeline, so
a slow runtime image only delays the nightly test image of that pair.

**Actions** -> **Nightly Image Build (with base)** -> **Run workflow**:

| Input | Meaning | Default |
| --- | --- | --- |
| `vllm_ascend_branch` | The branch to build. It also selects the published tag. | `main` |
| `chips` | The chips to build, as a JSON array: `["a2","a3","310p","a5"]`. | all chips |
| `os` | `all`, `ubuntu`, or `openeuler`. | `all` |
| `skip_base` | `true` builds only the nightly test image. The runtime image must already exist. | `false` |

```bash
# Build the runtime image and the nightly test image of every chip
gh workflow run schedule_nightly_image_build_with_base.yaml \
  --repo vllm-project/vllm-ascend --ref main \
  -f vllm_ascend_branch=main \
  -f 'chips=["a2","a3","310p","a5"]' \
  -f skip_base=false

# Rebuild only the nightly test image of A2 and A3
gh workflow run schedule_nightly_image_build_with_base.yaml \
  --repo vllm-project/vllm-ascend --ref main \
  -f vllm_ascend_branch=main \
  -f 'chips=["a2","a3"]' \
  -f skip_base=true
```

The **Nightly Image Build Schedule** workflow
([`nightly_image_build.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/nightly_image_build.yaml))
builds the nightly test image of the four chips without the runtime layer. It
uses the release shape, so it publishes the stable tag only. It exists to warm up
the build cache; the nightly test workflows rebuild the image before they run the
tests.

## Run the nightly tests against a published image

The nightly test workflows pull `nightly-ci-<branch>-<target>` from the CI
repository. A manual dispatch rebuilds that image first, unless
`skip_build_image` is `true`:

```bash
gh workflow run schedule_nightly_test_a2.yaml \
  --repo vllm-project/vllm-ascend --ref main \
  -f vllm_ascend_branch=main \
  -f test_cases=all \
  -f skip_build_image=true
```

A pull request run never rebuilds the image. It pulls the published
`nightly-ci-<branch>-<target>` and installs the pull request source in the
container on top of it.

See [Nightly CI Test](./nightly_ci_test.md) for the test names, the difference
between a scheduled run and a pull request run, and the profiling options.

## Build images for a pull request

A pull request does not need a manual dispatch. The slash commands build the
images of the pull request head:

| Command | Effect |
| --- | --- |
| `/image build [all\|a2\|a3\|310p\|a5]` | Builds the runtime images for verification. |
| `/image nightly [all\|a2\|a3\|310p\|a5]` | Builds the nightly test images for verification. |
| `/ci presmoke [all\|a2\|a3\|310p\|a5]` | Builds both layers from the pull request head and publishes them to the isolated `-presmoke` repositories. |

The first two need the `image-build` label on the pull request. See
[Slash Commands](../../community/slash-commands.md#image-build-image-nightly)
for the exact syntax and the permissions each command requires, and
[`/ci presmoke`](../../community/slash-commands.md#ci-presmoke) for the options
of the pre-merge build.

## FAQ

**The nightly test job cannot pull the image.**

The test pulls `nightly-ci-<branch>-<target>`, and that image is built on top of
the runtime image `nightly-<branch>[-<suffix>]`. Build the runtime image first,
or let the test workflow build it by leaving `skip_build_image` at `false`.

**The test still runs the old code.**

The code is baked into the image. With `skip_build_image=true` the workflow
reuses the image that is already published under the tag, so rebuild the nightly
test image after you push a new commit, or set `skip_build_image=false`.

**I bumped a dependency version. Which image has to be rebuilt?**

Both layers. The dependency stack lives in the runtime image, so the runtime
image and the nightly test image on top of it are both stale.

**Do I have to change a workflow when I bump CANN?**

No. The CANN version in the unique nightly tag is parsed from the `FROM` line of
the root `Dockerfile`.

**How do I check which versions an image contains?**

Every image stores a snapshot of its installed versions. Read it without starting
vLLM or attaching an NPU:

```bash
docker run --rm --entrypoint cat <image> /usr/share/vllm-ascend/build-info.json
```

See [Inspecting image build versions](./nightly_ci_test.md#inspecting-image-build-versions)
for the fields the snapshot contains.
