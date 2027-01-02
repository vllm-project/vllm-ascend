# Set up a development environment

How much you need to install depends on what you plan to do.

| You want to | You need | See |
| --- | --- | --- |
| Fix documentation or run the linters | Python and `pre-commit`. Any operating system. | [Lint and docs only](#lint-and-docs-only) |
| Run the same checks as CI before pushing | The lint tools and the vLLM commit that the branch is verified against | [Run CI locally](#run-ci-locally) |
| Run unit tests | vLLM and vLLM Ascend built from source. A CANN container is enough, no NPU needed. | [Test containers](#test-containers) |
| Run E2E tests or benchmarks | A machine with NPUs and a released image | [Test containers](#test-containers) |

vLLM Ascend's native dependencies (`torch_npu` and the CANN toolkit) only support Linux. Linting and building the documentation also work on macOS and Windows.

## Lint and docs only

```bash
git clone https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-lint.txt
pre-commit install
```

`pre-commit install` is optional. It runs the hooks at commit time and adds the DCO sign-off to your commit message when it is missing.

Run `bash format.sh` or `bash format.sh changed` to check your uncommitted changes across the repository. This includes staged and unstaged changes and new, untracked files that Git does not ignore. If you have already committed all your changes, the command has nothing to check.

Use `bash format.sh all` to run the local hooks on all tracked files. Before opening a pull request, run `bash format.sh ci` to check all tracked files with the CI hooks, including the Markdown linter.

The first run downloads the hook environments and may take a few minutes. Some hooks rewrite files, so inspect the diff afterwards. Run `bash format.sh --help` to see the available modes.

To preview the documentation site locally, follow the [documentation build instructions](https://github.com/vllm-project/vllm-ascend/blob/main/docs/README.md).

## Run CI locally

CI installs vLLM at the commit that the branch is verified against. Do the same when you need the same lint and mypy results as CI, for example after changing Python code. Run the commands from the root of your vLLM Ascend checkout. They put vLLM next to it, in a sibling directory:

```bash
# Read the verified vLLM commit.
VLLM_COMMIT=$(tr -d '[:space:]' < .github/vllm-main-verified.commit)

# Fetch that commit into a sibling directory and check it out.
mkdir -p ../vllm
git -C ../vllm init
git -C ../vllm fetch --depth 1 https://github.com/vllm-project/vllm.git "$VLLM_COMMIT"
git -C ../vllm checkout --detach FETCH_HEAD

# Install vLLM without its CUDA kernels.
VLLM_TARGET_DEVICE="empty" python3 -m pip install ../vllm

# Install the development requirements of vLLM Ascend.
python3 -m pip install -r requirements-dev.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu/ \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
    --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
```

On a non-Linux system, install the development requirements line by line instead, because some of them are Linux only:

```bash
cat requirements-dev.txt | grep -Ev '^#|^--|^$|^-r' | while read PACKAGE; do python3 -m pip install "$PACKAGE"; done
```

Then run the checks:

```bash
bash format.sh ci
```

If `format.sh ci` fails on `gitleaks-offline-scan` alone, the hook could not run on your machine. This happens for environment or Git history reasons even when the change adds no secret. Continue and let CI confirm.

## Test containers

The fastest way to get a test environment is a container image. The container needs [Ascend Docker Runtime](../../getting_started/installation.md#installation-ascend-docker-runtime) 26.3.0 or later on the host. It selects the NPUs with `ASCEND_VISIBLE_DEVICES`. If the installed release is older, mount the two paths named in that section, or upgrade.

=== "No NPU"

    Use the CANN image to run the unit tests on CPU:

    ```bash
    cd ~/vllm-project/

    export IMAGE=quay.io/ascend/cann:{{ cann_image_tag }}
    docker run --rm --name vllm-ascend-ut \
        -v $(pwd):/vllm-project \
        -v ~/.cache:/root/.cache \
        -ti $IMAGE bash
    ```

    Run the remaining commands inside the container:

    ```bash
    export SRC_WORKSPACE=/vllm-workspace
    mkdir -p $SRC_WORKSPACE
    cd $SRC_WORKSPACE

    apt-get update -y
    apt-get install -y python3-pip git vim wget net-tools gcc g++ cmake libnuma-dev curl gnupg2

    # Get the sources.
    git clone -b {{ vllm_ascend_version }} --depth 1 https://github.com/vllm-project/vllm-ascend.git
    git clone -b {{ vllm_version }} --depth 1 https://github.com/vllm-project/vllm.git

    # Build vLLM without its CUDA kernels.
    cd $SRC_WORKSPACE/vllm
    VLLM_TARGET_DEVICE=empty python3 -m pip install .
    python3 -m pip uninstall -y triton

    # Build vLLM Ascend.
    cd $SRC_WORKSPACE/vllm-ascend
    export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/ascend-toolkit/latest/$(uname -m)-linux/devlib
    # For a CPU environment, set SOC_VERSION for the target chip.
    export SOC_VERSION="ascend910b1"
    python3 -m pip install .
    python3 -m pip install -r requirements-dev.txt
    ```

    `SOC_VERSION` selects the chip that the custom kernels are compiled for. See [setup.py](https://github.com/vllm-project/vllm-ascend/blob/main/setup.py) for the accepted values.

=== "One NPU"

    ```bash
    # Update ASCEND_VISIBLE_DEVICES according to the NPU you want (/dev/davinci[0-7]).
    export ASCEND_VISIBLE_DEVICES=0
    # A2 Ubuntu image. Use nightly-main-a3 for A3, and add -openeuler for openEuler.
    export IMAGE=quay.io/ascend/vllm-ascend:nightly-main
    docker run --rm \
        --name vllm-ascend \
        --shm-size=1g \
        -e ASCEND_VISIBLE_DEVICES \
        -v /root/.cache:/root/.cache \
        -p 8000:8000 \
        -it $IMAGE bash
    ```

=== "Multiple NPUs"

    ```bash
    # A2 Ubuntu image. Use nightly-main-a3 for A3, and add -openeuler for openEuler.
    export IMAGE=quay.io/ascend/vllm-ascend:nightly-main
    docker run --rm \
        --name vllm-ascend \
        --shm-size=1g \
        -e ASCEND_VISIBLE_DEVICES=0-3 \
        -v /root/.cache:/root/.cache \
        -p 8000:8000 \
        -it $IMAGE bash
    ```

### Check a nightly image before running unit tests

The `nightly-main` tag moves independently of your local checkout. A version mismatch can cause an import error before pytest collects any tests. Inside the container, compare the **vLLM** commit in the [image build information](./nightly_ci_test.md#inspecting-image-build-versions) with the commit verified for your vLLM Ascend `main` checkout.

```bash
# Use your mounted checkout instead if you are testing local changes.
cd /vllm-workspace/vllm-ascend/
cat .github/vllm-main-verified.commit
python3 -c 'import json, sys; print(json.load(sys.stdin)["components"]["vllm"]["commit_sha"])' \
    < /usr/share/vllm-ascend/build-info.json
```

If the commits differ or the image does not record a commit, use a matching image or follow [Run CI locally](#run-ci-locally) to install the verified vLLM revision. The build information describes the original image and does not change when you reinstall packages.

The image includes the runtime packages. Install the test dependencies from the same checkout before running pytest, especially if pytest reports a missing plugin such as `pytest-mock`:

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pip check
```

??? note "Retry a failed pip download or use a mirror in mainland China"

    If a PyPI mirror returns HTTP 403 or stalls while downloading a wheel, retry with a different index for this command only. For example, if you can reach PyPI:

    ```bash
    python3 -m pip install -r requirements-dev.txt \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cpu/ \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
    ```

    Keep the extra indexes for CPU and Ascend wheels. To use a mirror, replace `https://pypi.org/simple` with one of the following URLs:

    - Huawei Cloud: `https://mirrors.huaweicloud.com/repository/pypi/simple/`
    - Alibaba Cloud: `https://mirrors.aliyun.com/pypi/simple/`
    - Tsinghua University: `https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple`

    ```bash
    # Optional APT mirror inside the Ubuntu container.
    sed -i 's|ports.ubuntu.com|mirrors.huaweicloud.com|g' /etc/apt/sources.list
    ```

??? note "Triton downloads in nightly NPU images"

    Before removing any packages, run `python3 -m pip show triton-ascend triton` and compare the Triton Ascend version with `requirements.txt` in your checkout. If it matches and Triton works, leave both packages installed. Uninstalling them can force pip to download the large Triton wheel again.

    If reinstalling community Triton overwrote Triton Ascend files, follow the [installation guide](../../getting_started/installation.md#installation-software-environment) to reinstall both packages with the version pinned by your checkout. Avoid `--no-deps` on a clean install because it skips required dependencies.

Go to [Write and run tests](./testing.md) for the test commands.

## Local native build cache

When a source build compiles native csrc actions, their reusable local entries are stored in the ignored `csrc/build_cache` directory. Set `VLLM_ASCEND_BUILD_CACHE_DIR` to an absolute path to use a different directory. This is local build state, not a remote OBS snapshot. Deleting it while no build is running only makes the next relevant source build cold. Builds that disable custom-kernel compilation do not exercise the custom-operator action cache.

If you change a generated operator input, compiler command, or toolchain dependency, review the [cache identity and CMake integration contract](../Design_Documents/persistent_csrc_build_cache.md#cmake-integration-contract) in the design document.
