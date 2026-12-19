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

Run the linters with `bash format.sh`. It runs every hook on all files and rewrites the files it can fix, so inspect the diff afterwards. The first run downloads the hook environments and may need a few minutes.

`bash format.sh ci` runs everything the plain command runs, plus the hooks that only run in CI, such as the Markdown and workflow linters. Use this variant before opening a pull request.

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
python3 -m pip install -r requirements-dev.txt
```

On a non-Linux system, install the development requirements line by line instead, because some of them are Linux only:

```bash
cat requirements-dev.txt | grep -Ev '^#|^--|^$|^-r' | while read PACKAGE; do python3 -m pip install "$PACKAGE"; done
```

Then run the checks:

```bash
bash format.sh ci
```

!!! note
    `bash format.sh ci` runs `pre-commit run --all-files --hook-stage manual`: the
    lint and static checks of the CI pipeline, not the unit or E2E tests. See
    [Write and run tests](./testing.md) for the test commands.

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

After an NPU container starts, install the development packages for your checkout. The nightly image already contains vLLM and vLLM Ascend:

```bash
cd /vllm-workspace/vllm-ascend/
python3 -m pip install -r requirements-dev.txt
```

??? note "Mirrors that speed up downloads in mainland China"

    The following mirrors are optional.

    ```bash
    # APT and PyPI inside the container.
    sed -i 's|ports.ubuntu.com|mirrors.huaweicloud.com|g' /etc/apt/sources.list
    pip config set global.index-url https://mirrors.huaweicloud.com/repository/pypi/simple/

    # PyTorch CPU wheels and the Ascend PyPI repository, for a TorchNPU development build or an x86 machine.
    export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cpu/ https://repo.huaweicloud.com/ascend/repos/pypi"

    # PyPI mirror for the NPU images.
    pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
    ```

Go to [Write and run tests](./testing.md) for the test commands.

## Local native build cache

When a source build compiles native csrc actions, their reusable local entries are stored in the ignored `csrc/build_cache` directory. Set `VLLM_ASCEND_BUILD_CACHE_DIR` to an absolute path to use a different directory. This is local build state, not a remote OBS snapshot. Deleting it while no build is running only makes the next relevant source build cold. Builds that disable custom-kernel compilation do not exercise the custom-operator action cache.

If you change a generated operator input, compiler command, or toolchain dependency, review the [cache identity and CMake integration contract](../Design_Documents/persistent_csrc_build_cache.md#cmake-integration-contract) in the design document.
