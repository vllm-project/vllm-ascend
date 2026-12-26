First, install the system dependencies for the container operating system and configure the pip mirror.

For Ubuntu:

<!-- doctest: installation-common-prerequisites-ubuntu -->

```bash
sed -i 's|ports.ubuntu.com|mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list
apt-get update -y && apt-get install -y gcc g++ cmake ninja-build libnuma-dev wget git curl jq

pip config set global.index-url "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
```

For openEuler:

<!-- doctest: installation-common-prerequisites-openeuler -->

```bash
yum update -y && yum install -y gcc g++ cmake ninja-build numactl-devel wget git curl jq patch

pip config set global.index-url "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
```

Choose one of the following methods to install `vllm` and `vllm-ascend`. PyTorch and TorchNPU are installed automatically as dependencies during this step using the compatible versions for the selected release.

??? note "Installation method comparison"

    | Method | Package type | Hardware handling | Recommended for |
    | --- | --- | --- | --- |
    | **pip** | vLLM built from source; prebuilt vLLM Ascend wheel | Installs the standard `vllm-ascend` wheel, which currently targets A2 | A2 users who want the simplest installation |
    | **uv** | Prebuilt wheel | Uses WheelNext wheel variants to select a compatible build for the detected hardware | Users who want a prebuilt wheel selected for their hardware |
    | **Source** | Source code | Builds and installs vLLM Ascend for the current environment | Development, customization, or environments without a suitable prebuilt wheel |

=== "pip installation"

    This installation method currently supports only **A2** builds and does not automatically support A3, Atlas 300I Duo, Atlas 200I Pro, or 950DT Products. For other hardware, use a prebuilt image, the uv installation, or a source installation.

    <!-- doctest: installation-pip-install -->

    ```bash
    VLLM_TARGET_DEVICE=empty \
    VLLM_VERSION_OVERRIDE={{ release_vllm_version }} \
    pip install -v --no-binary vllm "vllm=={{ release_vllm_version }}" \
        --extra-index-url https://download.pytorch.org/whl/cpu/

    pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu/ \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
        "vllm-ascend=={{ release_vllm_ascend_version }}"
    ```

    ??? tip "If pip cannot verify the Huawei Cloud mirror certificate"

        The Huawei Cloud package index uses HTTPS, so `--trusted-host` is not normally required. If pip reports an SSL certificate verification or untrusted-host error for `repo.huaweicloud.com`, first update pip and the operating system CA certificates, or configure the CA bundle required by your network.

        As a temporary workaround on a trusted network, retry the vLLM Ascend installation command with `--trusted-host repo.huaweicloud.com`.

        This option tells pip to trust the host even when HTTPS validation fails, which weakens protection against man-in-the-middle attacks. Use it only when you trust the network and cannot fix the certificate configuration.

    ??? tip "If `arctic-inference` is built against the wrong Python"

        `arctic-inference`, a dependency of `vllm-ascend`, compiles a C extension during installation. On a host with more than one Python version, its CMake setup can select the system interpreter instead of the one running pip, and the installation stops with an error like:

        ```text
        Could NOT find Python (missing: Python_INCLUDE_DIRS Development.Module)
          (found suitable version "3.10.12", minimum required is "3.10")
        ```

        Point CMake at the interpreter that runs pip, then retry the installation. In the commands below, use the versioned interpreter when `python3` is not the one running pip, for example `python3.12`:

        ```bash
        PYTHON_BIN="$(python3 -c 'import sys; print(sys.executable)')"
        PYTHON_INCLUDE="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
        export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DPython_EXECUTABLE=$PYTHON_BIN -DPython_INCLUDE_DIR=$PYTHON_INCLUDE"

        pip install \
            --extra-index-url https://download.pytorch.org/whl/cpu/ \
            --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
            "vllm-ascend=={{ release_vllm_ascend_version }}"
        ```

        The same `CMAKE_ARGS` value applies to the uv and source installation methods. This build failure comes from the dependency itself; see [ArcticInference#280](https://github.com/snowflakedb/ArcticInference/issues/280).

    Check the device build type:

    <!-- doctest: installation-pip-device-check -->

    ```bash
    python - <<'PY'
    from vllm_ascend._build_info import __device_type__

    print("vLLM Ascend wheel device type:", __device_type__)
    assert __device_type__ == "A2", __device_type__
    PY
    ```

=== "uv installation"

    WheelNext selects a vLLM Ascend wheel that matches the hardware from the variant index. First, install and verify `uv`:

    <!-- doctest: installation-uv-bootstrap -->

    ```bash
    # Install the WheelNext build of uv. This command patches the installer to skip its checksum verification, so run it only on a trusted network.
    curl -LsSf https://astral.sh/uv/install.sh | sed 's/verify_checksum "$_file"/true/' | INSTALLER_DOWNLOAD_URL=https://wheelnext.astral.sh sh
    source $HOME/.local/bin/env
    ```

    <!-- doctest: installation-uv-install -->

    ```bash
    # Install vllm-project/vllm. The installed version is {{ release_vllm_version }}.
    VLLM_TARGET_DEVICE=empty \
    VLLM_VERSION_OVERRIDE={{ release_vllm_version }} \
    pip install -v --no-binary vllm "vllm=={{ release_vllm_version }}" \
        --extra-index-url https://download.pytorch.org/whl/cpu/

    # Install vllm-project/vllm-ascend from wheelnext index.
    uv pip install --system \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/variant \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
        --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
        --find-links https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/ \
        "vllm-ascend=={{ release_vllm_ascend_version }}"
    ```

    ??? tip "Clear the cache if uv installation fails"

        If `uv pip install` fails because of a corrupted cache or stale package data, clear the uv cache before running the installation command again:

            uv cache clean

    Check the device build type:

    <!-- doctest: installation-uv-device-check -->

    ```bash
    python - <<'PY'
    from vllm_ascend._build_info import __device_type__
    print("vLLM Ascend wheel device type:", __device_type__)
    PY
    ```

=== "source installation"

    ???+ warning "A3 source installation"

        When installing vLLM Ascend from source for A3, run `git submodule update --init --recursive` manually or make sure that the environment has internet access so the required submodules can be downloaded automatically.

    Install vLLM first, then install vLLM Ascend:

    <!-- doctest: installation-source-install -->

    ```bash
    # Install vLLM.
    git clone --depth 1 --branch {{ vllm_version }} https://github.com/vllm-project/vllm
    cd vllm
    VLLM_TARGET_DEVICE=empty pip install -e . \
        --extra-index-url https://download.pytorch.org/whl/cpu/
    cd ..

    # Install vLLM Ascend.
    git clone --depth 1 --branch {{ vllm_ascend_version }} https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    # git submodule update --init --recursive
    pip install -e . \
        --extra-index-url https://download.pytorch.org/whl/cpu/ \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
    cd ..
    ```

    ??? tip "Reinstalling after a CANN version change"

        If you upgrade or downgrade CANN and encounter compatibility issues,
        consider performing a clean rebuild of vLLM Ascend to avoid reusing
        build artifacts or caches from the previous CANN environment.

        Run the following commands from the vLLM Ascend repository root
        after configuring the selected CANN environment:

        ```bash
        # Remove previous build artifacts and caches.
        rm -rf csrc/build csrc/build_out csrc/build_cache build

        # Rebuild custom kernels and reinstall vLLM Ascend.
        pip install -e . \
            --extra-index-url https://download.pytorch.org/whl/cpu/ \
            --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
            --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly
        ```

        **Note:** If `VLLM_ASCEND_BUILD_CACHE_DIR` is set, the build cache
        is stored in the specified directory instead of `csrc/build_cache`.
        Clear the custom cache separately after verifying it is safe to
        remove, especially if it is shared by other builds.

After completing any of the three installation methods, install the kernel packages for your hardware in the same Python environment:

=== "A2 / A3 / 950DT Products"

    Reinstall the matching Triton Ascend version, then install FLA NPU. FLA NPU is required during worker initialization on these devices and is not installed automatically with `vllm-ascend`.

    The following example installs FLA NPU for A2:

    <!-- doctest: installation-post-standard -->

    ```bash
    pip uninstall -y triton triton-ascend

    pip install \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
        "triton-ascend=={{ release_triton_ascend_version }}"

    pip install --no-deps \
        --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
        "flash-linear-attention-npu-a2=={{ release_fla_npu_version }}"
    ```

    ???+ note "FLA NPU packages"

        For A3, replace `flash-linear-attention-npu-a2` with `flash-linear-attention-npu-a3`. For 950DT Products (A5), use `flash-linear-attention-npu-a5` instead. Keep the same version; pip selects the wheel for your host architecture automatically.

        These packages require Glibc 2.34 or later and a libstdc++ runtime providing `GLIBCXX_3.4.29`.

    ??? note "Can community Triton and Triton Ascend coexist?"

        For Triton Ascend 3.2.0 and earlier, uninstall community Triton before installing Triton Ascend.

        For Triton Ascend 3.2.1 and later, installing Triton Ascend first installs the required community Triton package and then provides its Ascend-specific implementation over the shared installation paths. If Triton is reinstalled or upgraded afterward, it may overwrite the Triton Ascend files. In that case, uninstall both packages and reinstall Triton Ascend.

        For more Triton Ascend installation guidance, see [Triton Ascend > FAQ](https://github.com/Ascend/triton-ascend/blob/main/docs/en/FAQ.md#1-installation-and-environment-configuration).

    When installing another version of `vllm-ascend`, check the repository's `requirements.txt` for the corresponding `triton-ascend` version.

=== "Atlas 300I Duo / Atlas 200I Pro"

    FLA NPU is not required for these devices.

    Atlas 300I Duo and Atlas 200I Pro do not support `triton` or `triton-ascend`. If either package is already installed in the environment, uninstall it and do not reinstall `triton-ascend`:

    ```bash
    pip uninstall -y triton triton-ascend
    ```
