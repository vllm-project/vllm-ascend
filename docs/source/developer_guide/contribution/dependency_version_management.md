# Dependency Version Management

This page lists the pinned dependency stack of vLLM Ascend that changes most
often: which files to update when a version changes, and where each component
is installed from. The example versions below follow the pins on the development branch.

## Pinned dependency stack

| Component | Example version | Files to update | Installed from |
|---|---|---|---|
| torch | 2.13.0+cpu | `requirements.txt`<br>`pyproject.toml` `[build-system]`<br>`CMakeLists.txt` | PyTorch CPU index <https://download.pytorch.org/whl/cpu/> |
| torch-npu | 2.13.0.post1+dev20261216 | `requirements.txt`<br>`pyproject.toml` `[build-system]` | Ascend mirror (nightly) <https://repo.huaweicloud.com/ascend/repos/pypi/nightly> |
| torchvision / torchaudio | 0.28.0 / 2.11.0 | `requirements.txt` | PyTorch CPU index (images), PyPI (CI) |
| triton-ascend | 3.6.0+dev20261215 | `requirements.txt`<br>`pyproject.toml` `[build-system]`<br>`.github/workflows/_selected_tests.yaml`<br>`.github/workflows/schedule_main2main.yaml` | Ascend mirror (nightly) <https://repo.huaweicloud.com/ascend/repos/pypi/nightly> |
| memfabric-hybrid / memcache-hybrid | 1.5.0.dev20261213 | `requirements.txt`<br>`pyproject.toml` `[build-system]` | Ascend mirror (nightly) <https://repo.huaweicloud.com/ascend/repos/pypi/nightly> |
| mindie-motor-coord | 3.3.0.dev20261207 | `requirements.txt`<br>`pyproject.toml` `[build-system]` | Ascend mirror (nightly) <https://repo.huaweicloud.com/ascend/repos/pypi/nightly> |
| flash-linear-attention-npu (FLA) | 26.11.0.dev20261210 | Image build —<br>`Dockerfile`<br>`Dockerfile.openEuler`<br>`Dockerfile.a3`<br>`Dockerfile.a3.openEuler`<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler`<br>PR —<br>`.github/workflows/_selected_tests.yaml`<br>`_selected_tests_upstream.yaml`<br>`schedule_e2e_upstream_test.yaml`<br>main2main —<br>`.github/workflows/schedule_main2main.yaml` | Ascend mirror (nightly) <https://repo.huaweicloud.com/ascend/repos/pypi/nightly>; the nightly build is published as `26.11.0.dev20261210+<commit>` for both x86_64 and aarch64; pin with `==26.11.0.dev20261210` (PEP 440 ignores the local version; `===` would require the full `+<commit>` string), and pip selects the matching wheel |
| flashinfer-ascend-a2, flashinfer-ascend-a3 | 0.1.0.dev0 | `ARG FLASHINFER_ASCEND_VERSION` in `Dockerfile`, `Dockerfile.openEuler`, `Dockerfile.a3`, `Dockerfile.a3.openEuler`<br>`.github/workflows/_selected_tests.yaml`, `_selected_tests_upstream.yaml`, `schedule_e2e_upstream_test.yaml`, `schedule_main2main.yaml` | Ascend nightly index <https://repo.huaweicloud.com/ascend/repos/pypi/nightly> (Linux aarch64 and x86_64 wheels) |
| flash_attn_npu | 0.6.0.post2 | Image build —<br>`Dockerfile`<br>`Dockerfile.openEuler`<br>`Dockerfile.a3`<br>`Dockerfile.a3.openEuler`<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler` | PyPI <https://pypi.org/simple/> (sdist only) |
| mooncake-transfer-engine-npu | 0.3.14.post1 | Image build —<br>`Dockerfile`<br>`Dockerfile.openEuler`<br>`Dockerfile.a3`<br>`Dockerfile.a3.openEuler`<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler`<br>PR / main2main —<br>`.github/workflows/_selected_tests.yaml`<br>`.github/workflows/schedule_main2main.yaml` | Ascend mirror (nightly) <https://repo.huaweicloud.com/ascend/repos/pypi/nightly> only; `manylinux_2_35` wheels, never in `requirements.txt` |
| cannbotdsl / cannbot-arena-net-ops | 0.6.0+g91e7c8f / 0.1.0 | Image build —<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler` | Ascend mirror (stable) <https://repo.huaweicloud.com/ascend/repos/pypi>, aarch64 only |
| tilelang | 0.1.15 | Image build —<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler`<br>PR —<br>`.github/workflows/_selected_tests.yaml` | PyPI <https://pypi.org/simple/> (wheels only, aarch64 and x86_64, with bundled TVM); installed in 950PR&950DT Products images and selected-test jobs |
| apache-tvm-ffi | 0.1.12 | Image build —<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler`<br>PR —<br>`.github/workflows/_selected_tests.yaml` | PyPI <https://pypi.org/simple/> (wheels only, aarch64 and x86_64); installed alongside `tilelang` on 950PR&950DT Products |
| CANN | 9.2.1 | Image build — `FROM` tag of:<br>`Dockerfile`<br>`Dockerfile.openEuler`<br>`Dockerfile.310p`<br>`Dockerfile.310p.openEuler`<br>`Dockerfile.a3`<br>`Dockerfile.a3.openEuler`<br>`Dockerfile.a5`<br>`Dockerfile.a5.openEuler`<br>PR —<br>`mkdocs.yml` | `quay.io/ascend/cann` |

By default, update all files listed for a component.

## Example: changing a version

Every version pin each file contains, so a version change is one pass per
file. The `-` lines use the example versions from the table; replace
`<new-version>` with the target version.

### `requirements.txt`

```diff
-torch==2.13.0+cpu
-torch-npu==2.13.0.post1+dev20261216
-torchvision==0.28.0
-torchaudio==2.11.0
-triton-ascend===3.6.0+dev20261215
-memfabric-hybrid===1.5.0.dev20261213
-memcache-hybrid===1.5.0.dev20261213
+torch==<new-version>
+torch-npu==<new-version>
+torchvision==<compatible-torchvision-version>
+torchaudio==<compatible-torchaudio-version>
+triton-ascend===<new-version>
+memfabric-hybrid===<new-version>
+memcache-hybrid===<new-version>
```

### `pyproject.toml` `[build-system]`

```diff
-    "torch-npu==2.13.0.post1+dev20261216",
-    "torch==2.13.0+cpu",
-    "memfabric-hybrid===1.5.0.dev20261213",
-    "memcache-hybrid===1.5.0.dev20261213",
-    "triton-ascend===3.6.0+dev20261215"
+    "torch-npu==<new-version>",
+    "torch==<new-version>",
+    "memfabric-hybrid===<new-version>",
+    "memcache-hybrid===<new-version>",
+    "triton-ascend===<new-version>"
```

### `CMakeLists.txt`

Update `TORCH_REQUIRED_VERSION` to match the PyTorch pin in `requirements.txt`.

### `Dockerfile`, `Dockerfile.openEuler`, `Dockerfile.a3`, `Dockerfile.a3.openEuler`

```diff
-FROM quay.io/ascend/cann:9.2.1-910b-ubuntu22.04-py3.12
-FROM quay.io/ascend/cann:9.2.1-910b-openeuler24.03-py3.12
-FROM quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12
-FROM quay.io/ascend/cann:9.2.1-a3-openeuler24.03-py3.12
+FROM quay.io/ascend/cann:<new-version>-910b-ubuntu22.04-py3.12
+FROM quay.io/ascend/cann:<new-version>-910b-openeuler24.03-py3.12
+FROM quay.io/ascend/cann:<new-version>-a3-ubuntu22.04-py3.12
+FROM quay.io/ascend/cann:<new-version>-a3-openeuler24.03-py3.12
...
-ARG FLA_VERSION="26.10.0+feature"
-ARG FLASH_ATTN_NPU_VERSION="0.6.0.post2"
-ARG MOONCAKE_VERSION="0.3.14.post1"
+ARG FLA_VERSION="<new-version>"
+ARG FLASH_ATTN_NPU_VERSION="<new-version>"
+ARG MOONCAKE_VERSION="<new-version>"
```

### `Dockerfile.a5`, `Dockerfile.a5.openEuler`

```diff
-FROM quay.io/ascend/cann:9.2.1-950-ubuntu22.04-py3.12
-FROM quay.io/ascend/cann:9.2.1-950-openeuler24.03-py3.12
+FROM quay.io/ascend/cann:<new-version>-950-ubuntu22.04-py3.12
+FROM quay.io/ascend/cann:<new-version>-950-openeuler24.03-py3.12
...
-ARG FLA_VERSION="26.10.0+feature"
+ARG FLA_VERSION="<new-version>"
...
-ARG FLASH_ATTN_NPU_VERSION="0.6.0.post2"
+ARG FLASH_ATTN_NPU_VERSION="<new-version>"
...
-python3 -m pip install "mooncake-transfer-engine-npu===0.3.14.post1" && \
+python3 -m pip install "mooncake-transfer-engine-npu===<new-version>" && \
...
-python3 -m pip install "cannbotdsl===0.6.0+g91e7c8f" "cannbot-arena-net-ops===0.1.0" && \
+python3 -m pip install "cannbotdsl===<new-version>" "cannbot-arena-net-ops===<new-version>" && \
...
-tilelang_packages=('tilelang==0.1.15' 'apache-tvm-ffi==0.1.12') && \
+tilelang_packages=('tilelang==<new-version>' 'apache-tvm-ffi==<new-version>') && \
```

### `Dockerfile.310p`, `Dockerfile.310p.openEuler`

```diff
-FROM quay.io/ascend/cann:9.2.1-310p-ubuntu22.04-py3.12
-FROM quay.io/ascend/cann:9.2.1-310p-openeuler24.03-py3.12
+FROM quay.io/ascend/cann:<new-version>-310p-ubuntu22.04-py3.12
+FROM quay.io/ascend/cann:<new-version>-310p-openeuler24.03-py3.12
```

### `.github/workflows/_selected_tests.yaml`

```diff
-uv pip install 'mooncake-transfer-engine-npu===0.3.14.post1'
-uv pip install --force-reinstall --no-deps 'triton-ascend===3.6.0+dev20261215'
-uv pip install --no-deps "flash-linear-attention-npu-${NPU_TYPE}===26.10.0+feature"
-uv pip install --no-deps flash-linear-attention-npu-a3===26.10.0+feature
+uv pip install 'mooncake-transfer-engine-npu===<new-version>'
+uv pip install --force-reinstall --no-deps 'triton-ascend===<new-version>'
+uv pip install --no-deps "flash-linear-attention-npu-${NPU_TYPE}===<new-version>"
+uv pip install --no-deps flash-linear-attention-npu-a3===<new-version>
...
-  'tilelang==0.1.15'
-  'apache-tvm-ffi==0.1.12'
+  'tilelang==<new-version>'
+  'apache-tvm-ffi==<new-version>'
```

### `.github/workflows/schedule_main2main.yaml`

```diff
-uv pip install 'mooncake-transfer-engine-npu===0.3.14.post1'
-uv pip install --force-reinstall --no-deps 'triton-ascend===3.6.0+dev20261215'
-uv pip install --no-deps flash-linear-attention-npu-a3===26.10.0+feature
+uv pip install 'mooncake-transfer-engine-npu===<new-version>'
+uv pip install --force-reinstall --no-deps 'triton-ascend===<new-version>'
+uv pip install --no-deps flash-linear-attention-npu-a3===<new-version>
```

### `mkdocs.yml`

Update `release_pytorch_version` and `release_torch_npu_version` in `mkdocs.yml` when the installation guide switches to a release validated with the new versions.

```diff
-  release_cann_version: "9.2.1"
-  cann_image_tag: 9.2.1-910b-ubuntu22.04-py3.12
-  main_cann_version: "9.2.1"
+  release_cann_version: "<new-version>"
+  cann_image_tag: <new-version>-910b-ubuntu22.04-py3.12
+  main_cann_version: "<new-version>"
```
