# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify the bundled DeepGEMM extension and its JIT inputs after installation."""

from pathlib import Path


def main() -> None:
    import torch_npu  # noqa: F401 -- initialize the extension dependencies

    from vllm_ascend.third_party import deep_gemm as package

    package_dir = Path(package.__file__).resolve().parent
    import vllm_ascend

    expected_dir = Path(vllm_ascend.__file__).resolve().parent / "third_party" / "deep_gemm"
    extension_path = Path(package._C.__file__).resolve()
    if package_dir != expected_dir or extension_path.parent != package_dir:
        raise RuntimeError(f"Invalid bundled DeepGEMM extension: {extension_path}")

    apis = ("bf16_gemm_nt", "fp8_fp4_gemm_nt")
    for api in apis:
        if not callable(getattr(package, api, None)):
            raise RuntimeError(f"Bundled DeepGEMM extension is missing {api}: {extension_path}")
    if not callable(getattr(package._C, "set_projection_cache_only", None)):
        raise RuntimeError(f"DeepGEMM projection cache verification is unavailable: {extension_path}")
    for header in ("bf16_gemm.hpp", "fp8_gemm.hpp"):
        if not (package_dir / "include" / "deep_gemm" / header).is_file():
            raise RuntimeError(f"Missing DeepGEMM JIT header {header} in {package_dir}")
    print(f"Verified bundled DeepGEMM at {extension_path}")


if __name__ == "__main__":
    main()
