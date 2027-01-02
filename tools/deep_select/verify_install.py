# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify the bundled DeepSelect extension through the public adapter."""

from pathlib import Path


def main() -> None:
    import torch_npu  # noqa: F401 -- initialize the extension dependencies

    import vllm_ascend
    from vllm_ascend.ops.deep_select import get_stride_requirement, load_deep_select

    package = load_deep_select()
    package_dir = Path(package.__file__).resolve().parent
    expected_dir = Path(vllm_ascend.__file__).resolve().parent / "third_party" / "deep_select"
    backend = next(package_dir.glob("deep_select_npu*.so"), None)
    if (
        package_dir != expected_dir
        or backend is None
        or not callable(package.topk)
        or not callable(package.get_stride_requirement)
    ):
        raise RuntimeError(f"Invalid bundled DeepSelect package: {package_dir}")
    if package.__version__ != "1.1.0":
        raise RuntimeError(f"Unexpected DeepSelect version: {package.__version__!r}")
    alignment = get_stride_requirement()
    if (
        not isinstance(alignment, (tuple, list))
        or len(alignment) != 2
        or not all(isinstance(value, int) and value > 0 for value in alignment)
    ):
        raise RuntimeError(f"Invalid DeepSelect stride requirement: {alignment!r}")
    print(f"Verified bundled DeepSelect at {backend} (stride requirement: {alignment})")


if __name__ == "__main__":
    main()
