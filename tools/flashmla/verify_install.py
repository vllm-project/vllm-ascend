# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Verify that the bundled FlashMLA extension loads and registers every Ascend operator."""

import torch_npu  # noqa: F401 -- initialize the NPU runtime before the extension is loaded

from vllm_ascend.third_party import flashmla


def main() -> None:
    if not flashmla.AVAILABLE:
        raise RuntimeError(f"FlashMLA is unavailable: {flashmla.UNAVAILABLE_REASON}")
    print(f"Verified FlashMLA extension at {flashmla.LIBRARY_PATH}")
    for name in flashmla.OPERATOR_NAMES:
        print(f"  flash_mla::{name}")


if __name__ == "__main__":
    main()
