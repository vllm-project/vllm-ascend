# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the FlashInfer Mega GDN prefill package before the first custom call."""

import json

_PREFILL_KERNEL_ID = "ascendc/attention/mega_gdn_prefill/catlass/Ascend910C"


def preload_mega_gdn_prefill_package():
    from flashinfer._resources import data_root
    from flashinfer.jit.op_package import load_op_packages

    manifests = sorted((data_root() / "op_packages").glob("*/op-package.json"))
    packages = [
        manifest.parent
        for manifest in manifests
        if json.loads(manifest.read_text())["recipe"]["kernel_id"] == _PREFILL_KERNEL_ID
    ]
    if not packages:
        raise RuntimeError("FlashInfer A3 wheel is missing the Mega GDN prefill package")
    load_op_packages(packages, target_soc="Ascend910C")
