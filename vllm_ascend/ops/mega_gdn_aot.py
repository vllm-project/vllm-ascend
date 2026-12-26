# SPDX-License-Identifier: Apache-2.0
"""Register both verified Mega GDN packages before the first CANN custom call."""

import json


def preload_mega_gdn_packages():
    from flashinfer._resources import data_root
    from flashinfer.jit.op_package import load_op_packages

    packages = sorted(p.parent for p in (data_root() / "op_packages").glob("*/op-package.json"))
    required = {
        "ascendc/attention/mega_gdn_prefill/catlass/Ascend910C",
        "ascendc/attention/mega_gdn_decode/catlass/op_package/Ascend910C",
    }
    keys = {json.loads((p / "op-package.json").read_text())["recipe"]["kernel_id"] for p in packages}
    if missing := required - keys:
        raise RuntimeError(f"FlashInfer A3 wheel is missing Mega GDN packages: {sorted(missing)}")
    load_op_packages(packages, target_soc="Ascend910C")
