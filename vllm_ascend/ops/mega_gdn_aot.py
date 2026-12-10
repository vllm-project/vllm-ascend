# SPDX-License-Identifier: Apache-2.0
"""Register both verified Mega GDN packages before the first CANN custom call."""


def preload_mega_gdn_packages():
    from flashinfer._resources import data_root
    from flashinfer.jit.op_package import load_op_packages

    packages = sorted(p.parent for p in (data_root() / "op_packages").glob("*/op-package.json"))
    if len(packages) != 2:
        raise RuntimeError("Mega GDN requires the validated two-operator A3 wheel")
    load_op_packages(packages, target_soc="Ascend910C")
