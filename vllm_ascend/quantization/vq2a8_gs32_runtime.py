# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard grouped FFN registration and runtime provenance.

Importing this module does not import Torch, initialize NPU devices or load
extensions. Registration checks also work with a supplied CPU test double.
"""

import hashlib
import importlib
from pathlib import Path

OPERATOR_NAME = "_C_ascend::mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz"
OPERATOR_SCHEMA = (
    f"{OPERATOR_NAME}(Tensor x, Tensor gate_weight, Tensor gate_aux, Tensor gate_norm, "
    "Tensor down_weight, Tensor down_aux, Tensor down_norm, Tensor x_scale, Tensor counts, "
    "Tensor gate_bitmap, Tensor down_bitmap, int swiglu_variant) -> (Tensor output, Tensor intermediate_scale)"
)
EXTENSION_MODULE = "vllm_ascend.vllm_ascend_C"


def verify_registered_operator(torch_module):
    """Require the packaged schema and device/meta implementations, without launching."""
    try:
        schema = str(torch_module._C._dispatch_find_schema_or_throw(OPERATOR_NAME, "").schema())
    except RuntimeError as error:
        raise RuntimeError(
            "Grouped VQ2A8 FFN is not registered; rebuild/install vllm_ascend_C and its Ascend950 operator package."
        ) from error
    if " ".join(schema.split()) != " ".join(OPERATOR_SCHEMA.split()):
        raise RuntimeError(f"Grouped VQ2A8 operator schema mismatch: {schema}")
    for key in ("PrivateUse1", "Meta"):
        if not torch_module._C._dispatch_has_kernel_for_dispatch_key(OPERATOR_NAME, key):
            raise RuntimeError(f"Grouped VQ2A8 operator has no {key} implementation; rebuild the extension.")
    return schema


def load_grouped_operator(torch_module):
    """Load through the same custom-operator environment as other Ascend kernels."""
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    extension = importlib.import_module(EXTENSION_MODULE)
    verify_registered_operator(torch_module)
    return extension


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Empty or missing operator artifact: {path}")
    return {"path": str(path), "sha256": sha256(path)}


def runtime_artifacts(torch_module):
    """Record extension and visible OPP libraries; registration is not execution proof.

    Dynamic ACLNN libraries can be loaded later, at first execution. An empty
    OPP list means no matching library was mapped at this observation point,
    rather than claiming that an installed candidate was actually executed.
    """
    extension = load_grouped_operator(torch_module)
    maps = Path("/proc/self/maps")
    paths = set()
    if maps.is_file():
        for line in maps.read_text(encoding="utf-8").splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) != 6:
                continue
            path = Path(fields[-1])
            if (
                path.is_absolute()
                and (path.name.startswith("libcust_opapi") or path.name.startswith("libopmaster"))
                and path.is_file()
            ):
                paths.add(path.resolve())
    return {
        "extension": _artifact(extension.__file__),
        "opp": [{**_artifact(path), "source": "process_maps"} for path in sorted(paths)],
        "scope": "registered_operator_and_visible_artifacts",
    }
