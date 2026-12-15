# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard grouped FFN registration and runtime provenance via flashinfer.

Importing this module does not import Torch, initialize NPU devices or load
extensions. Registration checks also work with a supplied CPU test double.
"""

import hashlib
import importlib
import inspect
from pathlib import Path

OPERATOR_NAME = "flashinfer::mixed_quant_group_matmul_activation_quant_down"
OPERATOR_SCHEMA = (
    f"{OPERATOR_NAME}(Tensor x, Tensor gate_up_weight, Tensor gate_up_weight_scale, "
    "Tensor down_weight, Tensor down_weight_scale, Tensor x_scale, Tensor group_list, "
    "Tensor is_gate_up_weight_w4, Tensor is_down_weight_w4, Tensor? gate_up_weight_table=None, "
    'Tensor? down_weight_table=None, str activation_type="swiglu", int group_list_type=1, '
    "*, str? backend=None, str? kernel_id=None) -> Tensor"
)
EXTENSION_MODULE = "flashinfer.aclnn._ops"
FLASHINFER_KERNEL_ID = "ascendc/gemm/mixed_quant_group_matmul_activation_quant_down/native/Ascend950"


def _resolve_flashinfer_runner():
    # Temporary compatibility boundary: replace private registry/runner probing
    # with FlashInfer's public eager/package-loading API when it is available.
    # Discovery does not execute the grouped operator; incompatible metadata can
    # safely fall back to torch.ops. Actual operator calls are never caught here.
    try:
        from flashinfer.runtime.registry import get_global_registry

        descriptor = get_global_registry().get(FLASHINFER_KERNEL_ID)
        resolve = getattr(getattr(descriptor, "runner", None), "resolve", None)
        return resolve() if callable(resolve) else None
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return None


def _eager_activate_flashinfer_package(torch_module) -> None:
    """Load the flashinfer AOT op-package before CANN freezes its OPP registry.

    On Ascend 950, executing vllm-ascend's own custom ops (e.g. add_rms_norm_bias)
    initializes CANN's global nnopbase OPP registry. If flashinfer defers its
    first load_op_packages() / dlopen until the first MoE layer, CANN fails with
    EZ1009. Eagerly resolving the AOT runner during operator loading ensures
    flashinfer's vendor path and libcust_opapi.so are active before profile_run.
    """
    npu = getattr(torch_module, "npu", None)
    is_available = getattr(npu, "is_available", None)
    if not callable(is_available) or not is_available():
        return
    _resolve_flashinfer_runner()


def _normalize_schema(schema: str) -> str:
    return " ".join(schema.replace("'", '"').split())


def verify_registered_operator(torch_module):
    """Require the packaged flashinfer schema and device/meta implementations, without launching."""
    try:
        schema = str(torch_module._C._dispatch_find_schema_or_throw(OPERATOR_NAME, "").schema())
    except RuntimeError as error:
        raise RuntimeError(
            f"{OPERATOR_NAME} is not registered. Install the Ascend 950 AOT build from "
            "https://gitcode.com/Ascend/flashinfer-ascend/pull/32 and check flashinfer.aclnn._ops.ensure_registered()."
        ) from error
    if _normalize_schema(schema) != _normalize_schema(OPERATOR_SCHEMA):
        raise RuntimeError(f"Grouped W2A8 operator schema mismatch: {schema}")
    for key in ("PrivateUse1", "Meta"):
        if not torch_module._C._dispatch_has_kernel_for_dispatch_key(OPERATOR_NAME, key):
            raise RuntimeError(f"Grouped W2A8 operator has no {key} implementation; reinstall flashinfer.")
    return schema


def load_grouped_operator(torch_module):
    """Register and verify the flashinfer Ascend950 grouped W2A8 FFN operator."""
    try:
        ops_module = importlib.import_module(EXTENSION_MODULE)
    except ImportError as error:
        raise RuntimeError(
            f"Cannot import {EXTENSION_MODULE}. W2A8 requires a FlashInfer Ascend 950 AOT build "
            "with the grouped FFN from https://gitcode.com/Ascend/flashinfer-ascend/pull/32."
        ) from error
    ensure_registered = getattr(ops_module, "ensure_registered", None)
    if callable(ensure_registered):
        ensure_registered()
    verify_registered_operator(torch_module)
    _eager_activate_flashinfer_package(torch_module)
    return ops_module


class GroupedFFNRuntime:
    """Execute the public grouped FFN contract, with an optional eager adapter.

    All FlashInfer private APIs stay inside this compatibility boundary. Graph
    execution always uses torch.ops so compilation captures the registered node.
    """

    # CANN's nnopbase registry is process-wide. Workers construct their resident
    # expert layers serially during weight loading, before requests are served.
    _nnopbase_primed = False

    def __init__(self, torch_module, device, *, graph_enabled=False):
        self.torch = torch_module
        self.device = device
        self.graph_enabled = graph_enabled
        self._native_runner = None
        self._validate_attributes = None
        self._native_scalars = {}
        with self.torch.npu.device(device):
            load_grouped_operator(self.torch)
        namespace, op_name = OPERATOR_NAME.split("::", 1)
        self.operator = getattr(getattr(self.torch.ops, namespace), op_name)
        primed = self._prime_nnopbase_once()
        # If the private priming contract is unavailable, let the public operator
        # own package initialization and dispatch as well as execution.
        if not graph_enabled and primed:
            runner = _resolve_flashinfer_runner()
            try:
                native_runner = getattr(runner, "_native_runner", None)
                validate_attributes = getattr(getattr(runner, "recipe", None), "validate_attributes", None)
            except (AttributeError, KeyError, TypeError, ValueError):
                return
            if callable(native_runner) and callable(validate_attributes):
                self._native_runner = native_runner
                self._validate_attributes = validate_attributes

    def _prime_nnopbase_once(self):
        """Prime CANN before other custom ops freeze nnopbase (CANN 9.3 EZ1009)."""
        if GroupedFFNRuntime._nnopbase_primed:
            return True
        # FlashInfer does not yet expose a public package-priming API. Keep this
        # optional sample dependency here until that API can replace it. A
        # missing/changed sample must not disable the registered public operator.
        try:
            import torch_npu
            from flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down import cases

            sample = getattr(cases, "sample", None)
            if not callable(sample):
                return False
            with self.torch.npu.device(self.device):
                args, options, _ = sample(self.torch, torch_npu, route="mixed", activation_type="swiglu")
            inspect.signature(self.__call__).bind(*args, **options)
        except (ImportError, AttributeError, KeyError, TypeError, ValueError):
            return False
        # Never catch device execution errors or mark a failed priming as done.
        with self.torch.npu.device(self.device):
            self.operator(*args, **options)
        GroupedFFNRuntime._nnopbase_primed = True
        return True

    def __call__(
        self,
        x,
        gate_up_weight,
        gate_up_weight_scale,
        down_weight,
        down_weight_scale,
        x_scale,
        group_list,
        is_gate_up_weight_w4,
        is_down_weight_w4,
        gate_up_weight_table=None,
        down_weight_table=None,
        activation_type="swiglu",
        group_list_type=1,
        *,
        backend=None,
        kernel_id=None,
    ):
        scalars = None
        if not self.graph_enabled and backend is None and kernel_id is None and self._native_runner is not None:
            attributes_key = (activation_type, group_list_type)
            scalars = self._native_scalars.get(attributes_key)
            if scalars is None:
                try:
                    scalars = self._validate_attributes(
                        {"activation_type": activation_type, "group_list_type": group_list_type}
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    # Private recipe parsing may change independently of the
                    # public operator. Disable this optional path for the layer.
                    self._native_runner = None
                else:
                    if scalars is None:
                        self._native_runner = None
                    else:
                        self._native_scalars[attributes_key] = scalars
        if scalars is not None:
            output = self.torch.empty(
                (x.shape[0], down_weight_scale.shape[1]), dtype=self.torch.bfloat16, device=x.device
            )
            # Allocation and native execution failures must propagate. Retrying
            # through torch.ops could enqueue the same work twice after a fault.
            self._native_runner(
                (
                    x,
                    gate_up_weight,
                    gate_up_weight_table,
                    gate_up_weight_scale,
                    down_weight,
                    down_weight_table,
                    down_weight_scale,
                    x_scale,
                    group_list,
                    is_gate_up_weight_w4,
                    is_down_weight_w4,
                    output,
                ),
                scalars,
            )
            return output
        return self.operator(
            x,
            gate_up_weight,
            gate_up_weight_scale,
            down_weight,
            down_weight_scale,
            x_scale,
            group_list,
            is_gate_up_weight_w4,
            is_down_weight_w4,
            gate_up_weight_table=gate_up_weight_table,
            down_weight_table=down_weight_table,
            activation_type=activation_type,
            group_list_type=group_list_type,
            backend=backend,
            kernel_id=kernel_id,
        )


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
    """Record flashinfer registration module and visible OPP libraries.

    Dynamic ACLNN libraries can be loaded later, at first execution. An empty
    OPP list means no matching library was mapped at this observation point,
    rather than claiming that an installed candidate was actually executed.
    """
    ops_module = load_grouped_operator(torch_module)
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
                and (
                    path.name.startswith("libcust_opapi")
                    or path.name.startswith("libopmaster")
                    or "flashinfer" in str(path)
                )
                and path.is_file()
            ):
                paths.add(path.resolve())
    return {
        "extension": _artifact(ops_module.__file__),
        "opp": [{**_artifact(path), "source": "process_maps"} for path in sorted(paths)],
        "scope": "registered_operator_and_visible_artifacts",
    }
