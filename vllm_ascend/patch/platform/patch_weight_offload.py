from contextlib import contextmanager

import torch

try:
    from vllm.model_executor.offloader import uva as upstream_uva_offloader
except ImportError:
    upstream_uva_offloader = None

_OFFLOAD_NPU_FORMAT_ATTR = "_vllm_ascend_cpu_offload_npu_format"


def _supports_weight_uva_offload() -> bool:
    # Pinned host memory does not guarantee an NPU UVA mapping.
    return False


def _internal_npu_format(tensor: torch.Tensor) -> int | None:
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "npu":
        return None
    import torch_npu

    from vllm_ascend.utils import is_internal_npu_format

    # A failed format query must not silently discard a required layout.
    if is_internal_npu_format(tensor):
        return int(torch_npu.get_npu_format(tensor))
    return None


def _stage_tensor_with_npu_format(module, name: str, value: torch.Tensor) -> torch.Tensor:
    """Restore the accelerator-internal layout lost during the CPU round trip."""
    try:
        parameter = module.get_parameter(name)
    except AttributeError:
        return value
    fmt = getattr(parameter, _OFFLOAD_NPU_FORMAT_ATTR, None)
    if fmt is None:
        return value
    import torch_npu

    return torch_npu.npu_format_cast(value, fmt)


def _patch_device_loading_context() -> None:
    try:
        from vllm.model_executor.model_loader import utils as loader_utils
    except Exception:
        return
    original = getattr(loader_utils, "device_loading_context", None)
    if original is None or getattr(original, "_vllm_ascend_wrapped", False):
        return

    @contextmanager
    def _device_loading_context(module, target_device):
        cpu_params: set[str] = set()
        if target_device is not None and target_device.type != "cpu":
            cpu_params = {name for name, parameter in module.named_parameters() if parameter.device.type == "cpu"}
        with original(module, target_device) as loaded_module:
            try:
                yield loaded_module
            finally:
                # Runs after quant post-processing moves weights to the accelerator,
                # but before the original context copies them back to CPU.
                for name in cpu_params:
                    try:
                        parameter = loaded_module.get_parameter(name)
                    except AttributeError:
                        continue
                    fmt = _internal_npu_format(parameter.data)
                    if fmt is not None:
                        setattr(parameter, _OFFLOAD_NPU_FORMAT_ATTR, fmt)
                    elif hasattr(parameter, _OFFLOAD_NPU_FORMAT_ATTR):
                        delattr(parameter, _OFFLOAD_NPU_FORMAT_ATTR)

    _device_loading_context._vllm_ascend_wrapped = True
    loader_utils.device_loading_context = _device_loading_context
    try:
        from vllm.model_executor.model_loader import base_loader

        if getattr(base_loader, "device_loading_context", None) is original:
            base_loader.device_loading_context = _device_loading_context
    except Exception:
        pass


def _stage_parameter_restorations(module, parameters, target_device):
    restored = None
    for name, value in parameters.items():
        if not isinstance(value, torch.Tensor) or value.device.type != "npu":
            continue
        staged = _stage_tensor_with_npu_format(module, name, value)
        if staged is not value:
            if restored is None:
                restored = dict(parameters)
            restored[name] = staged
    if target_device is not None:
        # state_dict() omits non-persistent buffers such as derived norm/gate
        # constants; stage their CPU copies for the forward.
        for name, buffer in module.named_buffers():
            if name in parameters or not isinstance(buffer, torch.Tensor):
                continue
            if buffer.device.type != "cpu":
                continue
            if restored is None:
                restored = dict(parameters)
            restored[name] = buffer.to(device=target_device, non_blocking=buffer.is_pinned())
    return parameters if restored is None else restored


def _patch_explicit_copy_functional_call() -> None:
    if upstream_uva_offloader is None:
        return
    original_functional_call = getattr(upstream_uva_offloader, "functional_call", None)
    if original_functional_call is None or getattr(original_functional_call, "_vllm_ascend_wrapped", False):
        return

    def _functional_call(module, parameters, *args, **kwargs):
        if parameters:
            target_device = next(
                (
                    value.device
                    for value in parameters.values()
                    if isinstance(value, torch.Tensor) and value.device.type == "npu"
                ),
                None,
            )
            parameters = _stage_parameter_restorations(module, parameters, target_device)
        return original_functional_call(module, parameters, *args, **kwargs)

    _functional_call._vllm_ascend_wrapped = True
    upstream_uva_offloader.functional_call = _functional_call


if upstream_uva_offloader is not None:
    upstream_uva_offloader.is_uva_available = _supports_weight_uva_offload
    _patch_device_loading_context()
    _patch_explicit_copy_functional_call()
