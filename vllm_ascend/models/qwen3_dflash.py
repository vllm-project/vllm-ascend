# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import get_rotation_path


def _install_tp_prefetch(model: DFlashQwen3Model, limit: int) -> None:
    """Overlap a bounded read of the local MLP shard with the attention output TP path."""
    if not limit or getattr(model, "_tp_prefetch_hooks", None):
        return
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD:
        return
    if not hasattr(torch_npu, "npu_prefetch") or not hasattr(getattr(torch, "npu", None), "Stream"):
        return

    stream = None
    handles = []
    for layer in model.layers:
        proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        gate = getattr(getattr(layer, "mlp", None), "gate_up_proj", None)
        if getattr(proj, "tp_size", 1) <= 1 or not getattr(proj, "reduce_results", False):
            continue
        if not isinstance(getattr(gate, "quant_method", None), UnquantizedLinearMethod):
            continue
        weight = getattr(gate, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.device.type != "npu":
            continue
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            continue
        size = min(limit, weight.numel() * weight.element_size())
        size -= size % 512
        if not size:
            continue
        if stream is None:
            stream = torch.npu.Stream(device=weight.device)
        handles.extend(_bind_prefetch(proj, gate, stream, size))
    model._tp_prefetch_hooks = handles


def _bind_prefetch(proj, gate, stream, size):
    def start(module, inputs):
        if not inputs:
            return
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            torch_npu.npu_prefetch(gate.weight, inputs[0], size, 0)

    def join(module, inputs, output):
        if not inputs:
            return
        # Rejoin before the MLP consumes the weight, including in graph
        # capture. The reduction stays on its original execution path.
        torch.npu.current_stream().wait_stream(stream)

    return proj.register_forward_pre_hook(start), proj.register_forward_hook(join)


class AscendDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    def post_process(self, vllm_config: VllmConfig) -> None:
        """Set up optional draft TP prefetch and align shared weights for QuaRot."""
        options = getattr(vllm_config, "additional_config", None) or {}
        if (
            isinstance(self.model, DFlashQwen3Model)
            and options.get("draft_tp_prefetch_bytes")
            and not getattr(vllm_config, "lora_config", None)
        ):
            # Standalone loaders can run before Ascend configuration is initialized.
            # Only install hooks with a validated limit. Keep hook errors visible.
            try:
                config = get_ascend_config()
            except RuntimeError:
                config = None
            if config is not None:
                _install_tp_prefetch(self.model, config.draft_tp_prefetch_bytes)
        if get_rotation_path(vllm_config) is None:
            return

        fc = getattr(self.model, "fc", None)
        if fc is None:
            return
        if not isinstance(fc.quant_method, UnquantizedLinearMethod):
            raise ValueError("QuaRot alignment requires an unquantized DFlash FC.")

        align_draft_weights(self, fc, vllm_config)
