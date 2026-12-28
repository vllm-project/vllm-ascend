# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 V expansion and MXFP8 output projection on Ascend 950."""

from functools import lru_cache

import torch
from vllm.logger import logger

from vllm_ascend.models.glm54.flashinfer import can_capture
from vllm_ascend.models.glm54.qli_prolog import _nd


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from flashinfer.glm_v5 import atten_epilogue
        from flashinfer.operators.models.glm_v5.atten_epilogue.operator import pack_wo_nz
    except ImportError:
        logger.warning_once("FlashInfer lacks glm_v5.atten_epilogue. Keeping separate V and O projections.")
        return None
    return atten_epilogue, pack_wo_nz


def _eligible(owner):
    from vllm_ascend.ops.linear import AscendRowParallelLinear
    from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod

    proj = owner.o_proj
    scheme = owner._get_layer_quant_method(proj)
    return (
        owner.tp_size == 1
        and owner.g_proj is None
        and owner.vllm_config.lora_config is None
        and not owner.rl_weight_update_enabled
        and (owner._parallel_o_proj is None or not owner._parallel_o_proj.enabled)
        and type(proj) is AscendRowParallelLinear
        and proj.tp_size == 1
        and proj.input_is_parallel
        and proj.custom_op is None
        and proj.bias is None
        and proj.out_dtype is None
        and not getattr(proj, "_forward_hooks", None)
        and not getattr(proj, "_forward_pre_hooks", None)
        and "forward" not in vars(proj)
        and isinstance(scheme, AscendW8A8MXFP8DynamicLinearMethod)
        and scheme.group_size == 32
        and scheme.dynamic_mx_quant_scale_alg == 0
        and owner.W_UV.shape == (64, 512, 256)
        and owner.W_UV.dtype == torch.bfloat16
        and proj.weight.dtype == torch.float8_e4m3fn
        and proj.weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
    )


def prepare_epilogue(owner):
    """Prepare only after linear weight loading, before allocating the KV pool."""
    if not _eligible(owner):
        return None
    kernel = _load_kernel()
    if kernel is None:
        return None
    op, pack = kernel
    uv = _nd(owner.W_UV).contiguous()
    packed = _pack_weights(owner.o_proj, pack)
    if packed is None:
        return None
    return AttentionEpilogue(op, uv, *packed)


def _pack_weights(proj, pack):
    # MXFP8Linear transposed the checkpoint to [K,N] and paired the E8M0
    # bytes as [K/64,N,2]. The public packer expects the logical [N,K] order.
    if proj.weight.shape != (16384, 6144) or proj.weight_scale.shape != (256, 6144, 2):
        return None
    weight = _nd(proj.weight)
    scales = proj.weight_scale.detach().transpose(0, 1).contiguous()
    return pack(weight.t(), scales)


class AttentionEpilogue:
    """Own the packed tensors for the lifetime of the layer and its graphs."""

    def __init__(self, op, uv, nz, scales):
        self.op = op
        self.uv = uv
        self.nz = nz
        self.scales = scales
        self.capture_safe = can_capture("glm_v5/atten_epilogue")
        self.warm_rows: set[int] = set()

    def try_project(self, latent, output):
        rows = output.shape[0]
        if (
            rows == 0
            or output.shape != (rows, 6144)
            or latent.shape not in ((rows, 64, 512), (rows, 64 * 512))
            or latent.dtype != torch.bfloat16
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
            or latent.device != self.uv.device
            or output.device != self.uv.device
        ):
            return False
        capturing = torch.npu.is_current_stream_capturing()
        if capturing and (not self.capture_safe or rows not in self.warm_rows):
            return False
        # A launch failure must propagate. Retrying could overwrite a partially
        # written output or capture a second projection in the same graph.
        self.op(latent.reshape(rows, 64, 512), self.uv, self.nz, self.scales, out=output, backend="catlass_dsl")
        if capturing:
            logger.info_once("GLM-5.4 Attention Epilogue recorded in ACL graph")
        elif rows not in self.warm_rows:
            self.warm_rows.add(rows)
            logger.info_once("GLM-5.4 FlashInfer CATLASS Attention Epilogue (glm_v5.atten_epilogue)")
        return True
