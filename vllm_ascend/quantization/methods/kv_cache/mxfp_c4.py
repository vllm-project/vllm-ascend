# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed C4 cache for ModelSlim QKV Hadamard and folded-V checkpoints."""

import hashlib
from copy import deepcopy

import regex as re
import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op

from .mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod

C4_QUANT_TYPE = "QK_MXFP4_DYNAMIC_V_MXFP4_PER_CHANNEL"
C4_HEAD_SIZE = 256
C4_SCALE_GROUP_SIZE = 32
C4_SCALE_ALGORITHM = 2
C4_QUANT_MAX = 7.25
C4_QUANT_SCHEMA = 2


def _validate_mxfp4_mtp(speculative) -> None:
    if speculative is None:
        return
    # Upstream normalizes the legacy qwen3_5_mtp method to mtp.
    draft_config = getattr(speculative, "draft_model_config", None)
    draft_hf_config = getattr(draft_config, "hf_config", None)
    if speculative.method not in ("mtp", "qwen3_5_mtp") or (
        getattr(draft_hf_config, "model_type", None) != "qwen3_5_mtp"
    ):
        raise NotImplementedError("ModelSlim C4 supports Qwen3.5/3.6 native MTP only")
    if speculative.kv_cache_dtype not in ("auto", "bfloat16", "mxfp8", "mxfp4"):
        raise ValueError("ModelSlim C4 MTP requires speculative_config.kv_cache_dtype=auto, bfloat16, mxfp8 or mxfp4")


def validate_c4_config(config: dict) -> dict:
    """Accept the exported version-1 contract without silently changing it."""
    matrix_sha256 = config.get("matrix_sha256")
    if not isinstance(matrix_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", matrix_sha256) is None:
        raise ValueError("C4 checkpoint matrix_sha256 must be a lowercase SHA256 hex digest")

    expected = {
        "version": 1,
        "mode": "qkv",
        "head_dim": C4_HEAD_SIZE,
        "seed": 0,
        "recipe": "turboquant_default_signed_hadamard_v1",
        "matrix_sha256": matrix_sha256,
        "placement": "post_rope_before_cache",
        "inverse_placement": "before_output_gate",
        "compute_dtype": "float32",
        "output_dtype": "bfloat16",
        "quant_schema": C4_QUANT_SCHEMA,
        "calibration_attention": "bf16_eager_after_qkv_quant_dequant",
        "p_quantization_simulated": False,
        "propagation": "recompute_after_qkv_quantization",
        "scope": "target_full_attention_only",
        "q": {
            "dtype": "mxfp4",
            "block_size": C4_SCALE_GROUP_SIZE,
            "scale_alg": C4_SCALE_ALGORITHM,
            "dst_type_max": C4_QUANT_MAX,
        },
        "k": {
            "dtype": "mxfp4",
            "block_size": C4_SCALE_GROUP_SIZE,
            "scale_alg": C4_SCALE_ALGORITHM,
            "dst_type_max": C4_QUANT_MAX,
        },
        "v": {
            "dtype": "mxfp4",
            "scope": "per_head_channel",
            "calibration": "static",
            "exponent": "floor(log2(amax*8/7.25+9.6e-7))-2",
            "statistics_dtype": "float32",
            "round_mode": "rint",
        },
    }
    if config != expected:
        raise ValueError("Unsupported ModelSlim C4 configuration; Q/K C7.25, QKV Hadamard and schema2 are required")
    return deepcopy(config)


def _c4_scale_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if loaded_weight.dtype != torch.uint8 or not loaded_weight.numel() or loaded_weight.numel() % C4_HEAD_SIZE:
        raise ValueError("C4 V scale must contain uint8 E8M0 bytes for complete 256-channel heads")
    if not param.numel() or param.numel() % C4_HEAD_SIZE:
        raise ValueError("C4 V scale destination must contain complete 256-channel heads")
    values = loaded_weight.detach().cpu()
    if ((values == 0) | (values == 255)).any():
        raise ValueError("C4 V scales must be finite with finite reciprocals")
    scales = loaded_weight.reshape(-1, C4_HEAD_SIZE)
    local_heads = param.numel() // C4_HEAD_SIZE
    if scales.size(0) != local_heads:
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        global_heads = scales.size(0)
        if max(global_heads, tp_size) % min(global_heads, tp_size):
            raise ValueError(f"C4 V scale has {global_heads} heads incompatible with TP={tp_size}")
        if local_heads != max(1, global_heads // tp_size):
            raise ValueError(f"C4 V scale rank expects {local_heads} heads for {global_heads} heads at TP={tp_size}")
        replicas = max(1, tp_size // global_heads)
        scales = scales.narrow(0, (tp_rank // replicas) * local_heads, local_heads)
    param.data.copy_(scales.view_as(param))


def _c4_rotation_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if loaded_weight.dtype != torch.float32 or tuple(loaded_weight.shape) != tuple(param.shape):
        raise ValueError("C4 rotation must be an FP32 [head_dim, head_dim] matrix")
    param.data.copy_(loaded_weight)


class AscendC4MXFPKVCacheAttentionMethod(AscendC8MXFPKVCacheAttentionMethod):
    def __init__(self, quant_description, prefix, *, v4_checkpoint: bool = False, unrotated_mtp: bool = False):
        super().__init__(quant_description, prefix)
        parent = prefix.removesuffix(".attn")
        self.unrotated_mtp = unrotated_mtp
        self.c4_config = (
            None if v4_checkpoint or unrotated_mtp else validate_c4_config(quant_description[parent + ".c4_config"])
        )
        self.v_rotation_folded = v4_checkpoint and parent + ".v_rot" not in quant_description

    def create_weights(self, layer):
        from vllm_ascend.attention.attention_c4_mxfp import (
            AscendC4MXFPAttentionBackend,
            AscendC4MXFPAttentionBackendImpl,
        )

        super().create_weights(layer)
        layer.kv_cache_torch_dtype = torch.uint8
        layer.attn_backend = AscendC4MXFPAttentionBackend
        layer.impl.__class__ = AscendC4MXFPAttentionBackendImpl
        config = get_current_vllm_config()
        _validate_mxfp4_mtp(config.speculative_config)
        if config.cache_config.cache_dtype != "mxfp4" or config.kv_transfer_config is not None:
            raise ValueError("ModelSlim C4 requires --kv-cache-dtype mxfp4 and local KV cache")
        if (
            layer.head_size != C4_HEAD_SIZE
            or layer.head_size_v != C4_HEAD_SIZE
            or config.model_config.dtype != torch.bfloat16
        ):
            raise ValueError("ModelSlim C4 version 1 requires BF16 attention with D=Dv=256")
        layer.impl.q_quant_options = {
            "block_size": C4_SCALE_GROUP_SIZE,
            "scale_alg": C4_SCALE_ALGORITHM,
            "dst_type_max": C4_QUANT_MAX,
        }
        layer.impl.k_quant_max = C4_QUANT_MAX
        layer.impl.qfa_quant_schema = C4_QUANT_SCHEMA
        if self.unrotated_mtp:
            # E8M0 byte 127 encodes 1. Only the draft may omit checkpoint rotations.
            layer._mxfp_unrotated_mtp = True
            return
        layer.v_cache_scale.data.fill_(255)  # Missing checkpoint scales must fail, never default to 1.
        layer.v_cache_scale.weight_loader = _c4_scale_loader
        layer._mxfp_v_rotation_folded = self.v_rotation_folded
        rotation_names = ["_mxfp_rotation"]
        if self.c4_config is None:
            rotation_names.extend(("_mxfp_v4_key_rotation", "_mxfp_v4_output_rotation"))
            if not self.v_rotation_folded:
                rotation_names.append("_mxfp_v4_value_rotation")
        for name in rotation_names:
            matrix = torch.nn.Parameter(
                torch.full((C4_HEAD_SIZE, C4_HEAD_SIZE), float("nan"), dtype=torch.float32), requires_grad=False
            )
            matrix.weight_loader = _c4_rotation_loader
            layer.register_parameter(name, matrix)

    @staticmethod
    def _prepare_static_scale(layer, raw):
        if get_ascend_config().mxfp4_static_v_scale:
            from vllm_ascend.attention.flashinfer_qfa import validate_static_v_scale_support

            validate_static_v_scale_support()
            # QFA consumes one identical E8M0 byte per 32-token half. Upload
            # flat ND bytes once, outside graph capture, after TP slicing.
            paired = torch.stack((raw, raw), dim=-1).reshape(-1).to(layer.v_cache_scale.device)
            descale = paired.view(layer.num_kv_heads, layer.head_size_v, 2).view(torch.float8_e8m0fnu)
            layer.register_buffer("_mxfp_static_v_descale", descale, persistent=False)
            logger.info_once("MXFP4 static V scale enabled. QFA reads layer scales without a paged V scale cache.")

    def process_weights_after_loading(self, layer):
        if self.unrotated_mtp:
            layer.v_cache_scale.data.fill_(127)
            super().process_weights_after_loading(layer)
            self._prepare_static_scale(layer, layer.v_cache_scale.detach().cpu())
            logger.info_once("MXFP4 MTP layer %s uses unit V scale without Q/K/V or output rotation.", self.prefix)
            return
        rotation = layer._mxfp_rotation.detach()
        raw = layer.v_cache_scale.detach().cpu()
        if ((raw == 0) | (raw == 255)).any():
            raise ValueError("C4 checkpoint V scale was not loaded or has invalid E8M0 values")
        matrix = rotation.cpu().contiguous()
        if self.c4_config is None:
            key_rotation = layer._mxfp_v4_key_rotation.detach().cpu()
            output_rotation = layer._mxfp_v4_output_rotation.detach()
            if not torch.isfinite(matrix).all() or not torch.equal(matrix, key_rotation):
                raise ValueError("ModelSlim V4 requires matching finite Q/K rotation matrices")
            if not torch.isfinite(output_rotation.cpu()).all():
                raise ValueError("ModelSlim V4 requires a finite output rotation matrix")

            # ModelSlim's online rotation applies x @ weight.T.
            rotation = rotation.T
            inverse = output_rotation.T
            if not self.v_rotation_folded:
                v_rotation = layer._mxfp_v4_value_rotation.detach()
                if not torch.isfinite(v_rotation.cpu()).all():
                    raise ValueError("ModelSlim V4 requires a finite V rotation matrix")
                layer.register_buffer("_mxfp_v_rotation_t", v_rotation.bfloat16().contiguous(), persistent=False)
            logger.info("ModelSlim V4 checkpoint loaded layer=%s folded_v=%s", self.prefix, self.v_rotation_folded)
        else:
            matrix_hash = hashlib.sha256(matrix.numpy().tobytes()).hexdigest()
            if matrix_hash != self.c4_config["matrix_sha256"]:
                raise ValueError("C4 checkpoint rotation is missing or does not match metadata SHA256")
            inverse = rotation.T

        super().process_weights_after_loading(layer)

        self._prepare_static_scale(layer, raw)

        rotation_bf16 = rotation.to(dtype=torch.bfloat16).contiguous()
        layer.register_buffer("_mxfp_rotation_bf16", rotation_bf16, persistent=False)
        if (
            layer.v_cache_scale_float_reciprocal.dtype == torch.bfloat16
            and get_current_hardware_profile().supports(HardwareCapability.MXFP4_QKV_PREPARE)
            and enable_custom_op()
            and hasattr(torch.ops._C_ascend, "mxfp4_fwht_qkv_cube_cache")
        ):
            layer.register_buffer("_mxfp_cube_rotation_t", rotation_bf16.T.contiguous(), persistent=False)
            logger.info_once("Using MXFP4 Cube+Vector QKV fusion and BF16 matmul inverse rotation.")
        if self.c4_config is None or not hasattr(layer, "_mxfp_cube_rotation_t"):
            layer.register_buffer("_mxfp_inverse_rotation", inverse.bfloat16().contiguous(), persistent=False)
        if not hasattr(layer, "_mxfp_cube_rotation_t"):
            logger.info_once("Using BF16 matmul for MXFP4 attention rotation.")
        if self.c4_config is not None:
            logger.info(
                "C4 checkpoint loaded layer=%s V_elements=%d V_sha256=%s rotation_sha256=%s "
                "Q_alg=2 K_alg=2 max=7.25 schema=2",
                self.prefix,
                raw.numel(),
                hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
                self.c4_config["matrix_sha256"],
            )
