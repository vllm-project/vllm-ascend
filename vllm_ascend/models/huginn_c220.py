# SPDX-License-Identifier: Apache-2.0
"""Optional 910B3 backend for the released BF16 Huginn-0125 checkpoint."""

import ctypes
from pathlib import Path

import torch
from vllm.logger import logger

from .huginn_config import HuginnConfig

_LIBRARY = Path(__file__).resolve().parents[1] / "libhuginn_c220.so"
# Cache-bypassing kernels encode this alias for reads of the weight tensor.
_L2_OFFSET = 1 << 44
_NCHW = 0
_ND = 2
LOOPMAX_VOCAB_SIZE = 65536
LOOPMAX_VOCAB_TILE = 256

# (output tile width, input stage length) in the order expected by the cube kernels.
_TILES = {
    "qkv_nz": (80, 1056),
    "gate_up_nz": (256, 480),
    "loopmax_gate_up": (896, 96),
    "loopmax_qkv": (880, 96),
    "loopmax_attn_out": (96, 1056),
    "mlp_down_nz": (48, 1792),
    "loopmax_mlp_down": (96, 1120),
    "adapter_half_fp32": (48, 1760),
    "loopmax_adapter": (96, 1056),
    "loopmax_vocab": (LOOPMAX_VOCAB_TILE, 480),
}


def _supported(config: HuginnConfig, device_name: str, dtype: torch.dtype) -> bool:
    return (
        device_name == "Ascend910B3"
        # Zero initialization is the reference parity mode. Reordered BF16
        # reductions can change the greedy result for near-tied logits.
        and config.huginn_init_scale > 0
        and dtype == torch.bfloat16
        and config.hidden_size == 5280
        and config.intermediate_size == 17920
        and config.num_attention_heads == config.num_key_value_heads == 55
        and config.head_dim == 96
        and config.norm_eps == 1e-6
        and config.qk_bias
        and not config.bias
    )


def _cache_offset(index: int) -> int | None:
    query = ctypes.CDLL("libruntime.so").rtGetL2CacheOffset
    query.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_int
    offset = ctypes.c_uint64()
    return offset.value if query(index, ctypes.byref(offset)) == 0 else None


def load_kernels(config: HuginnConfig, anchor: torch.Tensor, *, proposal_rms: bool = False):
    if anchor.device.type != "npu" or not _LIBRARY.is_file():
        return None
    try:
        if config.huginn_init_scale == 0:
            logger.info("Using standard Huginn operators for zero-initialized reference parity.")
            return None
        if not _supported(config, torch.npu.get_device_name(anchor.device), anchor.dtype):
            return None
        if _cache_offset(anchor.device.index) != _L2_OFFSET:
            logger.warning("Using standard Huginn operators because the L2 cache offset does not match.")
            return None
        torch.ops.load_library(str(_LIBRARY))
        ops = torch.ops.vllm_huginn
        ops.initialize(anchor)
    except (AttributeError, OSError, RuntimeError) as exc:
        logger.warning("Huginn C220 initialization failed, using standard operators: %s", exc)
        return None
    if proposal_rms:
        logger.info("Enabled Huginn C220 RMSNorm for LoopMax proposals on Ascend910B3.")
    else:
        logger.info("Enabled Huginn C220 on Ascend910B3 with packed BF16 decode and verified L2 offset.")
    return ops


def dense_bf16(*tensors: torch.Tensor, allow_nchw: bool = False) -> bool:
    import torch_npu

    formats = (_ND, _NCHW) if allow_nchw else (_ND,)
    return all(
        t.device.type == "npu"
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and torch_npu.get_npu_format(t) in formats
        for t in tensors
    )


def pack_tiles(weight: torch.Tensor, tile: int, stage: int) -> torch.Tensor:
    """Group stages first so the two adapter halves are contiguous views."""
    width, hidden = weight.shape
    tiles, stages = width // tile, hidden // stage
    return (
        weight.view(tiles, tile, stages, stage // 16, 16)
        .permute(2, 0, 3, 1, 4)
        .contiguous()
        .view(stages * tiles, stage * tile)
    )


def pack_weight(model: torch.nn.Module, name: str, tensor: torch.Tensor) -> None:
    if name == "transformer.adapter.weight":
        kind = "adapter_half_fp32"
    elif name.endswith(".mlp.proj.weight"):
        kind = "mlp_down_nz"
    elif name.startswith("transformer.core_block.") and name.endswith(".attn.Wqkv.weight"):
        kind = "qkv_nz"
    elif name.startswith("transformer.core_block.") and name.endswith(".mlp.fc.weight"):
        kind = "gate_up_nz"
    else:
        return

    layer = model.get_submodule(name.removesuffix(".weight"))
    _pack_linear_weight(layer, tensor, kind)


def pack_loopmax_weight(layer: torch.nn.Module, kind: str) -> None:
    # Pack on the CPU so the stage-major bytes are independent of NPU view formats.
    _pack_linear_weight(layer, layer.weight.detach().cpu(), f"loopmax_{kind}", buffer="packed_loopmax")


def _pack_linear_weight(layer: torch.nn.Module, tensor: torch.Tensor, kind: str, *, buffer: str = "packed") -> None:
    packed = pack_tiles(tensor.to(dtype=torch.bfloat16).contiguous(), *_TILES[kind]).to(layer.weight.device)
    # Refresh existing storage in place so graph replays see reloaded weights.
    previous = getattr(layer, buffer, None)
    if previous is None:
        layer.register_buffer(buffer, packed, persistent=False)
    else:
        previous.copy_(packed)


def loopmax_vocab_token_ids(records: torch.Tensor) -> torch.Tensor:
    # Groups cover ascending token ranges, so argmax keeps the earliest tie.
    best_group = records[:, :, 0].argmax(dim=0, keepdim=True)
    best_id = records[:, :, 1].gather(0, best_group).squeeze(0)
    # PyTorch argmax selects the first NaN before considering numeric scores.
    first_nan_id = records[:, :, 2].amin(dim=0)
    return torch.where(first_nan_id < LOOPMAX_VOCAB_SIZE, first_nan_id, best_id).long()


def project(ops, layer: torch.nn.Linear, x: torch.Tensor, kind: str, *, loopmax_ops=None) -> torch.Tensor:
    if loopmax_ops is not None and x.ndim == 2 and x.size(0) in (16, 32):
        packed = getattr(layer, "packed_loopmax", None)
        # The proposal's BSND attention result keeps a base NCHW tag when
        # reshaped to a contiguous matrix. Its rows already have the ND byte order.
        if packed is not None and dense_bf16(x, allow_nchw=kind == "attn_out") and dense_bf16(packed):
            return getattr(loopmax_ops, f"loopmax_{kind}")(x, packed)
    if ops is not None and x.shape == (1, layer.in_features):
        packed = getattr(layer, "packed", None)
        if packed is not None and dense_bf16(x, packed):
            return ops.project(x, packed, kind + "_nz")
        if kind != "mlp_down" and dense_bf16(x, layer.weight):
            return ops.project(x, layer.weight, kind)
    return layer(x)
