# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepSeek V4.1 Native FlashMLA output projection."""

from functools import cache

import torch

WO_TILE_ROWS = 16
WO_MAX_ROWS = 256
WO_CUBE_CORES = 32
WO_GROUPS = 8
WO_GROUP_IN = 4096
WO_GROUP_OUT = 1024
WO_HIDDEN = 5120
WO_MID = WO_GROUPS * WO_GROUP_OUT
MX_GROUP_SIZE = 32
SCALE_WORD_CHANNELS = 2 * MX_GROUP_SIZE


def load_deepgemm():
    from vllm_ascend.third_party.deepgemm import load_deepgemm as load_bundled

    return load_bundled()


def scan_wo_kernels(dg, device, *, cache_only):
    """Build or verify the sixteen single-tile kernels on the active device."""
    with torch.npu.device(device), torch.device("meta"):
        if dg._C.get_num_sms() != WO_CUBE_CORES:
            raise RuntimeError("DeepSeek V4.1 FlashMLA fused Wo requires 32 Cube cores")
        previous = dg._C.get_dry_run()
        dg._C.set_dry_run(True)
        try:
            dg._C.set_projection_cache_only(cache_only)
            wa = (
                torch.empty((WO_GROUPS, WO_GROUP_OUT, WO_GROUP_IN), dtype=torch.float8_e4m3fn),
                torch.empty((WO_GROUPS, WO_GROUP_IN // SCALE_WORD_CHANNELS, WO_GROUP_OUT), dtype=torch.int16).transpose(
                    -1, -2
                ),
            )
            wb = (
                torch.empty((WO_HIDDEN, WO_MID), dtype=torch.float8_e4m3fn),
                torch.empty((WO_MID // SCALE_WORD_CHANNELS, WO_HIDDEN), dtype=torch.int16).T,
            )
            for rows in range(WO_TILE_ROWS, WO_MAX_ROWS + 1, WO_TILE_ROWS):
                values = torch.empty((rows, WO_GROUPS, WO_GROUP_IN), dtype=torch.float8_e4m3fn)
                scale = torch.empty((WO_GROUPS, WO_GROUP_IN // SCALE_WORD_CHANNELS, rows), dtype=torch.int16)
                scale = scale.permute(2, 0, 1)
                out = torch.empty((rows, WO_HIDDEN), dtype=torch.bfloat16)
                dg.experimental.v41f_wv_o_proj((values, scale), wa, wb, out)
        finally:
            dg._C.set_projection_cache_only(False)
            dg._C.set_dry_run(previous)


@cache
def verify_wo_cache(device):
    dg = load_deepgemm()
    try:
        scan_wo_kernels(dg, device, cache_only=True)
    except dg._C.ProjectionCacheMiss as exc:
        raise RuntimeError(
            "Missing DeepSeek V4.1 FlashMLA fused Wo kernels. Install a matching Ascend 950 "
            "wheel built with --precompile-flashmla-projections."
        ) from exc


def prepare_wo_weight(layer, block_size: int) -> None:
    """Replace checkpoint weights with the only layout used by Native FlashMLA Wo."""
    weight, scale = layer.weight.detach(), layer.weight_scale.detach()
    if scale.dtype == torch.int16:
        # The quantization postprocessing hook can see an already prepared layer.
        return
    rows, cols = (WO_MID, WO_GROUP_IN) if layer.prefix.endswith(".wo_a") else (WO_HIDDEN, WO_MID)
    if (
        weight.shape != (rows, cols)
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or block_size <= 0
        or block_size % MX_GROUP_SIZE
        or scale.shape != (rows // block_size, cols // block_size)
        or getattr(layer, "bias", None) is not None
    ):
        raise ValueError(f"Unsupported FlashMLA fused Wo checkpoint layout for {layer.prefix}")

    if weight.device.type == "npu":
        verify_wo_cache(weight.device)
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    elif scale.dtype == torch.float32:
        scale = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    elif scale.dtype != torch.uint8:
        raise ValueError(f"Unsupported FlashMLA fused Wo scale dtype for {layer.prefix}: {scale.dtype}")

    if block_size != MX_GROUP_SIZE:
        scale = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size // MX_GROUP_SIZE, dim=1)

    if layer.prefix.endswith(".wo_a"):
        weight = weight.view(WO_GROUPS, WO_GROUP_OUT, WO_GROUP_IN)
        scale = scale.reshape(WO_GROUPS, WO_GROUP_OUT, cols // MX_GROUP_SIZE)
    # Adjacent E8M0 bytes form one word. DeepGEMM needs the output axis contiguous.
    scale = scale.contiguous().view(torch.int16).transpose(-1, -2).contiguous().transpose(-1, -2)
    layer.weight.data = weight
    layer.weight_scale.data = scale


def project_wo(projector, values: torch.Tensor, scale: torch.Tensor, out: torch.Tensor) -> None:
    project = load_deepgemm().experimental.v41f_wv_o_proj
    wa = (projector.wo_a.weight, projector.wo_a.weight_scale)
    wb = (projector.wo_b.weight, projector.wo_b.weight_scale)
    for start in range(0, values.shape[0], WO_MAX_ROWS):
        stop = start + WO_MAX_ROWS
        # The scale slice retains the parent pitch required by the fused kernel.
        project((values[start:stop], scale[start:stop]), wa, wb, out[start:stop])
