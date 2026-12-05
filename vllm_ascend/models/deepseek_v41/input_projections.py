# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Packed input projections for DeepSeek V4.1 Flash on Ascend 950."""

from functools import cache

import torch
import torch.nn.functional as F

C2_MAX_ROWS = 8192
QKV_MAX_ROWS = 1024
QKV_INPUT_WIDTH = 5120
Q_A_WIDTH = 1280
SWA_KV_WIDTH = 512
MX_GROUP_SIZE = 32


# DeepGEMM specializes one single-tile kernel per 16 rows and passes the actual M at launch.
_WO_TILE_ROWS = 16
WO_MAX_ROWS = 256


def scan_wo(dg):
    """Resolve the Decode output GEMMs in the caller's meta/dry-run context."""
    wa = (
        torch.empty((8, 1024, 4096), dtype=torch.float8_e4m3fn),
        torch.empty((8, 64, 1024), dtype=torch.int16).transpose(1, 2),
    )
    wb = (
        torch.empty((5120, 8192), dtype=torch.float8_e4m3fn),
        torch.empty((128, 5120), dtype=torch.int16).T,
    )
    for rows in range(_WO_TILE_ROWS, WO_MAX_ROWS + 1, _WO_TILE_ROWS):
        x = (
            torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn),
            torch.empty((8, 64, rows), dtype=torch.int16).permute(2, 0, 1),
        )
        dg.experimental.v41f_wv_o_proj(x, wa, wb, torch.empty((rows, 5120), dtype=torch.bfloat16))


def load_deepgemm():
    from vllm_ascend.third_party.deepgemm import load_deepgemm as load_bundled

    return load_bundled()


def scan_projection_kernels(dg, device, *, cache_only, c2_rows=C2_MAX_ROWS, qkv_rows=QKV_MAX_ROWS, wo=False):
    """Resolve the same GEMM descriptors as forward without allocating NPU tensors."""
    with torch.npu.device(device), torch.device("meta"):
        previous = dg._C.get_dry_run()
        dg._C.set_dry_run(True)
        try:
            dg._C.set_projection_cache_only(cache_only)
            if c2_rows:
                weight = torch.empty((2 * SWA_KV_WIDTH, QKV_INPUT_WIDTH), dtype=torch.bfloat16)
                for rows in range(1, c2_rows + 1):
                    source = torch.empty((rows, QKV_INPUT_WIDTH), dtype=torch.bfloat16)
                    output = torch.empty((rows, 2 * SWA_KV_WIDTH), dtype=torch.float32)
                    dg.bf16_gemm_nt(source, weight, output)
            if qkv_rows:
                width = Q_A_WIDTH + SWA_KV_WIDTH
                scale_cols = QKV_INPUT_WIDTH // (2 * MX_GROUP_SIZE)
                weight = torch.empty((width, QKV_INPUT_WIDTH), dtype=torch.float8_e4m3fn)
                weight_scale = torch.empty_strided((width, scale_cols), (1, width), dtype=torch.int16)
                for rows in range(MX_GROUP_SIZE, qkv_rows + 1, MX_GROUP_SIZE):
                    source = torch.empty((rows, QKV_INPUT_WIDTH), dtype=torch.float8_e4m3fn)
                    scale = torch.empty_strided((rows, scale_cols), (1, rows), dtype=torch.int16)
                    output = torch.empty((rows, width), dtype=torch.bfloat16)
                    dg.fp8_fp4_gemm_nt((source, scale), (weight, weight_scale), output, recipe=(1, 1, MX_GROUP_SIZE))
            if wo:
                scan_wo(dg)
        finally:
            dg._C.set_projection_cache_only(False)
            dg._C.set_dry_run(previous)


@cache
def projection_cache_coverage(device):
    """Check each projection once per worker before memory profiling and capture."""
    from vllm.logger import logger

    from vllm_ascend.third_party.deepgemm import has_bundled_deepgemm

    if not has_bundled_deepgemm():
        logger.warning("FlashMLA DeepGEMM projections are using standard projections: bundled DeepGEMM is missing.")
        return False, False
    dg = load_deepgemm()
    covered = []
    for name, c2, qkv in (("C2", C2_MAX_ROWS, 0), ("Q-A/SWA KV", 0, QKV_MAX_ROWS)):
        try:
            scan_projection_kernels(dg, device, cache_only=True, c2_rows=c2, qkv_rows=qkv)
        except dg._C.ProjectionCacheMiss as exc:
            logger.warning("FlashMLA %s is using standard projections: %s", name, exc)
            covered.append(False)
        else:
            covered.append(True)
    return covered[0], covered[1]


@torch.library.custom_op("vllm_ascend::dsv41_c2_project", mutates_args=())
def c2_project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
    if x.shape[0]:
        load_deepgemm().bf16_gemm_nt(x, weight, out)
    return out


@c2_project.register_fake
def _fake_c2_project(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


def pack_qkv_weights(qa, kv):
    """Preserve the K32 E8M0 bytes from the framework's loaded weights."""
    matrices, scales = [], []
    for projection, width in ((qa, Q_A_WIDTH), (kv, SWA_KV_WIDTH)):
        weight = projection.weight.detach()
        scale = getattr(projection, "weight_scale", None)
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight.shape != (width, QKV_INPUT_WIDTH)
            or getattr(projection, "bias", None) is not None
            or scale is None
            or scale.element_size() != 1
            or scale.shape != (width // MX_GROUP_SIZE, QKV_INPUT_WIDTH // MX_GROUP_SIZE)
        ):
            raise ValueError("DeepSeek V4.1 combined Q-A/KV requires unsharded bias-free FP8 checkpoint weights")
        matrices.append(weight.view(torch.uint8))
        scales.append(scale.detach().view(torch.uint8).repeat_interleave(MX_GROUP_SIZE, dim=0))
    packed_weight = torch.cat(matrices).view(torch.float8_e4m3fn)
    packed_scale = torch.cat(scales).view(torch.int16).T.contiguous().T
    return packed_weight, packed_scale


def prepare_flashmla_input_projections(layers):
    for layer in layers:
        if not hasattr(layer, "self_attn"):
            continue
        attn = layer.self_attn
        if attn.wq_a.weight.device.type != "npu" or attn.wq_a.weight.shape[-1] != QKV_INPUT_WIDTH:
            continue
        use_c2, use_qkv = projection_cache_coverage(attn.wq_a.weight.device)
        if use_c2 and (compressor := attn.compressor) is not None and compressor.ratio == 2:
            compressor.refresh_c2_projection_weight()
        if not use_qkv:
            continue
        q_b = attn.dsa_attn.dsa_attn.impl.cv_wq_b
        scheme = q_b._mxfp8_quant_method
        if q_b._has_communication or scheme is None or scheme.group_size != MX_GROUP_SIZE:
            raise ValueError("Combined DeepSeek V4.1 Q-A/KV requires an unsharded K32 MXFP8 Q-B")
        packed_weight, packed_scale = pack_qkv_weights(attn.wq_a, attn.wkv)
        if hasattr(attn, "decode_qkv_weight"):
            attn.decode_qkv_weight.copy_(packed_weight)
            attn.decode_qkv_scale.copy_(packed_scale)
        else:
            attn.register_buffer("decode_qkv_weight", packed_weight, persistent=False)
            attn.register_buffer("decode_qkv_scale", packed_scale, persistent=False)


def project_decode_qkv(impl, attn, hidden_states, swa_metadata, positions):
    from tile_kernels.quant import (  # type: ignore[import-not-found]
        norm_forward_and_per_token_cast,
        per_token_cast,
    )

    from vllm_ascend.attention.dsa_v41 import dsv4_dsa_overlap_stream
    from vllm_ascend.utils import npu_stream_switch

    # The kernel consumes an M-aligned packed input. Truncate back to live rows
    # before metadata-based writes and before the Q-B projection.
    rows = hidden_states.shape[0]
    source = F.pad(hidden_states, (0, 0, 0, -rows % MX_GROUP_SIZE)) if rows % MX_GROUP_SIZE else hidden_states
    packed = per_token_cast(
        source,
        fmt="e4m3",
        num_per_channels=MX_GROUP_SIZE,
        round_sf=True,
        use_packed_ue8m0=True,
        use_tma_aligned_col_major_sf=True,
    )
    combined = source.new_empty((source.shape[0], Q_A_WIDTH + SWA_KV_WIDTH))
    load_deepgemm().fp8_fp4_gemm_nt(
        packed, (attn.decode_qkv_weight, attn.decode_qkv_scale), combined, recipe=(1, 1, MX_GROUP_SIZE)
    )
    q_a, kv = combined[:rows].split((Q_A_WIDTH, SWA_KV_WIDTH), dim=-1)
    aux_stream = dsv4_dsa_overlap_stream() if impl.multistream_dsv4_dsa_overlap else None
    if aux_stream is None:
        impl._write_decode_swa(attn, swa_metadata, kv, positions)
    else:
        main_stream = torch.npu.current_stream()
        aux_stream.wait_stream(main_stream)
        with npu_stream_switch(aux_stream):
            impl._write_decode_swa(attn, swa_metadata, kv, positions)
    fused_indexer = impl.role.is_index_source and attn.indexer.fused_prologue_qw is not None
    (q_quant, q_scale), q_norm, _, _ = norm_forward_and_per_token_cast(
        q_a,
        attn.q_norm.weight,
        attn.q_norm.variance_epsilon,
        fmt="e4m3",
        num_per_channels=MX_GROUP_SIZE,
        round_sf=True,
        use_packed_ue8m0=True,
        with_out_bf16=impl.role.is_index_source and not fused_indexer,
    )
    q_scale = q_scale.view(torch.uint8).unflatten(-1, (-1, 2))
    q_b = attn.dsa_attn.dsa_attn.impl.cv_wq_b
    q = q_b.matmul(q_quant, q_scale, bias=attn.wq_b.bias).unflatten(-1, (-1, attn.head_dim))
    if aux_stream is not None:
        torch.npu.current_stream().wait_stream(aux_stream)
    return q, (q_quant, q_scale) if fused_indexer else q_norm
